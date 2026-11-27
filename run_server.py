import os
import sys
import socket
import atexit
import asyncio
import argparse
import ipaddress
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tomli
import uvicorn
from loguru import logger
from upgrade_codes.upgrade_manager import UpgradeManager

from src.open_llm_vtuber.server import WebSocketServer
from src.open_llm_vtuber.config_manager import Config, read_yaml, validate_config

os.environ["HF_HOME"] = str(Path(__file__).parent / "models")
os.environ["MODELSCOPE_CACHE"] = str(Path(__file__).parent / "models")

upgrade_manager = UpgradeManager()


def get_version() -> str:
    with open("pyproject.toml", "rb") as f:
        pyproject = tomli.load(f)
    return pyproject["project"]["version"]


def init_logger(console_log_level: str = "INFO") -> None:
    logger.remove()
    # Console output
    logger.add(
        sys.stderr,
        level=console_log_level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | {message}",
        colorize=True,
    )

    # File output
    logger.add(
        "logs/debug_{time:YYYY-MM-DD}.log",
        rotation="10 MB",
        retention="30 days",
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} | {message} | {extra}",
        backtrace=True,
        diagnose=True,
    )


def check_frontend_submodule(lang=None):
    """
    Check if the frontend submodule is initialized. If not, attempt to initialize it.
    If initialization fails, log an error message.
    """
    if lang is None:
        lang = upgrade_manager.lang

    frontend_path = Path(__file__).parent / "frontend" / "index.html"
    if not frontend_path.exists():
        if lang == "zh":
            logger.warning("未找到前端子模块，正在尝试初始化子模块...")
        else:
            logger.warning(
                "Frontend submodule not found, attempting to initialize submodules..."
            )

        try:
            subprocess.run(
                ["git", "submodule", "update", "--init", "--recursive"], check=True
            )
            if frontend_path.exists():
                if lang == "zh":
                    logger.info("👍 前端子模块（和其他子模块）初始化成功。")
                else:
                    logger.info(
                        "👍 Frontend submodule (and other submodules) initialized successfully."
                    )
            else:
                if lang == "zh":
                    logger.critical(
                        '子模块初始化失败。\n你之后可能会在浏览器中看到 {{"detail":"Not Found"}} 的错误提示。请检查我们的快速入门指南和常见问题页面以获取更多信息。'
                    )
                    logger.error(
                        "初始化子模块后，前端文件仍然缺失。\n"
                        + "你是否手动更改或删除了 `frontend` 文件夹？\n"
                        + "它是一个 Git 子模块 - 你不应该直接修改它。\n"
                        + "如果你这样做了，请使用 `git restore frontend` 丢弃你的更改，然后再试一次。\n"
                    )
                else:
                    logger.critical(
                        'Failed to initialize submodules. \nYou might see {{"detail":"Not Found"}} in your browser. Please check our quick start guide and common issues page from our documentation.'
                    )
                    logger.error(
                        "Frontend files are still missing after submodule initialization.\n"
                        + "Did you manually change or delete the `frontend` folder?  \n"
                        + "It's a Git submodule — you shouldn't modify it directly.  \n"
                        + "If you did, discard your changes with `git restore frontend`, then try again.\n"
                    )
        except Exception as e:
            if lang == "zh":
                logger.critical(
                    f'初始化子模块失败: {e}。\n怀疑你跟 GitHub 之间有网络问题。你之后可能会在浏览器中看到 {{"detail":"Not Found"}} 的错误提示。请检查我们的快速入门指南和常见问题页面以获取更多信息。\n'
                )
            else:
                logger.critical(
                    f'Failed to initialize submodules: {e}. \nYou might see {{"detail":"Not Found"}} in your browser. Please check our quick start guide and common issues page from our documentation.\n'
                )


def _detect_local_ips() -> list[str]:
    ips = {"127.0.0.1"}
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("10.255.255.255", 1))
            ips.add(s.getsockname()[0])
        except Exception:
            pass
        finally:
            s.close()
    except Exception:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None):
            addr = info[4][0]
            if ":" not in addr:
                ips.add(addr)
    except Exception:
        pass
    return sorted(ips)


def ensure_self_signed_cert(
    cert_dir: Path | str = "certs",
) -> tuple[str, str]:
    """Generate a self-signed TLS certificate (with LAN IP SANs) for local mobile HTTPS."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    out_dir = Path(cert_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cert_path = out_dir / "server.crt"
    key_path = out_dir / "server.key"

    if cert_path.exists() and key_path.exists():
        return str(cert_path), str(key_path)

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Open-LLM-VTuber Local HTTPS"),
            x509.NameAttribute(NameOID.COMMON_NAME, "Open-LLM-VTuber Local Server"),
        ]
    )

    san_entries: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    for ip_str in _detect_local_ips():
        try:
            ip_obj = ipaddress.ip_address(ip_str)
            entry = x509.IPAddress(ip_obj)
            if entry not in san_entries:
                san_entries.append(entry)
        except ValueError:
            pass

    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=825))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )

    key_bytes = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    )
    cert_bytes = cert.public_bytes(serialization.Encoding.PEM)

    key_path.write_bytes(key_bytes)
    try:
        os.chmod(key_path, 0o600)
    except OSError:
        pass
    cert_path.write_bytes(cert_bytes)
    logger.info(
        f"Generated self-signed HTTPS certificate at {cert_path} (SAN IPs: {_detect_local_ips()})"
    )
    return str(cert_path), str(key_path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Open-LLM-VTuber Server")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    parser.add_argument(
        "--hf_mirror", action="store_true", help="Use Hugging Face mirror"
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Override bind host (e.g. 0.0.0.0 for LAN/Docker access, or set OLV_HOST)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Override bind port (default from conf.yaml or OLV_PORT)",
    )
    parser.add_argument(
        "--https",
        action="store_true",
        help="Enable direct HTTPS/WSS using a custom or auto-generated self-signed TLS certificate (or set OLV_HTTPS=true)",
    )
    parser.add_argument(
        "--ssl-certfile",
        type=str,
        default=None,
        help="Path to SSL certificate PEM file (or set OLV_SSL_CERTFILE)",
    )
    parser.add_argument(
        "--ssl-keyfile",
        type=str,
        default=None,
        help="Path to SSL private key PEM file (or set OLV_SSL_KEYFILE)",
    )
    return parser.parse_args(argv)


@logger.catch
def run(console_log_level: str, args=None):
    init_logger(console_log_level)
    logger.info(f"Open-LLM-VTuber, version v{get_version()}")

    # Get selected language
    lang = upgrade_manager.lang

    # Check if the frontend submodule is initialized
    check_frontend_submodule(lang)

    # Sync user config with default config
    try:
        upgrade_manager.sync_user_config()
    except Exception as e:
        logger.error(f"Error syncing user config: {e}")

    atexit.register(WebSocketServer.clean_cache)

    # Load configurations from yaml file
    config: Config = validate_config(read_yaml("conf.yaml"))
    server_config = config.system_config

    if server_config.enable_proxy:
        logger.info("Proxy mode enabled - /proxy-ws endpoint will be available")

    # Resolve host/port overrides from CLI args or environment variables (for Docker / self-hosting)
    bind_host = (
        (args.host if args and args.host else None)
        or os.environ.get("OLV_HOST", "").strip()
        or server_config.host
    )
    env_port = os.environ.get("OLV_PORT", "").strip()
    bind_port = (
        (args.port if args and args.port else None)
        or (int(env_port) if env_port.isdigit() else None)
        or server_config.port
    )

    # Resolve optional direct HTTPS / TLS certificate settings
    env_https = os.environ.get("OLV_HTTPS", "").strip().lower() in ("1", "true", "yes")
    ssl_certfile = (
        (args.ssl_certfile if args and args.ssl_certfile else None)
        or os.environ.get("OLV_SSL_CERTFILE", "").strip()
        or None
    )
    ssl_keyfile = (
        (args.ssl_keyfile if args and args.ssl_keyfile else None)
        or os.environ.get("OLV_SSL_KEYFILE", "").strip()
        or None
    )
    use_https = bool((args and args.https) or env_https or (ssl_certfile and ssl_keyfile))
    if use_https and (not ssl_certfile or not ssl_keyfile):
        ssl_certfile, ssl_keyfile = ensure_self_signed_cert("certs")

    # Initialize the WebSocket server (synchronous part)
    server = WebSocketServer(config=config)

    # Perform asynchronous initialization (loading context, etc.)
    logger.info("Initializing server context...")
    try:
        asyncio.run(server.initialize())
        logger.info("Server context initialized successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize server context: {e}")
        sys.exit(1)  # Exit if initialization fails

    # Run the Uvicorn server
    scheme = "https" if use_https else "http"
    api_key_q = (
        f"/?api_key={server_config.api_key}"
        if getattr(server_config, "api_key", None)
        else ""
    )
    logger.info(f"Starting server on {scheme}://{bind_host}:{bind_port}")
    logger.info(
        f"Local Web UI (with API Key): {scheme}://127.0.0.1:{bind_port}{api_key_q}"
    )
    if bind_host == "0.0.0.0":
        for lip in _detect_local_ips():
            logger.info(
                f"LAN / Mobile URL (with API Key): {scheme}://{lip}:{bind_port}{api_key_q}"
            )

    # Security: Only trust X-Forwarded-For / X-Forwarded-Proto headers from loopback/Docker/Cloudflare
    # proxies by default (override via OLV_FORWARDED_ALLOW_IPS if needed).
    forwarded_ips = os.environ.get(
        "OLV_FORWARDED_ALLOW_IPS", "127.0.0.1,::1,172.16.0.0/12,10.0.0.0/8,192.168.0.0/16"
    ).strip()

    uvicorn_kwargs = {
        "app": server.app,
        "host": bind_host,
        "port": bind_port,
        "log_level": console_log_level.lower(),
        "proxy_headers": True,
        "forwarded_allow_ips": forwarded_ips,
    }
    if use_https and ssl_certfile and ssl_keyfile:
        uvicorn_kwargs["ssl_certfile"] = ssl_certfile
        uvicorn_kwargs["ssl_keyfile"] = ssl_keyfile

    uvicorn.run(**uvicorn_kwargs)


if __name__ == "__main__":
    args = parse_args()
    console_log_level = "DEBUG" if args.verbose else "INFO"
    if args.verbose:
        logger.info("Running in verbose mode")
    else:
        logger.info(
            "Running in standard mode. For detailed debug logs, use: uv run run_server.py --verbose"
        )
    if args.hf_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    run(console_log_level=console_log_level, args=args)
