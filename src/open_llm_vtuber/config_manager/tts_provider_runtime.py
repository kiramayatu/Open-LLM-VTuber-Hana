"""Bridge managed TTS providers into the existing TTSFactory & ServiceContext runtime (Part 1).

When a user selects an active managed TTS provider, this module translates that
provider record into the exact engine_type + kwargs shape consumed by
``TTSFactory.get_tts_engine`` and ``TTSConfig``, and optionally persists the active
selection to ``conf.yaml``.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

from loguru import logger

from .tts import TTSConfig
from .tts_provider import (
    DEFAULT_TTS_PROVIDER_DB,
    TTSProvider,
    TTSProviderCreate,
    TTSProviderStore,
    TTSProviderType,
    _validate_http_url,
)


def _safe_http_url(candidate: Any, default: str) -> str:
    """Validate an HTTP/HTTPS URL candidate (from base_url or settings), rejecting credentials/queries."""
    if candidate is None:
        return default
    raw = str(candidate).strip()
    if not raw:
        return default
    validated = _validate_http_url(raw)
    return validated or default


def _optional_http_url(candidate: Any) -> str:
    if candidate is None:
        return ""
    raw = str(candidate).strip()
    if not raw:
        return ""
    return _validate_http_url(raw) or ""


def _safe_local_path(candidate: Any, default: str = "") -> str:
    """Validate a local model/reference audio path, rejecting null bytes, control chars, and '..' traversal."""
    if candidate is None:
        return default
    raw = str(candidate).strip()
    if not raw:
        return default
    if any(ch in raw for ch in ("\x00", "\r", "\n")):
        raise ValueError("Local file path must not contain control characters")
    normalized = raw.replace("\\", "/")
    parts = [p for p in Path(normalized).parts if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise ValueError("Path traversal ('..') is not allowed in TTS file paths")
    return raw


def _optional_local_path(candidate: Any) -> str | None:
    if candidate is None:
        return None
    cleaned = _safe_local_path(candidate, default="")
    return cleaned or None


def tts_provider_to_engine_kwargs(provider: TTSProvider) -> tuple[str, dict[str, Any]]:
    """Translate a managed TTSProvider into `(engine_type, kwargs)` for `TTSFactory.get_tts_engine`."""
    engine = provider.provider_type.value
    s = dict(provider.settings)
    secret = provider.secret_value()

    if engine == "hana_tts":
        return engine, {
            "api_url": _safe_http_url(
                provider.base_url or s.get("api_url"),
                "http://127.0.0.1:7860/v1/tts",
            ),
            "speaker": provider.voice or s.get("speaker") or "Hana",
            "language": str(s.get("language") or "日本語"),
            "speed": _float_setting(s, "speed", 1.0),
            "timeout": _float_setting(s, "timeout", 120.0),
        }
    if engine == "gradio_vits":
        return engine, {
            "api_url": _safe_http_url(
                provider.base_url or s.get("api_url"),
                "http://127.0.0.1:7860/",
            ),
            "speaker": provider.voice or s.get("speaker") or "Hana",
            "language": str(s.get("language") or "日本語"),
            "speed": _float_setting(s, "speed", 1.0),
        }
    if engine == "edge_tts":
        return engine, {
            "voice": provider.voice or s.get("voice") or "en-US-AvaMultilingualNeural",
        }
    if engine == "openai_tts":
        return engine, {
            "model": provider.model or s.get("model") or "kokoro",
            "voice": provider.voice or s.get("voice") or "af_sky+af_bella",
            "api_key": secret or s.get("api_key") or "not-needed",
            "base_url": _safe_http_url(
                provider.base_url or s.get("base_url"),
                "http://localhost:8880/v1",
            ),
            "file_extension": s.get("file_extension") if s.get("file_extension") in {"mp3", "wav"} else "mp3",
        }
    if engine == "elevenlabs_tts":
        return engine, {
            "api_key": secret or "",
            "voice_id": provider.voice or s.get("voice_id") or "",
            "model_id": provider.model or s.get("model_id") or "eleven_multilingual_v2",
            "output_format": str(s.get("output_format") or "mp3_44100_128"),
            "stability": _float_setting(s, "stability", 0.5),
            "similarity_boost": _float_setting(s, "similarity_boost", 0.5),
            "style": _float_setting(s, "style", 0.0),
            "use_speaker_boost": bool(s.get("use_speaker_boost", True)),
        }
    if engine == "azure_tts":
        return engine, {
            "api_key": secret or "",
            "region": str(s.get("region") or "eastus"),
            "voice": provider.voice or s.get("voice") or "en-US-AshleyNeural",
            "pitch": str(s.get("pitch", "0")),
            "rate": str(s.get("rate", "1.0")),
        }
    if engine == "cartesia_tts":
        return engine, {
            "api_key": secret or "",
            "voice_id": provider.voice or s.get("voice_id") or "6ccbfb76-1fc6-48f7-b71d-91ac6298247b",
            "model_id": provider.model or s.get("model_id") or "sonic-3",
            "output_format": s.get("output_format") if s.get("output_format") in {"wav", "mp3"} else "wav",
            "language": str(s.get("language") or "en"),
            "emotion": str(s.get("emotion") or "neutral"),
            "volume": _float_setting(s, "volume", 1.0),
            "speed": _float_setting(s, "speed", 1.0),
        }
    if engine == "fish_api_tts":
        return engine, {
            "api_key": secret or "",
            "reference_id": provider.voice or s.get("reference_id") or "",
            "latency": s.get("latency") if s.get("latency") in {"normal", "balanced"} else "balanced",
            "base_url": _safe_http_url(
                provider.base_url or s.get("base_url"),
                "https://api.fish.audio",
            ),
        }
    if engine == "siliconflow_tts":
        return engine, {
            "api_url": _safe_http_url(
                provider.base_url or s.get("api_url"),
                "https://api.siliconflow.cn/v1/audio/speech",
            ),
            "api_key": secret or "",
            "default_model": provider.model or s.get("default_model") or "FunAudioLLM/CosyVoice2-0.5B",
            "default_voice": provider.voice or s.get("default_voice") or "",
            "sample_rate": _int_setting(s, "sample_rate", 32000),
            "response_format": str(s.get("response_format") or "mp3"),
            "stream": bool(s.get("stream", True)),
            "speed": _float_setting(s, "speed", 1.0),
            "gain": _int_setting(s, "gain", 0),
        }
    if engine == "minimax_tts":
        return engine, {
            "group_id": str(s.get("group_id") or ""),
            "api_key": secret or "",
            "model": provider.model or s.get("model") or "speech-02-turbo",
            "voice_id": provider.voice or s.get("voice_id") or "male-qn-qingse",
            "pronunciation_dict": str(s.get("pronunciation_dict") or ""),
        }
    if engine == "gpt_sovits_tts":
        return engine, {
            "api_url": _safe_http_url(
                provider.base_url or s.get("api_url"),
                "http://127.0.0.1:9880/tts",
            ),
            "text_lang": str(s.get("text_lang") or s.get("language") or "ja"),
            "ref_audio_path": _safe_local_path(s.get("ref_audio_path"), ""),
            "prompt_lang": str(s.get("prompt_lang") or "ja"),
            "prompt_text": str(s.get("prompt_text") or ""),
            "text_split_method": str(s.get("text_split_method") or "cut5"),
            "batch_size": str(s.get("batch_size") or "1"),
            "media_type": str(s.get("media_type") or "wav"),
            "streaming_mode": str(s.get("streaming_mode") or "false"),
        }
    if engine == "cosyvoice_tts":
        return engine, {
            "client_url": _safe_http_url(
                provider.base_url or s.get("client_url"),
                "http://127.0.0.1:50000/",
            ),
            "mode_checkbox_group": str(s.get("mode_checkbox_group") or "预训练音色"),
            "sft_dropdown": provider.voice or s.get("sft_dropdown") or "中文女",
            "prompt_text": str(s.get("prompt_text") or ""),
            "prompt_wav_upload_url": _optional_http_url(s.get("prompt_wav_upload_url")),
            "prompt_wav_record_url": _optional_http_url(s.get("prompt_wav_record_url")),
            "instruct_text": str(s.get("instruct_text") or ""),
            "seed": _int_setting(s, "seed", 0),
            "api_name": str(s.get("api_name") or "/generate_audio"),
        }
    if engine == "cosyvoice2_tts":
        return engine, {
            "client_url": _safe_http_url(
                provider.base_url or s.get("client_url"),
                "http://127.0.0.1:50000/",
            ),
            "mode_checkbox_group": str(s.get("mode_checkbox_group") or "3s极速复刻"),
            "sft_dropdown": provider.voice or s.get("sft_dropdown") or "",
            "prompt_text": str(s.get("prompt_text") or ""),
            "prompt_wav_upload_url": _optional_http_url(s.get("prompt_wav_upload_url")),
            "prompt_wav_record_url": _optional_http_url(s.get("prompt_wav_record_url")),
            "instruct_text": str(s.get("instruct_text") or ""),
            "stream": bool(s.get("stream", False)),
            "seed": _int_setting(s, "seed", 0),
            "speed": _float_setting(s, "speed", 1.0),
            "api_name": str(s.get("api_name") or "/generate_Ys"),
        }
    if engine == "melo_tts":
        return engine, {
            "speaker": provider.voice or s.get("speaker") or "EN-Default",
            "language": str(s.get("language") or "EN"),
            "device": str(s.get("device") or "auto"),
            "speed": _float_setting(s, "speed", 1.0),
        }
    if engine == "piper_tts":
        return engine, {
            "model_path": _safe_local_path(
                provider.model or s.get("model_path"),
                "models/piper/zh_CN-huayan-medium.onnx",
            ),
            "speaker_id": _int_setting(s, "speaker_id", 0),
            "length_scale": _float_setting(s, "length_scale", 1.0),
            "noise_scale": _float_setting(s, "noise_scale", 0.667),
            "noise_w": _float_setting(s, "noise_w", 0.8),
            "volume": _float_setting(s, "volume", 1.0),
            "normalize_audio": bool(s.get("normalize_audio", True)),
            "use_cuda": bool(s.get("use_cuda", False)),
        }
    if engine == "x_tts":
        return engine, {
            "api_url": _safe_http_url(
                provider.base_url or s.get("api_url"),
                "http://127.0.0.1:8020/tts_to_audio",
            ),
            "speaker_wav": _safe_local_path(
                provider.voice or s.get("speaker_wav"),
                "female",
            ),
            "language": str(s.get("language") or "en"),
        }
    if engine == "sherpa_onnx_tts":
        return engine, {
            "vits_model": _safe_local_path(provider.model or s.get("vits_model"), ""),
            "vits_lexicon": _optional_local_path(s.get("vits_lexicon")),
            "vits_tokens": _safe_local_path(s.get("vits_tokens"), ""),
            "vits_data_dir": _optional_local_path(s.get("vits_data_dir")),
            "vits_dict_dir": _optional_local_path(s.get("vits_dict_dir")),
            "tts_rule_fsts": _optional_local_path(s.get("tts_rule_fsts")),
            "max_num_sentences": _int_setting(s, "max_num_sentences", 2),
            "sid": _int_setting(s, "sid", 1),
            "provider": s.get("provider") if s.get("provider") in {"cpu", "cuda", "coreml"} else "cpu",
            "num_threads": _int_setting(s, "num_threads", 1),
            "speed": _float_setting(s, "speed", 1.0),
            "debug": bool(s.get("debug", False)),
        }
    if engine == "coqui_tts":
        return engine, {
            "model_name": provider.model or s.get("model_name") or "tts_models/en/ljspeech/tacotron2-DDC",
            "speaker_wav": _safe_local_path(
                provider.voice or s.get("speaker_wav"),
                "",
            ),
            "language": str(s.get("language") or "en"),
            "device": str(s.get("device") or ""),
        }
    if engine == "bark_tts":
        return engine, {
            "voice": provider.voice or s.get("voice") or "v2/en_speaker_6",
        }
    if engine == "spark_tts":
        return engine, {
            "api_url": _safe_http_url(
                provider.base_url or s.get("api_url"),
                "http://127.0.0.1:7860/",
            ),
            "prompt_wav_upload": _safe_local_path(
                provider.voice or s.get("prompt_wav_upload"),
                "",
            ),
            "api_name": str(s.get("api_name") or "voice_clone"),
            "gender": str(s.get("gender") or "female"),
            "pitch": _int_setting(s, "pitch", 3),
            "speed": _int_setting(s, "speed", 3),
        }
    if engine == "pyttsx3_tts":
        return engine, {}

    raise ValueError(f"Unsupported TTS provider type '{engine}'")


def resolve_managed_tts(
    tts_config: TTSConfig,
    store: TTSProviderStore,
) -> tuple[str, dict[str, Any], str | None]:
    """Return `(engine_type, engine_kwargs, active_provider_id)`.

    If no managed TTS provider is active, returns the legacy `tts_config` engine
    and kwargs with `active_provider_id = None`.
    """
    active = store.get_active()
    if active is None:
        engine_type = tts_config.tts_model
        sub_cfg = getattr(tts_config, engine_type.lower(), None)
        kwargs = sub_cfg.model_dump() if sub_cfg is not None else {}
        return engine_type, kwargs, None

    engine_type, kwargs = tts_provider_to_engine_kwargs(active)
    return engine_type, kwargs, active.provider_id


def tts_provider_from_legacy_config(
    tts_config: TTSConfig,
    *,
    provider_name: str | None = None,
) -> TTSProviderCreate | None:
    """Build an importable `TTSProviderCreate` record from a legacy `TTSConfig`."""
    engine_key = str(tts_config.tts_model or "").strip()
    try:
        provider_type = TTSProviderType(engine_key)
    except ValueError:
        return None

    sub_model = getattr(tts_config, engine_key, None)
    raw: dict[str, Any] = sub_model.model_dump() if sub_model is not None else {}

    base_url = raw.get("base_url") or raw.get("api_url") or raw.get("client_url")
    if isinstance(base_url, str):
        base_url = base_url.strip() or None
    else:
        base_url = None

    api_key = raw.get("api_key")
    if isinstance(api_key, str):
        api_key = api_key.strip() or None
    else:
        api_key = None

    voice = (
        raw.get("voice")
        or raw.get("speaker")
        or raw.get("voice_id")
        or raw.get("default_voice")
        or raw.get("reference_id")
        or raw.get("sft_dropdown")
        or raw.get("speaker_wav")
        or raw.get("prompt_wav_upload")
    )
    if isinstance(voice, str):
        voice = voice.strip() or None
    else:
        voice = None

    model = (
        raw.get("model")
        or raw.get("model_id")
        or raw.get("default_model")
        or raw.get("model_name")
        or raw.get("model_path")
        or raw.get("vits_model")
    )
    if isinstance(model, str):
        model = model.strip() or None
    else:
        model = None

    reserved = {"base_url", "api_url", "client_url", "api_key"}
    settings = {k: v for k, v in raw.items() if k not in reserved and v is not None}

    return TTSProviderCreate(
        name=provider_name or f"Imported {engine_key}",
        provider_type=provider_type,
        base_url=base_url,
        api_key=api_key,
        voice=voice,
        model=model,
        enabled=True,
        settings=settings,
    )


def import_legacy_tts_provider(
    tts_config: TTSConfig,
    store: TTSProviderStore,
    *,
    provider_name: str | None = None,
    activate: bool = False,
) -> TTSProvider | None:
    """Import the current YAML-selected TTS engine into `TTSProviderStore`."""
    provider_create = tts_provider_from_legacy_config(
        tts_config,
        provider_name=provider_name,
    )
    if provider_create is None:
        return None

    for existing in store.list():
        if (
            existing.provider_type == provider_create.provider_type
            and existing.base_url == provider_create.base_url
            and existing.voice == provider_create.voice
            and existing.model == provider_create.model
        ):
            provider = existing
            break
    else:
        provider = store.create(provider_create)

    if activate:
        store.set_active(provider.provider_id)
    return provider


def persist_active_tts_to_conf(
    provider: TTSProvider | None,
    conf_path: str | Path = "conf.yaml",
) -> None:
    """Persist the active managed TTS selection to `conf.yaml` while preserving comments."""
    if provider is None:
        return
    path = Path(conf_path)
    if not path.is_file():
        return
    try:
        from ruamel.yaml import YAML

        engine_type, kwargs = tts_provider_to_engine_kwargs(provider)
        ryaml = YAML()
        ryaml.preserve_quotes = True
        with open(path, "r", encoding="utf-8") as f:
            doc = ryaml.load(f)
        if not isinstance(doc, dict):
            return
        char_dict = doc.get("character_config")
        if not isinstance(char_dict, dict):
            return
        tts_dict = char_dict.get("tts_config")
        if not isinstance(tts_dict, dict):
            tts_dict = {}
            char_dict["tts_config"] = tts_dict

        # Map engine_type to YAML key (gpt_sovits_tts uses alias 'gpt_sovits' in conf.yaml)
        yaml_section_key = "gpt_sovits" if engine_type == "gpt_sovits_tts" else engine_type
        if engine_type != "pyttsx3_tts":
            tts_dict["tts_model"] = engine_type
            section = tts_dict.get(yaml_section_key)
            if not isinstance(section, dict):
                section = {}
                tts_dict[yaml_section_key] = section
            for k, v in kwargs.items():
                if k == "api_key":
                    # Never write decrypted API keys back to plaintext conf.yaml
                    continue
                if v is not None:
                    section[k] = v

        tmp_path = path.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            ryaml.dump(doc, f)
        tmp_path.replace(path)
        logger.info(f"Persisted active TTS provider ({provider.name} / {engine_type}) to {path}")
    except Exception as e:
        logger.warning(f"Failed to persist active TTS provider to {conf_path}: {e}")


def managed_tts_store_path() -> Path:
    configured = os.getenv("TTS_PROVIDER_STORE_PATH") or DEFAULT_TTS_PROVIDER_DB
    return Path(configured).expanduser().resolve()


def _float_setting(settings: dict[str, Any], key: str, default: float) -> float:
    val = settings.get(key, default)
    if isinstance(val, bool):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def _int_setting(settings: dict[str, Any], key: str, default: int) -> int:
    val = settings.get(key, default)
    if isinstance(val, bool):
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default

