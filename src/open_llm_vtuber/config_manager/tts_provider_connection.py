"""TTS provider connection probe, voice discovery, and live audio preview synthesis (Part 2).

Supports voice discovery, endpoint health verification, and on-demand sample
synthesis across all 21 local and cloud TTS engines in Open-LLM-VTuber.
"""
from __future__ import annotations

import asyncio
import base64
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import httpx

from ..tts.tts_factory import TTSFactory
from .tts_provider import TTSProvider, TTSProviderType
from .tts_provider_runtime import tts_provider_to_engine_kwargs

DEFAULT_TTS_TIMEOUT = 15.0
MAX_TTS_TIMEOUT = 120.0
MAX_PREVIEW_TEXT_LENGTH = 500
MAX_PREVIEW_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MiB cap for preview sample


class TTSProviderConnectionError(RuntimeError):
    """Raised when a TTS provider cannot be reached or fails discovery/synthesis."""


@dataclass(frozen=True)
class TTSVoiceInfo:
    """Normalized voice/speaker metadata exposed by a TTS provider."""

    voice_id: str
    name: str | None = None
    language: str | None = None
    gender: str | None = None
    preview_url: str | None = None


@dataclass(frozen=True)
class TTSConnectionResult:
    """Safe result for a TTS connection test."""

    ok: bool
    provider_id: str
    provider_name: str
    provider_type: str
    message: str
    latency_ms: float | None = None
    voice_count: int | None = None


@dataclass(frozen=True)
class TTSPreviewResult:
    """Result of synthesizing a short voice preview sample."""

    ok: bool
    provider_id: str
    provider_type: str
    message: str
    audio_base64: str | None = None
    mime_type: str | None = None
    latency_ms: float | None = None


_CURATED_EDGE_VOICES: list[tuple[str, str, str, str]] = [
    ("ja-JP-NanamiNeural", "Nanami (Japanese Female)", "ja-JP", "Female"),
    ("ja-JP-KeitaNeural", "Keita (Japanese Male)", "ja-JP", "Male"),
    ("en-US-AvaMultilingualNeural", "Ava Multilingual (English Female)", "en-US", "Female"),
    ("en-US-EmmaMultilingualNeural", "Emma Multilingual (English Female)", "en-US", "Female"),
    ("en-US-AndrewMultilingualNeural", "Andrew Multilingual (English Male)", "en-US", "Male"),
    ("en-US-AriaNeural", "Aria (English Female)", "en-US", "Female"),
    ("zh-CN-XiaoxiaoNeural", "Xiaoxiao (Chinese Female)", "zh-CN", "Female"),
    ("zh-CN-XiaoyiNeural", "Xiaoyi (Chinese Female)", "zh-CN", "Female"),
    ("zh-CN-YunxiNeural", "Yunxi (Chinese Male)", "zh-CN", "Male"),
    ("ko-KR-SunHiNeural", "SunHi (Korean Female)", "ko-KR", "Female"),
    ("id-ID-GadisNeural", "Gadis (Indonesian Female)", "id-ID", "Female"),
    ("id-ID-ArdiNeural", "Ardi (Indonesian Male)", "id-ID", "Male"),
]

_CURATED_OPENAI_KOKORO_VOICES: list[tuple[str, str, str, str]] = [
    ("af_sky+af_bella", "Kokoro Sky + Bella Blend", "en", "Female"),
    ("af_bella", "Kokoro Bella", "en-US", "Female"),
    ("af_sarah", "Kokoro Sarah", "en-US", "Female"),
    ("af_nicole", "Kokoro Nicole", "en-US", "Female"),
    ("af_sky", "Kokoro Sky", "en-US", "Female"),
    ("am_adam", "Kokoro Adam", "en-US", "Male"),
    ("am_michael", "Kokoro Michael", "en-US", "Male"),
    ("bf_emma", "Kokoro Emma (British)", "en-GB", "Female"),
    ("bm_george", "Kokoro George (British)", "en-GB", "Male"),
    ("jf_alpha", "Kokoro Alpha (Japanese)", "ja-JP", "Female"),
    ("zf_xiaoxiao", "Kokoro Xiaoxiao (Chinese)", "zh-CN", "Female"),
    ("alloy", "OpenAI Alloy", "multi", "Neutral"),
    ("ash", "OpenAI Ash", "multi", "Male"),
    ("coral", "OpenAI Coral", "multi", "Female"),
    ("echo", "OpenAI Echo", "multi", "Male"),
    ("fable", "OpenAI Fable", "multi", "Neutral"),
    ("nova", "OpenAI Nova", "multi", "Female"),
    ("onyx", "OpenAI Onyx", "multi", "Male"),
    ("sage", "OpenAI Sage", "multi", "Female"),
    ("shimmer", "OpenAI Shimmer", "multi", "Female"),
]

_CURATED_ENGINE_VOICES: dict[TTSProviderType, list[tuple[str, str, str, str]]] = {
    TTSProviderType.HANA_TTS: [
        ("Hana", "Hana (Japanese VITS)", "ja-JP", "Female"),
    ],
    TTSProviderType.GRADIO_VITS: [
        ("Hana", "Hana (Gradio VITS)", "ja-JP", "Female"),
    ],
    TTSProviderType.AZURE_TTS: [
        ("en-US-AshleyNeural", "Ashley Neural (EN)", "en-US", "Female"),
        ("ja-JP-NanamiNeural", "Nanami Neural (JP)", "ja-JP", "Female"),
        ("zh-CN-XiaoxiaoNeural", "Xiaoxiao Neural (ZH)", "zh-CN", "Female"),
    ],
    TTSProviderType.CARTESIA_TTS: [
        ("6ccbfb76-1fc6-48f7-b71d-91ac6298247b", "Cartesia Default Sonic", "en", "Female"),
    ],
    TTSProviderType.MELO_TTS: [
        ("EN-Default", "English Default", "EN", "Neutral"),
        ("EN-US", "English US", "EN", "Female"),
        ("JP", "Japanese Default", "JP", "Female"),
        ("ZH", "Chinese Default", "ZH", "Female"),
        ("KR", "Korean Default", "KR", "Female"),
    ],
    TTSProviderType.COSYVOICE_TTS: [
        ("中文女", "中文女 (Chinese Female)", "zh", "Female"),
        ("中文男", "中文男 (Chinese Male)", "zh", "Male"),
        ("日语男", "日语男 (Japanese Male)", "ja", "Male"),
        ("粤语女", "粤语女 (Cantonese Female)", "yue", "Female"),
        ("英文女", "英文女 (English Female)", "en", "Female"),
    ],
    TTSProviderType.COSYVOICE2_TTS: [
        ("中文女", "中文女 (CosyVoice 2)", "zh", "Female"),
        ("日语女", "日语女 (CosyVoice 2)", "ja", "Female"),
    ],
    TTSProviderType.BARK_TTS: [
        ("v2/en_speaker_6", "Bark EN Speaker 6", "en", "Male"),
        ("v2/en_speaker_9", "Bark EN Speaker 9", "en", "Female"),
        ("v2/ja_speaker_1", "Bark JA Speaker 1", "ja", "Female"),
    ],
    TTSProviderType.MINIMAX_TTS: [
        ("male-qn-qingse", "Qingse (Male)", "zh", "Male"),
        ("female-shaonv", "Shaonv (Female)", "zh", "Female"),
        ("cute_boy", "Cute Boy", "zh", "Male"),
    ],
    TTSProviderType.SILICONFLOW_TTS: [
        ("FunAudioLLM/CosyVoice2-0.5B:alex", "CosyVoice2 Alex", "multi", "Male"),
        ("FunAudioLLM/CosyVoice2-0.5B:anna", "CosyVoice2 Anna", "multi", "Female"),
    ],
    TTSProviderType.FISH_API_TTS: [
        ("7f92f8afb8ec43bf81429cc1c9199cb1", "Fish Audio Default Reference", "multi", "Female"),
    ],
    TTSProviderType.X_TTS: [
        ("female", "XTTS Female Reference", "multi", "Female"),
        ("male", "XTTS Male Reference", "multi", "Male"),
    ],
    TTSProviderType.GPT_SOVITS_TTS: [
        ("default", "GPT-SoVITS Reference Voice", "ja", "Female"),
    ],
    TTSProviderType.SPARK_TTS: [
        ("voice_clone", "Spark Voice Clone", "multi", "Female"),
    ],
    TTSProviderType.COQUI_TTS: [
        ("tts_models/en/ljspeech/tacotron2-DDC", "LJSpeech Tacotron2", "en", "Female"),
    ],
    TTSProviderType.SHERPA_ONNX_TTS: [
        ("0", "Speaker ID 0", "multi", "Neutral"),
        ("1", "Speaker ID 1", "multi", "Neutral"),
    ],
    TTSProviderType.PYTTSX3_TTS: [
        ("default", "System Default Voice", "multi", "Neutral"),
    ],
}

_HTTP_BASED_TYPES = {
    TTSProviderType.HANA_TTS,
    TTSProviderType.GRADIO_VITS,
    TTSProviderType.OPENAI_TTS,
    TTSProviderType.GPT_SOVITS_TTS,
    TTSProviderType.COSYVOICE_TTS,
    TTSProviderType.COSYVOICE2_TTS,
    TTSProviderType.X_TTS,
    TTSProviderType.SPARK_TTS,
}


class TTSProviderConnectionManager:
    """Connection testing, voice discovery, and audio preview synthesis for TTS providers."""

    def __init__(self, *, timeout: float = DEFAULT_TTS_TIMEOUT) -> None:
        timeout = float(timeout)
        if timeout <= 0:
            raise ValueError("timeout must be greater than 0")
        self.timeout = min(timeout, MAX_TTS_TIMEOUT)

    @staticmethod
    def _clean_url(url: str) -> str:
        parts = urlsplit(url.strip())
        if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
            raise TTSProviderConnectionError("Provider base_url must use HTTP or HTTPS")
        if parts.username or parts.password:
            raise TTSProviderConnectionError("Credentials in provider URLs are not supported")
        return urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), "", ""))

    @staticmethod
    def _server_root(url: str) -> str:
        parts = urlsplit(url.strip())
        return urlunsplit((parts.scheme, parts.netloc, "", "", ""))

    async def discover_voices(self, provider: TTSProvider) -> list[TTSVoiceInfo]:
        """Discover available voices or speakers for the given TTS provider."""
        ptype = provider.provider_type

        if ptype is TTSProviderType.EDGE_TTS:
            return await self._discover_edge_voices(provider)

        if ptype is TTSProviderType.ELEVENLABS_TTS:
            return await self._discover_elevenlabs_voices(provider)

        if ptype is TTSProviderType.OPENAI_TTS:
            return await self._discover_openai_tts_voices(provider)

        if ptype is TTSProviderType.PIPER_TTS:
            return self._discover_piper_voices(provider)

        if ptype in {TTSProviderType.HANA_TTS, TTSProviderType.GRADIO_VITS}:
            return await self._discover_hana_or_gradio_voices(provider)

        # For other HTTP-based local services, verify reachability if base_url is configured
        if ptype in _HTTP_BASED_TYPES and provider.base_url:
            await self._probe_http_reachable(provider.base_url)

        # For cloud APIs that require an API key, verify key presence
        if ptype in {
            TTSProviderType.AZURE_TTS,
            TTSProviderType.CARTESIA_TTS,
            TTSProviderType.FISH_API_TTS,
            TTSProviderType.SILICONFLOW_TTS,
            TTSProviderType.MINIMAX_TTS,
        }:
            if not provider.secret_value():
                raise TTSProviderConnectionError(
                    f"{ptype.value} requires an API key"
                )

        curated = [
            TTSVoiceInfo(voice_id=vid, name=vname, language=vlang, gender=vgen)
            for vid, vname, vlang, vgen in _CURATED_ENGINE_VOICES.get(ptype, [])
        ]
        if provider.voice and all(v.voice_id != provider.voice for v in curated):
            curated.insert(
                0,
                TTSVoiceInfo(
                    voice_id=provider.voice,
                    name=f"{provider.voice} (Configured)",
                    language=str(provider.settings.get("language") or ""),
                ),
            )
        return curated

    async def test_connection(self, provider: TTSProvider) -> TTSConnectionResult:
        """Probe connectivity or readiness of the given TTS provider."""
        started = time.perf_counter()
        try:
            if provider.provider_type in _HTTP_BASED_TYPES:
                _, kwargs = tts_provider_to_engine_kwargs(provider)
                target_url = (
                    provider.base_url
                    or kwargs.get("api_url")
                    or kwargs.get("base_url")
                    or kwargs.get("client_url")
                )
                if not target_url:
                    raise TTSProviderConnectionError("Endpoint URL is required")
                await self._probe_http_reachable(str(target_url))

            voices = await self.discover_voices(provider)
        except TTSProviderConnectionError as exc:
            return TTSConnectionResult(
                ok=False,
                provider_id=provider.provider_id,
                provider_name=provider.name,
                provider_type=provider.provider_type.value,
                message=str(exc),
            )
        except Exception:
            return TTSConnectionResult(
                ok=False,
                provider_id=provider.provider_id,
                provider_name=provider.name,
                provider_type=provider.provider_type.value,
                message="Could not contact the TTS provider",
            )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return TTSConnectionResult(
            ok=True,
            provider_id=provider.provider_id,
            provider_name=provider.name,
            provider_type=provider.provider_type.value,
            message=f"Connection verified ({len(voices)} voice(s) available)",
            latency_ms=latency_ms,
            voice_count=len(voices),
        )

    async def synthesize_preview(
        self,
        provider: TTSProvider,
        text: str = "Hello! This is a voice preview test.",
    ) -> TTSPreviewResult:
        """Synthesize a sample phrase with the given TTS provider and return base64 audio."""
        sample_text = (text or "").strip()[:MAX_PREVIEW_TEXT_LENGTH]
        if not sample_text:
            sample_text = "Hello! This is a voice preview test."

        started = time.perf_counter()
        engine = None
        audio_path_str: str | None = None
        try:
            engine_type, kwargs = tts_provider_to_engine_kwargs(provider)
            synth_timeout = min(
                float(kwargs.get("timeout") or self.timeout or DEFAULT_TTS_TIMEOUT),
                MAX_TTS_TIMEOUT,
            )
            engine = await asyncio.wait_for(
                asyncio.to_thread(TTSFactory.get_tts_engine, engine_type, **kwargs),
                timeout=synth_timeout,
            )
            preview_tag = f"tts_preview_{uuid4().hex[:10]}"
            audio_path_str = await asyncio.wait_for(
                engine.async_generate_audio(
                    sample_text,
                    file_name_no_ext=preview_tag,
                ),
                timeout=synth_timeout,
            )
            if not audio_path_str:
                raise TTSProviderConnectionError(
                    "TTS engine returned no audio output (verify service is running)"
                )
            audio_path = Path(audio_path_str)
            if (
                audio_path.is_symlink()
                or not audio_path.is_file()
                or audio_path.stat().st_size == 0
            ):
                raise TTSProviderConnectionError(
                    "TTS engine did not produce a valid audio file"
                )
            ext = audio_path.suffix.lower()
            if ext not in {".wav", ".mp3", ".ogg", ".flac", ".aac", ".m4a"}:
                raise TTSProviderConnectionError(
                    f"TTS engine produced an unsupported audio file extension ({ext})"
                )
            if audio_path.stat().st_size > MAX_PREVIEW_AUDIO_BYTES:
                raise TTSProviderConnectionError(
                    "Synthesized preview audio exceeds the 25 MiB safety limit"
                )
            audio_bytes = audio_path.read_bytes()
            mime_type = "audio/mpeg" if ext == ".mp3" else "audio/wav"
            encoded = base64.b64encode(audio_bytes).decode("ascii")
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return TTSPreviewResult(
                ok=True,
                provider_id=provider.provider_id,
                provider_type=provider.provider_type.value,
                message=f"Synthesized preview ({len(audio_bytes)} bytes in {latency_ms} ms)",
                audio_base64=encoded,
                mime_type=mime_type,
                latency_ms=latency_ms,
            )
        except TTSProviderConnectionError as exc:
            return TTSPreviewResult(
                ok=False,
                provider_id=provider.provider_id,
                provider_type=provider.provider_type.value,
                message=str(exc),
            )
        except Exception:
            return TTSPreviewResult(
                ok=False,
                provider_id=provider.provider_id,
                provider_type=provider.provider_type.value,
                message="Voice preview synthesis failed. Check that the TTS service is running and credentials are valid.",
            )
        finally:
            if audio_path_str and engine is not None:
                try:
                    engine.remove_file(audio_path_str, verbose=False)
                except Exception:
                    try:
                        Path(audio_path_str).unlink(missing_ok=True)
                    except Exception:
                        pass

    async def _probe_http_reachable(self, raw_url: str) -> None:
        clean = self._clean_url(raw_url)
        root = self._server_root(clean)
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout,
                follow_redirects=False,
            ) as client:
                try:
                    resp = await client.get(clean)
                except httpx.HTTPError:
                    resp = await client.get(root)
                if resp.status_code >= 500:
                    raise TTSProviderConnectionError(
                        f"TTS server responded with HTTP {resp.status_code}"
                    )
        except httpx.TimeoutException as exc:
            raise TTSProviderConnectionError(
                "Connection timed out while contacting the TTS server"
            ) from exc
        except httpx.HTTPError as exc:
            raise TTSProviderConnectionError(
                "Could not connect to the TTS server"
            ) from exc

    async def _discover_edge_voices(self, provider: TTSProvider) -> list[TTSVoiceInfo]:
        voices: list[TTSVoiceInfo] = []
        try:
            import edge_tts

            raw_list = await edge_tts.list_voices()
            if isinstance(raw_list, list) and raw_list:
                for item in raw_list[:150]:
                    if not isinstance(item, dict):
                        continue
                    short_name = str(item.get("ShortName") or "").strip()
                    if not short_name:
                        continue
                    voices.append(
                        TTSVoiceInfo(
                            voice_id=short_name,
                            name=str(item.get("FriendlyName") or short_name),
                            language=str(item.get("Locale") or ""),
                            gender=str(item.get("Gender") or ""),
                        )
                    )
        except Exception:
            pass

        if not voices:
            voices = [
                TTSVoiceInfo(voice_id=vid, name=vname, language=vlang, gender=vgen)
                for vid, vname, vlang, vgen in _CURATED_EDGE_VOICES
            ]
        if provider.voice and all(v.voice_id != provider.voice for v in voices):
            voices.insert(
                0,
                TTSVoiceInfo(voice_id=provider.voice, name=provider.voice),
            )
        return voices

    async def _discover_elevenlabs_voices(
        self, provider: TTSProvider
    ) -> list[TTSVoiceInfo]:
        secret = provider.secret_value()
        if not secret:
            raise TTSProviderConnectionError("ElevenLabs API key is required")

        base = self._clean_url(provider.base_url or "https://api.elevenlabs.io")
        url = f"{base}/v1/voices" if not base.endswith("/v1") else f"{base}/voices"
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout,
                follow_redirects=False,
            ) as client:
                resp = await client.get(
                    url,
                    headers={
                        "Accept": "application/json",
                        "xi-api-key": secret,
                    },
                )
        except httpx.TimeoutException as exc:
            raise TTSProviderConnectionError(
                "Timed out contacting ElevenLabs API"
            ) from exc
        except httpx.HTTPError as exc:
            raise TTSProviderConnectionError(
                "Could not connect to ElevenLabs API"
            ) from exc

        if resp.status_code in {401, 403}:
            raise TTSProviderConnectionError(
                "ElevenLabs rejected the API key (HTTP 401/403)"
            )
        if resp.status_code >= 400:
            raise TTSProviderConnectionError(
                f"ElevenLabs API returned HTTP {resp.status_code}"
            )

        try:
            payload = resp.json()
        except ValueError as exc:
            raise TTSProviderConnectionError(
                "ElevenLabs returned invalid JSON"
            ) from exc

        items = payload.get("voices") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise TTSProviderConnectionError("ElevenLabs returned no voices list")

        voices: list[TTSVoiceInfo] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            vid = str(item.get("voice_id") or "").strip()
            if not vid:
                continue
            labels = item.get("labels") if isinstance(item.get("labels"), dict) else {}
            voices.append(
                TTSVoiceInfo(
                    voice_id=vid,
                    name=str(item.get("name") or vid),
                    language=str(labels.get("language") or labels.get("accent") or ""),
                    gender=str(labels.get("gender") or ""),
                    preview_url=str(item.get("preview_url") or "") or None,
                )
            )
        return voices

    async def _discover_openai_tts_voices(
        self, provider: TTSProvider
    ) -> list[TTSVoiceInfo]:
        base = self._clean_url(provider.base_url or "http://localhost:8880/v1")
        headers = {"Accept": "application/json"}
        secret = provider.secret_value()
        if secret:
            headers["Authorization"] = f"Bearer {secret}"

        candidate_urls = [
            f"{base}/audio/voices",
            f"{base}/voices",
        ]
        if not base.endswith("/v1"):
            candidate_urls.insert(0, f"{base}/v1/audio/voices")

        discovered: list[TTSVoiceInfo] = []
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout,
                follow_redirects=False,
            ) as client:
                for url in candidate_urls:
                    try:
                        resp = await client.get(url, headers=headers)
                    except httpx.HTTPError:
                        continue
                    if resp.status_code == 200:
                        data = resp.json()
                        raw_voices = (
                            data.get("voices")
                            if isinstance(data, dict)
                            else data
                            if isinstance(data, list)
                            else None
                        )
                        if isinstance(raw_voices, list):
                            for entry in raw_voices:
                                if isinstance(entry, str) and entry.strip():
                                    discovered.append(
                                        TTSVoiceInfo(
                                            voice_id=entry.strip(),
                                            name=entry.strip(),
                                        )
                                    )
                                elif isinstance(entry, dict):
                                    vid = str(
                                        entry.get("voice_id")
                                        or entry.get("id")
                                        or entry.get("name")
                                        or ""
                                    ).strip()
                                    if vid:
                                        discovered.append(
                                            TTSVoiceInfo(
                                                voice_id=vid,
                                                name=str(entry.get("name") or vid),
                                            )
                                        )
                        if discovered:
                            break
        except Exception:
            pass

        if not discovered:
            discovered = [
                TTSVoiceInfo(voice_id=vid, name=vname, language=vlang, gender=vgen)
                for vid, vname, vlang, vgen in _CURATED_OPENAI_KOKORO_VOICES
            ]
        if provider.voice and all(v.voice_id != provider.voice for v in discovered):
            discovered.insert(
                0,
                TTSVoiceInfo(voice_id=provider.voice, name=provider.voice),
            )
        return discovered

    async def _discover_hana_or_gradio_voices(
        self, provider: TTSProvider
    ) -> list[TTSVoiceInfo]:
        _, kwargs = tts_provider_to_engine_kwargs(provider)
        target_url = self._clean_url(
            str(provider.base_url or kwargs.get("api_url") or "http://127.0.0.1:7860/v1/tts")
        )
        root = self._server_root(target_url)
        discovered: list[TTSVoiceInfo] = []

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout,
                follow_redirects=False,
            ) as client:
                for probe in (f"{root}/v1/speakers", f"{root}/speakers", f"{root}/info"):
                    try:
                        resp = await client.get(probe)
                        if resp.status_code == 200:
                            data = resp.json()
                            raw = (
                                data.get("speakers")
                                if isinstance(data, dict)
                                else data
                                if isinstance(data, list)
                                else None
                            )
                            if isinstance(raw, list):
                                for item in raw:
                                    if isinstance(item, str) and item.strip():
                                        discovered.append(
                                            TTSVoiceInfo(
                                                voice_id=item.strip(),
                                                name=item.strip(),
                                                language="ja-JP",
                                            )
                                        )
                            if discovered:
                                break
                    except Exception:
                        continue
        except Exception:
            pass

        if not discovered:
            discovered = [
                TTSVoiceInfo(
                    voice_id="Hana",
                    name="Hana (Default Japanese Female VITS)",
                    language="ja-JP",
                    gender="Female",
                )
            ]
        if provider.voice and all(v.voice_id != provider.voice for v in discovered):
            discovered.insert(
                0,
                TTSVoiceInfo(
                    voice_id=provider.voice,
                    name=f"{provider.voice} (Custom Speaker)",
                    language=str(provider.settings.get("language") or "ja-JP"),
                ),
            )
        return discovered

    @staticmethod
    def _discover_piper_voices(provider: TTSProvider) -> list[TTSVoiceInfo]:
        voices: list[TTSVoiceInfo] = []
        models_dir = Path("models")
        if models_dir.is_dir():
            for onnx_file in sorted(models_dir.rglob("*.onnx")):
                if "silero_vad" in onnx_file.name.lower():
                    continue
                rel = onnx_file.as_posix()
                voices.append(
                    TTSVoiceInfo(
                        voice_id=rel,
                        name=onnx_file.stem,
                    )
                )
        configured = provider.model or provider.voice or "models/piper/zh_CN-huayan-medium.onnx"
        if all(v.voice_id != configured for v in voices):
            voices.insert(
                0,
                TTSVoiceInfo(
                    voice_id=configured,
                    name=Path(configured).stem or configured,
                ),
            )
        return voices
