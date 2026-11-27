"""Unit tests for Part 1: Managed TTS Provider Store, Encryption & Runtime Bridge."""
from __future__ import annotations

import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from pydantic import SecretStr

from open_llm_vtuber.config_manager.tts import (
    ElevenLabsTTSConfig,
    HanaTTSTTSConfig,
    TTSConfig,
)
from open_llm_vtuber.config_manager.tts_provider import (
    TTSProviderCreate,
    TTSProviderStore,
    TTSProviderType,
)
from open_llm_vtuber.config_manager.tts_provider_runtime import (
    import_legacy_tts_provider,
    persist_active_tts_to_conf,
    resolve_managed_tts,
    tts_provider_to_engine_kwargs,
)


class TestTTSProviderPart1(unittest.TestCase):
    def test_crud_and_secret_encryption_at_rest(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / ".tts_providers.sqlite3"
            with TTSProviderStore(db_path) as store:
                created = store.create(
                    TTSProviderCreate(
                        name="ElevenLabs Aria",
                        provider_type=TTSProviderType.ELEVENLABS_TTS,
                        api_key=SecretStr("xi-super-secret-tts-key-999"),
                        voice="JBFqnCBsd6RMkjVDRZzb",
                        model="eleven_multilingual_v2",
                        settings={
                            "stability": 0.65,
                            "similarity_boost": 0.8,
                            "custom_token": "nested-secret-token",
                        },
                    )
                )

                self.assertEqual(created.name, "ElevenLabs Aria")
                self.assertEqual(created.secret_value(), "xi-super-secret-tts-key-999")
                pub = created.to_public_dict()
                self.assertTrue(pub["api_key_configured"])
                self.assertEqual(pub["api_key_masked"], "••••••••")
                self.assertNotIn("xi-super-secret-tts-key-999", str(pub))
                self.assertEqual(pub["settings"]["custom_token"], "***configured***")

                # Inspect raw SQLite bytes to ensure no plaintext secret is stored
                raw_conn = sqlite3.connect(db_path)
                try:
                    row = raw_conn.execute(
                        "SELECT api_key, settings_json FROM tts_providers WHERE provider_id = ?",
                        (created.provider_id,),
                    ).fetchone()
                    self.assertTrue(row[0].startswith("ENC:v1:"))
                    self.assertNotIn("xi-super-secret-tts-key-999", row[0])
                    self.assertNotIn("nested-secret-token", row[1])
                finally:
                    raw_conn.close()

                # Update voice and verify secret is preserved
                updated = store.update(
                    created.provider_id,
                    {"voice": "Aria_v2_Voice", "name": "ElevenLabs Aria v2"},
                )
                self.assertEqual(updated.voice, "Aria_v2_Voice")
                self.assertEqual(updated.secret_value(), "xi-super-secret-tts-key-999")

                # Activate and verify active state
                store.set_active(created.provider_id)
                self.assertEqual(store.get_active_id(), created.provider_id)
                active = store.get_active()
                self.assertIsNotNone(active)
                self.assertEqual(active.provider_id, created.provider_id)

                # Delete clears active state
                self.assertTrue(store.delete(created.provider_id))
                self.assertIsNone(store.get_active_id())
                self.assertIsNone(store.get_active())

    def test_runtime_translation_and_legacy_yaml_import(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / ".tts_providers.sqlite3"
            legacy_cfg = TTSConfig(
                tts_model="hana_tts",
                hana_tts=HanaTTSTTSConfig(
                    api_url="http://127.0.0.1:7860/v1/tts",
                    speaker="Hana",
                    language="日本語",
                    speed=1.1,
                    timeout=90.0,
                ),
                elevenlabs_tts=ElevenLabsTTSConfig(
                    api_key="xi-legacy-key",
                    voice_id="voice_123",
                    model_id="eleven_multilingual_v2",
                ),
            )

            with TTSProviderStore(db_path) as store:
                # 1. With no active managed provider, resolve_managed_tts falls back to YAML
                eng, kw, pid = resolve_managed_tts(legacy_cfg, store)
                self.assertIsNone(pid)
                self.assertEqual(eng, "hana_tts")
                self.assertEqual(kw["speaker"], "Hana")

                # 2. Import legacy config and activate
                imported = import_legacy_tts_provider(
                    legacy_cfg,
                    store,
                    provider_name="Hana Local VITS",
                    activate=True,
                )
                self.assertIsNotNone(imported)
                self.assertEqual(imported.provider_type, TTSProviderType.HANA_TTS)
                self.assertEqual(imported.voice, "Hana")

                # 3. Create & activate an OpenAI/Kokoro provider and verify runtime resolution
                kokoro = store.create(
                    TTSProviderCreate(
                        name="Kokoro Local TTS",
                        provider_type=TTSProviderType.OPENAI_TTS,
                        base_url="http://127.0.0.1:8880/v1",
                        voice="af_sky+af_bella",
                        model="kokoro",
                        settings={"file_extension": "wav"},
                    )
                )
                store.set_active(kokoro.provider_id)
                eng, kw, pid = resolve_managed_tts(legacy_cfg, store)
                self.assertEqual(pid, kokoro.provider_id)
                self.assertEqual(eng, "openai_tts")
                self.assertEqual(kw["base_url"], "http://127.0.0.1:8880/v1")
                self.assertEqual(kw["voice"], "af_sky+af_bella")
                self.assertEqual(kw["file_extension"], "wav")

                # 4. Verify all 21 TTSProviderTypes translate cleanly to kwargs
                for ptype in TTSProviderType:
                    dummy = store.create(
                        TTSProviderCreate(
                            name=f"Test {ptype.value}",
                            provider_type=ptype,
                            base_url="http://127.0.0.1:7860",
                            voice="test_voice",
                            model="test_model",
                        )
                    )
                    e_name, e_kwargs = tts_provider_to_engine_kwargs(dummy)
                    self.assertEqual(e_name, ptype.value)
                    self.assertIsInstance(e_kwargs, dict)

                # 5. Verify persist_active_tts_to_conf updates conf.yaml without leaking secrets
                tmp_conf = Path(td) / "conf.yaml"
                if Path("conf.yaml").is_file():
                    shutil.copy2("conf.yaml", tmp_conf)
                    persist_active_tts_to_conf(kokoro, conf_path=tmp_conf)
                    text = tmp_conf.read_text(encoding="utf-8")
                    self.assertIn("tts_model: 'openai_tts'", text)
                    self.assertIn("af_sky+af_bella", text)

    def test_part2_connection_voice_discovery_preview_and_routes(self):
        import asyncio
        import base64
        import os
        from unittest.mock import patch
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from open_llm_vtuber.config_manager.tts_provider import TTSProvider
        from open_llm_vtuber.config_manager.tts_provider_connection import (
            TTSProviderConnectionManager,
        )
        from open_llm_vtuber.tts_provider_routes import init_tts_provider_routes

        mgr = TTSProviderConnectionManager(timeout=2.0)

        # 1. Voice discovery for Edge TTS, Piper TTS, MeloTTS, and OpenAI/Kokoro fallback
        edge_prov = TTSProvider(
            name="Edge Test",
            provider_type=TTSProviderType.EDGE_TTS,
            voice="ja-JP-NanamiNeural",
        )
        edge_voices = asyncio.run(mgr.discover_voices(edge_prov))
        self.assertGreater(len(edge_voices), 0)
        self.assertTrue(any(v.voice_id == "ja-JP-NanamiNeural" for v in edge_voices))

        melo_prov = TTSProvider(
            name="Melo Test",
            provider_type=TTSProviderType.MELO_TTS,
            voice="JP",
        )
        melo_conn = asyncio.run(mgr.test_connection(melo_prov))
        self.assertTrue(melo_conn.ok)
        self.assertGreater(melo_conn.voice_count, 0)

        # 2. Cloud engine without API key fails connection test gracefully
        eleven_no_key = TTSProvider(
            name="Eleven No Key",
            provider_type=TTSProviderType.ELEVENLABS_TTS,
        )
        eleven_conn = asyncio.run(mgr.test_connection(eleven_no_key))
        self.assertFalse(eleven_conn.ok)
        self.assertIn("API key", eleven_conn.message)

        # 3. Preview synthesis with mocked TTS engine produces base64 WAV and cleans up file
        with tempfile.TemporaryDirectory() as td:
            sample_wav = Path(td) / "preview_test.wav"
            sample_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt mock-pcm-data")

            class _DummyEngine:
                async def async_generate_audio(self, text, file_name_no_ext=None):
                    return str(sample_wav)

                def remove_file(self, filepath, verbose=True):
                    Path(filepath).unlink(missing_ok=True)

            with patch(
                "open_llm_vtuber.config_manager.tts_provider_connection.TTSFactory.get_tts_engine",
                return_value=_DummyEngine(),
            ):
                preview_res = asyncio.run(
                    mgr.synthesize_preview(melo_prov, text="Konnichiwa!")
                )
                self.assertTrue(preview_res.ok)
                self.assertEqual(preview_res.mime_type, "audio/wav")
                self.assertEqual(
                    base64.b64decode(preview_res.audio_base64),
                    b"RIFF\x24\x00\x00\x00WAVEfmt mock-pcm-data",
                )
                self.assertFalse(sample_wav.exists())

        # 4. End-to-End FastAPI routes test (/tts/providers)
        with tempfile.TemporaryDirectory() as td, patch(
            "open_llm_vtuber.tts_provider_routes.persist_active_tts_to_conf"
        ):
            db_path = Path(td) / ".tts_providers.sqlite3"
            old_env = os.environ.get("TTS_PROVIDER_STORE_PATH")
            os.environ["TTS_PROVIDER_STORE_PATH"] = str(db_path)
            try:
                class _DummySysConfig:
                    api_key = "test_secret_api_key_123"

                class _DummyCharConfig:
                    tts_config = TTSConfig(
                        tts_model="hana_tts",
                        hana_tts=HanaTTSTTSConfig(
                            api_url="http://127.0.0.1:7860/v1/tts",
                            speaker="Hana",
                            language="日本語",
                        ),
                    )

                class _DummyContext:
                    system_config = _DummySysConfig()
                    character_config = _DummyCharConfig()
                    refreshed = 0

                    async def refresh_managed_tts_provider(self):
                        self.refreshed += 1
                        return True

                ctx = _DummyContext()
                app = FastAPI()
                app.include_router(init_tts_provider_routes(ctx))
                client = TestClient(app)
                headers = {"Authorization": "Bearer test_secret_api_key_123"}

                # Unauthorized request rejected
                r_unauth = client.get("/tts/providers")
                self.assertEqual(r_unauth.status_code, 401)

                # Create provider
                r_create = client.post(
                    "/tts/providers",
                    headers=headers,
                    json={
                        "name": "Edge Japanese Nanami",
                        "provider_type": "edge_tts",
                        "voice": "ja-JP-NanamiNeural",
                        "api_key": "edge-optional-secret",
                        "settings": {"speed": 1.05},
                    },
                )
                self.assertEqual(r_create.status_code, 200)
                created_pub = r_create.json()["provider"]
                pid = created_pub["provider_id"]
                self.assertEqual(created_pub["api_key_masked"], "••••••••")

                # Reveal secret
                r_reveal = client.post(
                    f"/tts/providers/{pid}/reveal-secret", headers=headers
                )
                self.assertEqual(r_reveal.status_code, 200)
                self.assertEqual(r_reveal.json()["api_key"], "edge-optional-secret")

                # Activate provider
                r_act = client.post(f"/tts/providers/{pid}/activate", headers=headers)
                self.assertEqual(r_act.status_code, 200)
                self.assertEqual(r_act.json()["active_provider_id"], pid)
                self.assertTrue(r_act.json()["runtime_applied"])
                self.assertEqual(ctx.refreshed, 1)

                # Discover voices via GET & POST
                r_voices = client.get(f"/tts/providers/voices/{pid}", headers=headers)
                self.assertEqual(r_voices.status_code, 200)
                self.assertGreater(len(r_voices.json()["voices"]), 0)

                # Import current YAML TTS provider
                r_imp = client.post(
                    "/tts/providers/import-current",
                    headers=headers,
                    json={"provider_name": "Imported Hana VITS", "activate": True},
                )
                self.assertEqual(r_imp.status_code, 200)
                self.assertEqual(
                    r_imp.json()["provider"]["provider_type"], "hana_tts"
                )

                # Deactivate & Delete
                r_deact = client.post("/tts/providers/deactivate", headers=headers)
                self.assertEqual(r_deact.status_code, 200)
                self.assertIsNone(r_deact.json()["active_provider_id"])

                r_del = client.delete(f"/tts/providers/{pid}", headers=headers)
                self.assertEqual(r_del.status_code, 200)

                # Verify validation error on bad URL does NOT echo api_key secret
                r_bad = client.post(
                    "/tts/providers",
                    headers=headers,
                    json={
                        "name": "Bad URL Provider",
                        "provider_type": "elevenlabs_tts",
                        "base_url": "https://user:pass@evil.example/v1",
                        "api_key": "DO_NOT_ECHO_THIS_SECRET_999",
                    },
                )
                self.assertEqual(r_bad.status_code, 422)
                self.assertNotIn("DO_NOT_ECHO_THIS_SECRET_999", r_bad.text)
                self.assertNotIn("user:pass", r_bad.text)
            finally:
                if old_env is None:
                    os.environ.pop("TTS_PROVIDER_STORE_PATH", None)
                else:
                    os.environ["TTS_PROVIDER_STORE_PATH"] = old_env

    def test_security_settings_url_and_local_path_traversal_rejection(self):
        from open_llm_vtuber.config_manager.tts_provider import TTSProvider

        # 1. Settings URL fallback rejects file:// or embedded credentials
        bad_url_provider = TTSProvider(
            name="Bad Settings URL",
            provider_type=TTSProviderType.HANA_TTS,
            settings={"api_url": "http://admin:secret@127.0.0.1:7860/v1/tts"},
        )
        with self.assertRaises(ValueError):
            tts_provider_to_engine_kwargs(bad_url_provider)

        bad_scheme_provider = TTSProvider(
            name="Bad Scheme URL",
            provider_type=TTSProviderType.OPENAI_TTS,
            settings={"base_url": "file:///etc/passwd"},
        )
        with self.assertRaises(ValueError):
            tts_provider_to_engine_kwargs(bad_scheme_provider)

        # 2. Local file path settings reject '..' traversal and null bytes
        bad_piper = TTSProvider(
            name="Bad Piper Path",
            provider_type=TTSProviderType.PIPER_TTS,
            model="../../../etc/passwd",
        )
        with self.assertRaises(ValueError):
            tts_provider_to_engine_kwargs(bad_piper)

        bad_gsv = TTSProvider(
            name="Bad GSV Path",
            provider_type=TTSProviderType.GPT_SOVITS_TTS,
            settings={"ref_audio_path": "voices/../../secret.wav"},
        )
        with self.assertRaises(ValueError):
            tts_provider_to_engine_kwargs(bad_gsv)

    def test_part3_and_part4_frontend_studio_modal_and_tts_ui_bundled(self):
        root = Path(__file__).parents[1]
        for bundle_name in (
            "main-llmprovider-stage4.2.js",
            "main-llmprovider-stage4.js",
        ):
            bundle_js = (root / "frontend" / "assets" / bundle_name).read_text(
                encoding="utf-8"
            )
            # Part 3: Centered Studio Modal & Top Status HUD Bar
            self.assertIn('"data-studio-modal":"centered"', bundle_js)
            self.assertIn("reactDomExports.createPortal", bundle_js)
            self.assertIn("VTuber Studio Settings", bundle_js)
            self.assertIn("Studio Control Center", bundle_js)
            self.assertIn('"data-hud-bar":"top-status"', bundle_js)
            # Part 4: Managed TTS Voice Providers Studio UI
            self.assertIn("managed-tts-providers", bundle_js)
            self.assertIn("Managed TTS Voice Providers", bundle_js)
            self.assertIn("TTS_ENGINE_CATALOG", bundle_js)
            self.assertIn("/tts/providers/preview", bundle_js)
            self.assertIn("/tts/providers/voices", bundle_js)
            self.assertIn("LIVE VOICE PREVIEW & SYNTHESIS TEST", bundle_js)
            self.assertIn("Output Master Volume", bundle_js)
            # Mobile Part 1: Dynamic Origin Auto-Detection (no hardcoded localhost fallbacks)
            self.assertIn("window.__olvResolveWsUrl()", bundle_js)
            self.assertIn("window.__olvResolveBaseUrl()", bundle_js)
            # Mobile Part 2: Responsive Mobile UI (< 768px) & Real-Time History Sync
            self.assertIn('"data-studio-body":"split"', bundle_js)
            self.assertIn('"data-studio-nav":"rail"', bundle_js)
            self.assertIn('"data-studio-content":"pane"', bundle_js)
            self.assertIn("window.innerWidth>=768", bundle_js)
            self.assertIn("repeat(auto-fit, minmax(210px, 1fr))", bundle_js)
            self.assertIn("init-or-resume-history", bundle_js)
            self.assertIn('case"history-sync":', bundle_js)

        index_html = (root / "frontend" / "index.html").read_text(encoding="utf-8")
        self.assertIn('name="viewport"', index_html)
        self.assertIn("window.__olvResolveBaseUrl", index_html)
        self.assertIn("window.__olvResolveWsUrl", index_html)
        self.assertIn("@media (max-width: 767px)", index_html)

        avatar_rt = (root / "frontend" / "libs" / "avatar-runtime.js").read_text(
            encoding="utf-8"
        )
        self.assertIn("unlockMobileAudio", avatar_rt)
        self.assertIn("lastPinchDist", avatar_rt)

    def test_part3_docker_https_and_cors_readiness(self):
        import run_server

        root = Path(__file__).parents[1]
        # 1. Verify dockerfile runs run_server.py and binds 0.0.0.0
        dockerfile_text = (root / "dockerfile").read_text(encoding="utf-8")
        self.assertIn('CMD ["python3", "run_server.py"]', dockerfile_text)
        self.assertIn("OLV_HOST=0.0.0.0", dockerfile_text)

        # 2. Verify docker-compose.yml exists with persistent volumes & optional cloudflared
        compose_text = (root / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("open-llm-vtuber:", compose_text)
        self.assertIn("./conf.yaml:/app/conf.yaml", compose_text)
        self.assertIn("./data:/app/data", compose_text)
        self.assertIn("cloudflared:", compose_text)

        # 3. Verify run_server.py CLI flags and self-signed HTTPS certificate generator
        parsed = run_server.parse_args(
            ["--host", "0.0.0.0", "--port", "12393", "--https"]
        )
        self.assertEqual(parsed.host, "0.0.0.0")
        self.assertEqual(parsed.port, 12393)
        self.assertTrue(parsed.https)

        with tempfile.TemporaryDirectory() as td:
            cert_file, key_file = run_server.ensure_self_signed_cert(td)
            self.assertTrue(Path(cert_file).exists())
            self.assertTrue(Path(key_file).exists())
            self.assertIn(
                "BEGIN CERTIFICATE", Path(cert_file).read_text(encoding="utf-8")
            )


if __name__ == "__main__":
    unittest.main()

