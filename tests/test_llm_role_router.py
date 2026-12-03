"""Unit and API tests for Multi-LLM Role Router (Part 1)."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from open_assistant.config_manager.llm_provider import (
    LLMProviderCreate,
    LLMProviderStore,
    LLMProviderType,
    LLMRole,
)
from open_assistant.config_manager.llm_provider_runtime import (
    build_stateless_llm_from_provider,
    load_managed_role_llms,
)
from open_assistant.llm_provider_routes import init_llm_provider_routes


class _FakeVisionSupportedLLM:
    async def chat_completion(self, messages, system=None, tools=None):
        yield "OK"


class _FakeTextOnlyLLM:
    async def chat_completion(self, messages, system=None, tools=None):
        yield "Error calling the chat endpoint: Multimodal data provided, but model does not support multimodal requests."


class TestLLMRoleRouterPart1(unittest.TestCase):
    def test_role_store_persistence_and_cleanup_on_disable_and_delete(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / ".llm_providers.sqlite3"
            with LLMProviderStore(db_path) as store:
                main_p = store.create(
                    LLMProviderCreate(
                        name="Local Qwen3",
                        provider_type=LLMProviderType.OLLAMA,
                        base_url="http://127.0.0.1:11434",
                        model="qwen3:14b",
                    )
                )
                vision_p = store.create(
                    LLMProviderCreate(
                        name="Gemini Vision",
                        provider_type=LLMProviderType.GEMINI,
                        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                        api_key="test-gemini-key",
                        model="gemini-2.0-flash",
                    )
                )
                coding_p = store.create(
                    LLMProviderCreate(
                        name="Claude Sonnet",
                        provider_type=LLMProviderType.ANTHROPIC,
                        base_url="https://api.anthropic.com",
                        api_key="test-claude-key",
                        model="claude-3-5-sonnet-20241022",
                    )
                )

                store.set_role_provider(LLMRole.MAIN, main_p.provider_id)
                store.set_role_provider(LLMRole.VISION, vision_p.provider_id)
                store.set_role_provider(LLMRole.CODING, coding_p.provider_id)

                # Backward compatibility: MAIN role mirrors active_provider_id
                self.assertEqual(store.get_active_id(), main_p.provider_id)
                roles = store.get_role_assignments()
                self.assertEqual(
                    roles,
                    {
                        "main": main_p.provider_id,
                        "vision": vision_p.provider_id,
                        "coding": coding_p.provider_id,
                        "automation": None,
                    },
                )

                # Per-role model override does NOT mutate the saved provider
                store.set_role_provider(
                    LLMRole.VISION, main_p.provider_id, model="qwen2.5vl:3b"
                )
                self.assertEqual(
                    store.get_provider_for_role(LLMRole.VISION).model, "qwen2.5vl:3b"
                )
                self.assertEqual(
                    store.get_provider_for_role(LLMRole.MAIN).model, "qwen3:14b"
                )
                self.assertEqual(store.require(main_p.provider_id).model, "qwen3:14b")
                self.assertEqual(
                    store.get_role_configs()["vision"],
                    {"provider_id": main_p.provider_id, "model": "qwen2.5vl:3b"},
                )
                # Restore vision_p for disable test below
                store.set_role_provider(LLMRole.VISION, vision_p.provider_id)

                # Disabling a provider clears its role assignment
                store.update(vision_p.provider_id, {"enabled": False})
                self.assertIsNone(store.get_role_provider_id(LLMRole.VISION))
                with self.assertRaises(ValueError):
                    store.set_role_provider(LLMRole.VISION, vision_p.provider_id)

                # Deleting a provider clears its role assignment
                store.delete(coding_p.provider_id)
                self.assertIsNone(store.get_role_provider_id(LLMRole.CODING))
                self.assertEqual(store.get_role_provider_id(LLMRole.MAIN), main_p.provider_id)

    def test_lazy_sidecar_ollama_and_cloud_llm_builder(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / ".llm_providers.sqlite3"
            with LLMProviderStore(db_path) as store:
                ollama_vision = store.create(
                    LLMProviderCreate(
                        name="Ollama Vision",
                        provider_type=LLMProviderType.OLLAMA,
                        base_url="http://127.0.0.1:11434",
                        model="qwen2.5vl:3b",
                    )
                )
                claude_coding = store.create(
                    LLMProviderCreate(
                        name="Claude Coder",
                        provider_type=LLMProviderType.ANTHROPIC,
                        base_url="https://api.anthropic.com",
                        api_key="sk-ant-test-key",
                        model="claude-3-5-sonnet-20241022",
                    )
                )
                store.set_role_provider(LLMRole.VISION, ollama_vision.provider_id)
                store.set_role_provider(LLMRole.CODING, claude_coding.provider_id)

                with patch("open_assistant.agent.stateless_llm_factory.LLMFactory.create_llm") as mock_create:
                    mock_create.side_effect = lambda key, **kwargs: (key, kwargs)
                    role_llms, role_meta = load_managed_role_llms(store)

                    # Ollama sidecar uses openai_compatible_llm (lazy, no eager VRAM preload)
                    self.assertEqual(role_llms["vision"][0], "openai_compatible_llm")
                    self.assertEqual(
                        role_llms["vision"][1]["base_url"], "http://127.0.0.1:11434/v1"
                    )
                    self.assertEqual(role_llms["vision"][1]["model"], "qwen2.5vl:3b")

                    # Cloud Claude provider maps to claude_llm
                    self.assertEqual(role_llms["coding"][0], "claude_llm")
                    self.assertEqual(role_llms["coding"][1]["model"], "claude-3-5-sonnet-20241022")
                    self.assertIsNone(role_llms["automation"])

                    self.assertEqual(role_meta["vision"]["model"], "qwen2.5vl:3b")
                    self.assertEqual(role_meta["coding"]["provider_type"], "anthropic")

                # Explicit preload_ollama=True keeps ollama_llm factory key
                with patch("open_assistant.agent.stateless_llm_factory.LLMFactory.create_llm") as mock_create:
                    mock_create.side_effect = lambda key, **kwargs: (key, kwargs)
                    res = build_stateless_llm_from_provider(ollama_vision, preload_ollama=True)
                    self.assertEqual(res[0], "ollama_llm")

    def test_role_routes_and_vision_probe_endpoints(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / ".llm_providers.sqlite3"
            old_env = os.environ.get("LLM_PROVIDER_STORE_PATH")
            os.environ["LLM_PROVIDER_STORE_PATH"] = str(db_path)
            try:
                class _DummySysConfig:
                    api_key = "test_role_api_key_xyz"

                class _DummyContext:
                    system_config = _DummySysConfig()
                    main_refreshed = 0
                    roles_refreshed = 0

                    async def refresh_managed_llm_provider(self):
                        self.main_refreshed += 1
                        return True

                    async def refresh_managed_llm_roles(self):
                        self.roles_refreshed += 1
                        return True

                ctx = _DummyContext()
                app = FastAPI()
                app.include_router(init_llm_provider_routes(ctx))
                client = TestClient(app)
                headers = {"Authorization": "Bearer test_role_api_key_xyz"}

                # Create two providers (local + cloud)
                r1 = client.post(
                    "/llm/providers",
                    headers=headers,
                    json={
                        "name": "Local Main",
                        "provider_type": "ollama",
                        "base_url": "http://127.0.0.1:11434",
                        "model": "qwen3:14b",
                    },
                )
                self.assertEqual(r1.status_code, 200)
                p_main = r1.json()["provider"]["provider_id"]

                r2 = client.post(
                    "/llm/providers",
                    headers=headers,
                    json={
                        "name": "Cloud Vision",
                        "provider_type": "gemini",
                        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                        "api_key": "fake-cloud-key",
                        "model": "gemini-2.0-flash",
                    },
                )
                self.assertEqual(r2.status_code, 200)
                p_vision = r2.json()["provider"]["provider_id"]

                # Invalid role rejected with 422
                r_bad = client.put(
                    "/llm/providers/roles/unknown_role",
                    headers=headers,
                    json={"provider_id": p_main},
                )
                self.assertEqual(r_bad.status_code, 422)

                # Assign MAIN triggers refresh_managed_llm_provider
                r_assign_main = client.put(
                    "/llm/providers/roles/main",
                    headers=headers,
                    json={"provider_id": p_main},
                )
                self.assertEqual(r_assign_main.status_code, 200)
                self.assertEqual(ctx.main_refreshed, 1)
                self.assertEqual(r_assign_main.json()["role_assignments"]["main"], p_main)

                # Assign VISION triggers refresh_managed_llm_roles (not full main rebuild)
                r_assign_vision = client.put(
                    "/llm/providers/roles/vision",
                    headers=headers,
                    json={"provider_id": p_vision},
                )
                self.assertEqual(r_assign_vision.status_code, 200)
                self.assertEqual(ctx.roles_refreshed, 1)
                self.assertEqual(ctx.main_refreshed, 1)

                # GET /llm/providers includes role_assignments
                r_list = client.get("/llm/providers", headers=headers)
                self.assertEqual(r_list.status_code, 200)
                self.assertEqual(
                    r_list.json()["role_assignments"],
                    {"main": p_main, "vision": p_vision, "coding": None, "automation": None},
                )

                # Vision capability probe: supported model -> 200 OK
                with patch(
                    "open_assistant.llm_provider_routes.build_stateless_llm_from_provider",
                    return_value=_FakeVisionSupportedLLM(),
                ):
                    r_v_ok = client.post("/llm/providers/roles/vision/test", headers=headers)
                    self.assertEqual(r_v_ok.status_code, 200)
                    self.assertTrue(r_v_ok.json()["vision_supported"])

                # Vision capability probe: text-only model -> 502 with clear message
                with patch(
                    "open_assistant.llm_provider_routes.build_stateless_llm_from_provider",
                    return_value=_FakeTextOnlyLLM(),
                ):
                    r_v_fail = client.post(
                        "/llm/providers/roles/vision/test",
                        headers=headers,
                        json={"provider_id": p_main},
                    )
                    self.assertEqual(r_v_fail.status_code, 502)
                    self.assertFalse(r_v_fail.json()["vision_supported"])
                    self.assertIn("text-only", r_v_fail.json()["message"].lower())

                # Clear VISION role
                r_clear = client.put(
                    "/llm/providers/roles/vision",
                    headers=headers,
                    json={"provider_id": None},
                )
                self.assertEqual(r_clear.status_code, 200)
                self.assertIsNone(r_clear.json()["role_assignments"]["vision"])
            finally:
                if old_env is None:
                    os.environ.pop("LLM_PROVIDER_STORE_PATH", None)
                else:
                    os.environ["LLM_PROVIDER_STORE_PATH"] = old_env

    def test_part2_vision_sidecar_strips_images_and_injects_observation(self):
        import asyncio
        from open_assistant.agent.agents.basic_memory_agent import BasicMemoryAgent
        from open_assistant.agent.input_types import (
            BatchInput,
            ImageData,
            ImageSource,
            TextData,
            TextSource,
        )
        from open_assistant.agent.stateless_llm.stateless_llm_interface import (
            StatelessLLMInterface,
        )
        from open_assistant.config_manager.tts_preprocessor import (
            TTSPreprocessorConfig,
            TranslatorConfig,
        )

        class _DummyLive2D:
            def extract_emotion(self, text):
                return []

        class _RecordingVisionLLM(StatelessLLMInterface):
            def __init__(self):
                self.seen_messages = []

            async def chat_completion(self, messages, system=None, tools=None):
                self.seen_messages.append(messages)
                yield "The user's screen shows VS Code open to Python code."

        class _TextOnlyMainLLM(StatelessLLMInterface):
            def __init__(self):
                self.seen_messages = []

            async def chat_completion(self, messages, system=None, tools=None):
                self.seen_messages.append(messages)
                # Ensure NO raw image_url blocks ever reach a text-only Main Brain
                for msg in messages:
                    content = msg.get("content")
                    if isinstance(content, list):
                        for part in content:
                            if isinstance(part, dict) and part.get("type") == "image_url":
                                raise AssertionError("image_url leaked to Main Brain!")
                yield "I can see VS Code on your screen!"

        main_llm = _TextOnlyMainLLM()
        vision_llm = _RecordingVisionLLM()
        agent = BasicMemoryAgent(
            llm=main_llm,
            system="You are Hana.",
            live2d_model=_DummyLive2D(),
            tts_preprocessor_config=TTSPreprocessorConfig(
                remove_special_char=False,
                translator_config=TranslatorConfig(
                    translate_audio=False, translate_provider="deeplx"
                ),
            ),
            artifact_generation_enabled=False,
        )
        agent.set_role_llms(vision_llm=vision_llm)

        batch = BatchInput(
            texts=[TextData(source=TextSource.INPUT, content="Can you see my screen?")],
            images=[
                ImageData(
                    source=ImageSource.SCREEN,
                    data="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=",
                    mime_type="image/png",
                )
            ],
        )

        async def _run():
            outputs = []
            async for item in agent.chat(batch):
                outputs.append(item)
            return outputs

        with patch(
            "open_assistant.artifacts.memory_store.PersonalMemoryStore.add_memory",
            return_value=(None, "skipped"),
        ):
            outputs = asyncio.run(_run())
        self.assertGreater(len(outputs), 0)
        self.assertEqual(len(vision_llm.seen_messages), 1)
        self.assertGreaterEqual(len(main_llm.seen_messages), 1)
        main_payload_str = str(main_llm.seen_messages[0])
        self.assertIn("Visual Observation from user's screen/camera", main_payload_str)
        self.assertIn("VS Code", main_payload_str)
        self.assertNotIn("image_url", main_payload_str)

    def test_security_vision_sidecar_claude_events_and_max_length_cap(self):
        import asyncio
        from open_assistant.agent.input_types import ImageData, ImageSource
        from open_assistant.agent.stateless_llm.stateless_llm_interface import (
            StatelessLLMInterface,
        )
        from open_assistant.agent.vision_sidecar import (
            MAX_VISION_OBSERVATION_CHARS,
            analyze_images_with_vision_llm,
        )

        img = ImageData(
            source=ImageSource.SCREEN,
            data="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=",
            mime_type="image/png",
        )

        class _ClaudeErrorLLM(StatelessLLMInterface):
            async def chat_completion(self, messages, system=None, tools=None):
                yield {"type": "error", "message": "Invalid API key"}

        class _RunawayVisionLLM(StatelessLLMInterface):
            async def chat_completion(self, messages, system=None, tools=None):
                for _ in range(100):
                    yield {"type": "text_delta", "text": "A" * 200}

        res_err = asyncio.run(
            analyze_images_with_vision_llm([img], "What is on screen?", _ClaudeErrorLLM())
        )
        self.assertFalse(res_err.ok)
        self.assertIsNotNone(res_err.error)

        res_cap = asyncio.run(
            analyze_images_with_vision_llm([img], "What is on screen?", _RunawayVisionLLM())
        )
        self.assertTrue(res_cap.ok)
        self.assertLessEqual(len(res_cap.observation), MAX_VISION_OBSERVATION_CHARS)

    def test_part3_coding_and_automation_delegation_tools(self):
        import asyncio
        from open_assistant.agent.agents.basic_memory_agent import BasicMemoryAgent
        from open_assistant.agent.stateless_llm.stateless_llm_interface import (
            StatelessLLMInterface,
        )
        from open_assistant.config_manager.tts_preprocessor import (
            TTSPreprocessorConfig,
            TranslatorConfig,
        )

        class _DummyLive2D:
            def extract_emotion(self, text):
                return []

        class _StubMainLLM(StatelessLLMInterface):
            async def chat_completion(self, messages, system=None, tools=None):
                yield "Done"

        class _StubCodingLLM(StatelessLLMInterface):
            async def chat_completion(self, messages, system=None, tools=None):
                yield "def fib(n): return n if n < 2 else fib(n-1) + fib(n-2)"

        class _StubAutomationLLM(StatelessLLMInterface):
            async def chat_completion(self, messages, system=None, tools=None):
                yield {"type": "text_delta", "text": "Workflow triggered successfully."}

        agent = BasicMemoryAgent(
            llm=_StubMainLLM(),
            system="You are Hana.",
            live2d_model=_DummyLive2D(),
            tts_preprocessor_config=TTSPreprocessorConfig(
                remove_special_char=False,
                translator_config=TranslatorConfig(
                    translate_audio=False, translate_provider="deeplx"
                ),
            ),
            artifact_generation_enabled=False,
        )

        # Opt-in: neither coding nor automation tools are exposed by default
        self.assertEqual(agent._formatted_tools_openai, [])
        self.assertEqual(agent._formatted_tools_claude, [])

        # Assign both Coding and Automation roles (call twice to verify no duplication)
        agent.set_role_llms(
            coding_llm=_StubCodingLLM(),
            automation_llm=_StubAutomationLLM(),
        )
        agent.set_role_llms(
            coding_llm=_StubCodingLLM(),
            automation_llm=_StubAutomationLLM(),
        )
        openai_names = [t["function"]["name"] for t in agent._formatted_tools_openai]
        claude_names = [t["name"] for t in agent._formatted_tools_claude]
        self.assertEqual(
            openai_names,
            ["delegate_coding_task", "delegate_automation_task"],
        )
        self.assertEqual(
            claude_names,
            ["delegate_coding_task", "delegate_automation_task"],
        )

        # Execute both specialist tools via ToolExecutor
        async def _exec_tools():
            is_err_c, txt_c, _, _ = await agent._tool_executor.run_single_tool(
                "delegate_coding_task",
                "call_1",
                {"task": "Write a fibonacci function in Python"},
            )
            is_err_a, txt_a, _, _ = await agent._tool_executor.run_single_tool(
                "delegate_automation_task",
                "call_2",
                {"instruction": "Trigger nightly backup workflow"},
            )
            return is_err_c, txt_c, is_err_a, txt_a

        err_c, out_c, err_a, out_a = asyncio.run(_exec_tools())
        self.assertFalse(err_c)
        self.assertIn("def fib", out_c)
        self.assertFalse(err_a)
        self.assertIn("Workflow triggered", out_a)

        # Clearing roles removes both tools cleanly
        agent.set_role_llms(coding_llm=None, automation_llm=None)
        self.assertEqual(agent._formatted_tools_openai, [])
        self.assertEqual(agent._formatted_tools_claude, [])

    def test_part4_frontend_role_matrix_ui_bundled(self):
        root = Path(__file__).parents[1]
        for bundle_name in (
            "main-llmprovider-stage4.2.js",
            "main-llmprovider-stage4.js",
        ):
            bundle_js = (root / "frontend" / "assets" / bundle_name).read_text(
                encoding="utf-8"
            )
            self.assertIn('"data-llm-roles": "matrix"', bundle_js)
            self.assertIn("Active Model Roles (Local & Cloud)", bundle_js)
            self.assertIn("/llm/providers/roles/vision/test", bundle_js)
            self.assertIn("Test Vision", bundle_js)
            self.assertIn("renderRoleBadges", bundle_js)
            llm_fn_pos = bundle_js.find("function LLMProviders()")
            self.assertGreater(llm_fn_pos, 0)
            self.assertGreater(bundle_js.find("setRoleAssignments"), llm_fn_pos)
            self.assertGreater(bundle_js.find("visionTestStatus"), llm_fn_pos)


if __name__ == "__main__":
    unittest.main()

