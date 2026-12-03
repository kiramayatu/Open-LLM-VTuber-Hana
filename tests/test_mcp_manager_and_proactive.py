"""Unit and security tests for MCP Manager & Proactive Reminders (Part 1+)."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from open_assistant.config_manager.mcp_store import (
    MCPConfigStore,
    validate_mcp_server_input,
)
from open_assistant.mcpp.mcp_client import MCPClient, _StreamableHTTPClientSession
from open_assistant.mcpp.server_registry import ServerRegistry


class TestMCPStoreAndDualTransportPart1(unittest.TestCase):
    def test_encrypted_crud_secret_masking_and_legacy_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / ".mcp_servers.sqlite3"
            legacy_json = Path(tmp) / "mcp_servers.json"
            legacy_json.write_text(
                json.dumps(
                    {
                        "mcp_servers": {
                            "ddg": {
                                "command": "uvx",
                                "args": ["duckduckgo-mcp-server"],
                                "env": {"API_TOKEN": "legacy_secret_123"},
                            },
                            "bad_shell": {
                                "command": "bash",
                                "args": ["-c", "echo pwned"],
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )

            with MCPConfigStore(db_path) as store:
                imported = store.import_legacy_json(legacy_json)
                self.assertEqual(imported, 1)  # bad_shell rejected by command allowlist

                # Create n8n Streamable HTTP MCP server with encrypted Authorization header
                n8n = store.create_server(
                    name="n8n Calendar",
                    transport="streamable_http",
                    url="http://127.0.0.1:5678/mcp/calendar",
                    headers={"Authorization": "Bearer super_secret_n8n_token"},
                    allowed_tools=["create_calendar_event", "list_events"],
                    description="n8n Google Calendar workflow",
                )
                self.assertEqual(n8n.transport, "streamable_http")
                self.assertEqual(n8n.headers["Authorization"], "Bearer super_secret_n8n_token")

                # Public dict masks all secret values
                pub = n8n.to_public_dict()
                self.assertEqual(pub["masked_headers"], {"Authorization": "***"})
                self.assertNotIn("super_secret_n8n_token", json.dumps(pub))

                # Raw SQLite bytes must NOT contain plaintext secrets
                conn = sqlite3.connect(db_path)
                raw_rows = conn.execute("SELECT env_enc, headers_enc FROM mcp_servers").fetchall()
                conn.close()
                raw_blob = json.dumps(raw_rows)
                self.assertNotIn("super_secret_n8n_token", raw_blob)
                self.assertNotIn("legacy_secret_123", raw_blob)

                # Updating allowed_tools while passing masked header preserves the real secret
                updated = store.update_server(
                    n8n.server_id,
                    headers={"Authorization": "***"},
                    allowed_tools=["create_calendar_event"],
                )
                self.assertEqual(updated.headers["Authorization"], "Bearer super_secret_n8n_token")
                self.assertEqual(updated.allowed_tools, ["create_calendar_event"])
                self.assertEqual(store.get_all_allowed_tools(), ["create_calendar_event"])

                # Build ServerRegistry directly from enabled servers
                reg = ServerRegistry.from_servers(
                    [s.to_runtime_server() for s in store.get_enabled_servers()]
                )
                self.assertIsNotNone(reg.get_server("n8n Calendar"))
                self.assertEqual(reg.get_server("n8n Calendar").transport, "streamable_http")

                self.assertTrue(store.delete_server(n8n.server_id))
                self.assertIsNone(store.get_server(n8n.server_id))

    def test_security_validation_blocks_dangerous_commands_env_and_urls(self) -> None:
        # Disallowed stdio command
        with self.assertRaises(ValueError):
            validate_mcp_server_input(name="bad", transport="stdio", command="sh", args=["-c", "id"])

        # Blocked env override (LD_PRELOAD)
        with self.assertRaises(ValueError):
            validate_mcp_server_input(
                name="bad-env",
                transport="stdio",
                command="python3",
                args=["-m", "server"],
                env={"LD_PRELOAD": "/tmp/evil.so"},
            )

        # Blocked cloud metadata SSRF host
        with self.assertRaises(ValueError):
            validate_mcp_server_input(
                name="ssrf",
                transport="sse",
                url="http://169.254.169.254/latest/meta-data/",
            )

        # Disallowed URL scheme
        with self.assertRaises(ValueError):
            validate_mcp_server_input(
                name="file-url",
                transport="streamable_http",
                url="file:///etc/passwd",
            )

    def test_streamable_http_mcp_client_initialize_list_and_call_tool(self) -> None:
        seen_methods: list[str] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            method = body["method"]
            seen_methods.append(method)
            if method == "initialize":
                return httpx.Response(
                    200,
                    headers={"Mcp-Session-Id": "sess-n8n-1"},
                    json={"jsonrpc": "2.0", "id": body["id"], "result": {"protocolVersion": "2024-11-05"}},
                )
            if method == "tools/list":
                self.assertEqual(request.headers.get("Mcp-Session-Id"), "sess-n8n-1")
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": body["id"],
                        "result": {
                            "tools": [
                                {
                                    "name": "create_calendar_event",
                                    "description": "Create a Google Calendar reminder",
                                    "inputSchema": {"type": "object", "properties": {"title": {"type": "string"}}},
                                }
                            ]
                        },
                    },
                )
            if method == "tools/call":
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": body["id"],
                        "result": {
                            "isError": False,
                            "content": [{"type": "text", "text": "Event created for 9:00 AM"}],
                        },
                    },
                )
            return httpx.Response(404)

        transport = httpx.MockTransport(_handler)

        async def _run():
            with tempfile.TemporaryDirectory() as tmp:
                with MCPConfigStore(Path(tmp) / ".mcp.sqlite3") as store:
                    srv = store.create_server(
                        name="n8n",
                        transport="streamable_http",
                        url="http://127.0.0.1:5678/mcp/test",
                        headers={"Authorization": "Bearer tok"},
                    )
                    reg = ServerRegistry.from_servers([srv.to_runtime_server()])

                orig_init = _StreamableHTTPClientSession.__aenter__

                async def _mock_aenter(self_sess):
                    self_sess._client = httpx.AsyncClient(transport=transport)
                    return self_sess

                with patch.object(_StreamableHTTPClientSession, "__aenter__", _mock_aenter):
                    async with MCPClient(reg) as client:
                        tools = await client.list_tools("n8n")
                        self.assertEqual([t.name for t in tools], ["create_calendar_event"])
                        res = await client.call_tool(
                            "n8n", "create_calendar_event", {"title": "Standup"}
                        )
                        self.assertEqual(res["content_items"][0]["text"], "Event created for 9:00 AM")
                _ = orig_init

        asyncio.run(_run())
        self.assertEqual(seen_methods, ["initialize", "tools/list", "tools/call"])


class TestMCPRoutesAndHotReloadPart2(unittest.TestCase):
    def test_mcp_routes_crud_auth_test_discovery_and_reload(self) -> None:
        from types import SimpleNamespace
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from mcp.types import Tool
        from open_assistant.mcp_routes import init_mcp_routes

        class _DummyCtx:
            def __init__(self) -> None:
                self.system_config = SimpleNamespace(api_key="mcp_secret_key")
                self.reload_calls = 0

            async def refresh_mcp_servers(self):
                self.reload_calls += 1
                return {"reloaded": True, "enabled_servers": 1, "active_tools": 1}

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / ".mcp_servers.sqlite3"
            ctx = _DummyCtx()
            app = FastAPI()
            app.include_router(
                init_mcp_routes(
                    ctx,
                    store_factory=lambda: MCPConfigStore(db_path),
                    legacy_json_path=None,
                )
            )
            client = TestClient(app)
            headers = {"Authorization": "Bearer mcp_secret_key"}

            # 1. Unauthenticated request blocked with 401
            self.assertEqual(client.get("/api/mcp/servers").status_code, 401)

            # 2. List empty initially
            r_list = client.get("/api/mcp/servers", headers=headers)
            self.assertEqual(r_list.status_code, 200)
            self.assertEqual(r_list.json()["servers"], [])
            self.assertIn("runtimes", r_list.json())

            # 3. Create n8n Streamable HTTP MCP server
            r_create = client.post(
                "/api/mcp/servers",
                headers=headers,
                json={
                    "name": "n8n Calendar",
                    "transport": "streamable_http",
                    "url": "http://127.0.0.1:5678/mcp/gcal",
                    "headers": {"Authorization": "Bearer n8n_tok_999"},
                    "allowed_tools": ["create_event"],
                },
            )
            self.assertEqual(r_create.status_code, 200)
            srv_id = r_create.json()["server"]["server_id"]
            self.assertEqual(r_create.json()["server"]["masked_headers"], {"Authorization": "***"})
            self.assertEqual(ctx.reload_calls, 1)

            # 4. Security: invalid stdio command returns 422
            r_bad = client.post(
                "/api/mcp/servers",
                headers=headers,
                json={"name": "evil", "transport": "stdio", "command": "rm", "args": ["-rf", "/"]},
            )
            self.assertEqual(r_bad.status_code, 422)

            # 5. Live tool discovery via /test endpoint
            fake_tools = [
                Tool(name="create_event", description="Create calendar event", inputSchema={"type": "object"}),
                Tool(name="delete_event", description="Delete calendar event", inputSchema={"type": "object"}),
            ]
            with patch.object(MCPClient, "list_tools", return_value=fake_tools):
                r_test = client.post(f"/api/mcp/servers/{srv_id}/test", headers=headers)
            self.assertEqual(r_test.status_code, 200)
            td = r_test.json()
            self.assertTrue(td["ok"])
            self.assertEqual(td["tool_count"], 2)
            allowed_map = {t["name"]: t["allowed"] for t in td["tools"]}
            self.assertEqual(allowed_map, {"create_event": True, "delete_event": False})

            # 6. Patch allowed_tools & toggle enabled -> triggers live hot-reload
            r_patch = client.patch(
                f"/api/mcp/servers/{srv_id}",
                headers=headers,
                json={"enabled": False, "allowed_tools": ["create_event", "list_events"]},
            )
            self.assertEqual(r_patch.status_code, 200)
            self.assertFalse(r_patch.json()["server"]["enabled"])
            self.assertEqual(ctx.reload_calls, 2)

            # 7. Delete server
            r_del = client.delete(f"/api/mcp/servers/{srv_id}", headers=headers)
            self.assertEqual(r_del.status_code, 200)
            self.assertTrue(r_del.json()["deleted"])
            self.assertEqual(ctx.reload_calls, 3)


class TestProactiveSpeakWebhookPart3(unittest.TestCase):
    def test_proactive_speak_auth_validation_offline_queue_and_live_delivery(self) -> None:
        from types import SimpleNamespace
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from open_assistant.routes import init_client_ws_route

        ctx = SimpleNamespace(
            system_config=SimpleNamespace(api_key="proactive_test_key"),
            character_config=SimpleNamespace(character_name="Hana", avatar=""),
        )
        app = FastAPI()
        app.include_router(init_client_ws_route(ctx))
        client = TestClient(app)
        headers = {"Authorization": "Bearer proactive_test_key"}

        # 1. Unauthenticated blocked with 401
        self.assertEqual(
            client.post("/api/proactive/speak", json={"message": "hi"}).status_code,
            401,
        )

        # 2. Invalid mode / empty message rejected with 422
        self.assertEqual(
            client.post("/api/proactive/speak", headers=headers, json={"message": ""}).status_code,
            422,
        )
        self.assertEqual(
            client.post(
                "/api/proactive/speak",
                headers=headers,
                json={"message": "Standup", "mode": "shell"},
            ).status_code,
            422,
        )

        # 3. Valid request when no client connected -> queued in offline reminder queue
        r_q = client.post(
            "/api/proactive/speak",
            headers=headers,
            json={
                "message": "Standup meeting in 10 minutes",
                "source": "google_calendar",
                "mode": "in_character",
            },
        )
        self.assertEqual(r_q.status_code, 200)
        body = r_q.json()
        self.assertTrue(body["ok"])
        self.assertTrue(body["queued"])
        self.assertFalse(body["delivered"])
        self.assertEqual(body["pending_count"], 1)

        # 4. Pending endpoint lists queued reminder
        r_pend = client.get("/api/proactive/pending", headers=headers)
        self.assertEqual(r_pend.status_code, 200)
        self.assertEqual(r_pend.json()["count"], 1)
        self.assertEqual(
            r_pend.json()["pending"][0]["message"], "Standup meeting in 10 minutes"
        )

    def test_n8n_docker_profile_and_guide_present(self) -> None:
        compose = Path("docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("docker.n8n.io/n8nio/n8n:latest", compose)
        self.assertIn("n8n_data:/home/node/.n8n", compose)
        guide = Path("docs/n8n_google_calendar.md").read_text(encoding="utf-8")
        self.assertIn("/api/proactive/speak", guide)

    def test_part4_frontend_mcp_settings_ui_bundled_and_in_sync(self) -> None:
        b1 = Path("frontend/assets/main-llmprovider-stage4.2.js").read_text(encoding="utf-8")
        b2 = Path("frontend/assets/main-llmprovider-stage4.js").read_text(encoding="utf-8")
        self.assertEqual(b1, b2)
        for token in (
            "function MCPIntegrations()",
            "MCP & Integrations",
            "/api/mcp/servers",
            "/api/mcp/reload",
            "/api/proactive/speak",
            "Test Voice Reminder",
            "n8n MCP (HTTP)",
            "Google Calendar (npx)",
        ):
            self.assertIn(token, b1)
        idx = b1.find("function MCPIntegrations()")
        end = b1.find("function SettingUI(", idx)
        self.assertNotIn("getApiKey()", b1[idx:end])

    def test_clock_and_tool_rules_lists_active_external_tools(self) -> None:
        from open_assistant.agent.agents.basic_memory_agent import BasicMemoryAgent

        tools = [
            {"type": "function", "function": {"name": "artifact_create_file"}},
            {"type": "function", "function": {"name": "Create_an_event_in_Google_Calendar"}},
        ]
        note = BasicMemoryAgent._build_clock_and_tool_rules(tools)
        self.assertIn("Create_an_event_in_Google_Calendar", note)
        self.assertNotIn("Active external/MCP tools: artifact_create_file", note)
        self.assertIn("You MUST call the appropriate external/MCP tool directly", note)

    def test_service_context_load_cache_preserves_mcp_tools(self) -> None:
        import asyncio
        from types import SimpleNamespace
        from open_assistant.service_context import ServiceContext

        ctx = ServiceContext()
        sentinel_tm = object()
        sentinel_client = object()
        dummy_char = SimpleNamespace(
            agent_config=SimpleNamespace(
                agent_settings=SimpleNamespace(
                    basic_memory_agent=SimpleNamespace(
                        use_mcpp=False,
                        mcp_enabled_servers=[],
                        mcp_allowed_tools=[],
                    )
                )
            )
        )
        asyncio.run(
            ctx.load_cache(
                config=SimpleNamespace(),
                system_config=SimpleNamespace(),
                character_config=dummy_char,
                live2d_model=None,
                asr_engine=None,
                tts_engine=None,
                vad_engine=None,
                agent_engine=None,
                translate_engine=None,
                tool_manager=sentinel_tm,
                mcp_client=sentinel_client,
                mcp_prompt="calendar prompt",
            )
        )
        self.assertIs(ctx.tool_manager, sentinel_tm)
        self.assertIs(ctx.mcp_client, sentinel_client)
        self.assertEqual(ctx.mcp_prompt, "calendar prompt")

    def test_turn_tool_directive_triggers_on_calendar_keywords(self) -> None:
        from open_assistant.agent.agents.basic_memory_agent import BasicMemoryAgent

        tools = [
            {"type": "function", "function": {"name": "Get_many_events_in_Google_Calendar"}},
            {"type": "function", "function": {"name": "Delete_an_event_in_Google_Calendar"}},
            {"type": "function", "function": {"name": "Create_an_event_in_Google_Calendar"}},
        ]
        d_del = BasicMemoryAgent._build_turn_tool_directive(
            [{"role": "user", "content": "can you delete the test event at 20:00?"}],
            tools,
        )
        self.assertIn("MANDATORY ACTION", d_del)
        self.assertIn("Get_many_events_in_Google_Calendar", d_del)

        d_add = BasicMemoryAgent._build_turn_tool_directive(
            [{"role": "user", "content": "add reminder to my calendar for 18:00"}],
            tools,
        )
        self.assertIn("Create_an_event_in_Google_Calendar", d_add)

        d_chat = BasicMemoryAgent._build_turn_tool_directive(
            [{"role": "user", "content": "how is the weather today?"}],
            tools,
        )
        self.assertEqual(d_chat, "")

        _, forced_add, narrowed_add = BasicMemoryAgent._detect_forced_calendar_tool(
            [{"role": "user", "content": "create reminder, i have meeting tomorrow at 10:00 am"}],
            tools,
        )
        self.assertEqual(forced_add, "Create_an_event_in_Google_Calendar")
        self.assertEqual(narrowed_add, {"Create_an_event_in_Google_Calendar"})


if __name__ == "__main__":
    unittest.main()

