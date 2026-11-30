"""MCP Client for Open-LLM-Vtuber."""

from contextlib import AsyncExitStack
from typing import Dict, Any, List, Callable, Optional
from types import SimpleNamespace
from loguru import logger
from datetime import timedelta
import json

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.types import Tool
from mcp.client.stdio import stdio_client
from mcp.client.sse import sse_client

from .server_registry import ServerRegistry

DEFAULT_TIMEOUT = timedelta(seconds=30)


class _StreamableHTTPClientSession:
    """Lightweight JSON-RPC 2.0 Streamable HTTP MCP session over httpx.

    Supports n8n's Streamable HTTP MCP Server Trigger and standard HTTP MCP
    endpoints even when ``mcp.client.streamable_http`` is not bundled.
    """

    def __init__(
        self,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._url = url
        self._headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            **(headers or {}),
        }
        self._timeout = timeout_seconds
        self._session_id: Optional[str] = None
        self._req_id = 0
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "_StreamableHTTPClientSession":
        self._client = httpx.AsyncClient(timeout=self._timeout, follow_redirects=False)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if self._client is None:
            raise RuntimeError("Streamable HTTP MCP client is not open.")
        self._req_id += 1
        req_headers = dict(self._headers)
        if self._session_id:
            req_headers["Mcp-Session-Id"] = self._session_id
        payload: Dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self._req_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params
        resp = await self._client.post(self._url, json=payload, headers=req_headers)
        resp.raise_for_status()
        sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
        if sid:
            self._session_id = sid

        ctype = (resp.headers.get("content-type") or "").lower()
        data: Dict[str, Any] = {}
        if "text/event-stream" in ctype:
            for line in resp.text.splitlines():
                if line.startswith("data:"):
                    chunk = line[5:].strip()
                    if not chunk:
                        continue
                    try:
                        parsed = json.loads(chunk)
                        if isinstance(parsed, dict) and ("result" in parsed or "error" in parsed):
                            data = parsed
                    except json.JSONDecodeError:
                        continue
        else:
            data = resp.json()

        if "error" in data and data["error"]:
            err = data["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise RuntimeError(f"MCP HTTP error ({method}): {msg}")
        return data.get("result") or {}

    async def initialize(self) -> None:
        await self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "open-anime-assistant", "version": "1.0.0"},
            },
        )

    async def list_tools(self) -> Any:
        result = await self._rpc("tools/list", {})
        raw_tools = result.get("tools") or []
        tools: List[Tool] = []
        for item in raw_tools:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            tools.append(
                Tool(
                    name=str(item["name"]),
                    description=str(item.get("description") or ""),
                    inputSchema=item.get("inputSchema")
                    if isinstance(item.get("inputSchema"), dict)
                    else {"type": "object", "properties": {}},
                )
            )
        return SimpleNamespace(tools=tools)

    async def call_tool(self, tool_name: str, tool_args: Dict[str, Any]) -> Any:
        result = await self._rpc(
            "tools/call",
            {"name": tool_name, "arguments": tool_args or {}},
        )
        raw_content = result.get("content") or []
        content_objs = [
            SimpleNamespace(**c) if isinstance(c, dict) else SimpleNamespace(type="text", text=str(c))
            for c in raw_content
        ]
        return SimpleNamespace(
            isError=bool(result.get("isError", False)),
            content=content_objs,
            metadata=result.get("metadata") or {},
        )


class MCPClient:
    """MCP Client for Open-LLM-Vtuber.
    Manages persistent connections to multiple MCP servers.
    """

    def __init__(
        self,
        server_registery: ServerRegistry,
        send_text: Callable = None,
        client_uid: str = None,
    ) -> None:
        """Initialize the MCP Client."""
        self.exit_stack: AsyncExitStack = AsyncExitStack()
        self.active_sessions: Dict[str, ClientSession] = {}
        self._list_tools_cache: Dict[str, List[Tool]] = {}  # Cache for list_tools
        self._send_text: Callable = send_text
        self._client_uid: str = client_uid

        if isinstance(server_registery, ServerRegistry):
            self.server_registery = server_registery
        else:
            raise TypeError(
                "MCPC: Invalid server manager. Must be an instance of ServerRegistry."
            )
        logger.info("MCPC: Initialized MCPClient instance.")

    async def _ensure_server_running_and_get_session(
        self, server_name: str
    ) -> ClientSession:
        """Gets the existing session or creates a new one."""
        if server_name in self.active_sessions:
            return self.active_sessions[server_name]

        logger.info(f"MCPC: Starting and connecting to server '{server_name}'...")
        server = self.server_registery.get_server(server_name)
        if not server:
            raise ValueError(
                f"MCPC: Server '{server_name}' not found in available servers."
            )

        timeout = server.timeout if isinstance(server.timeout, timedelta) else (
            timedelta(seconds=float(server.timeout)) if server.timeout else DEFAULT_TIMEOUT
        )
        transport = str(getattr(server, "transport", "stdio") or "stdio").lower()

        try:
            if transport == "sse":
                if not server.url:
                    raise ValueError(f"MCPC: SSE server '{server_name}' is missing a URL.")
                sse_transport = await self.exit_stack.enter_async_context(
                    sse_client(
                        url=server.url,
                        headers=server.headers or {},
                        timeout=timeout.total_seconds(),
                    )
                )
                read, write = sse_transport
                session = await self.exit_stack.enter_async_context(
                    ClientSession(read, write, read_timeout_seconds=timeout)
                )
                await session.initialize()
            elif transport == "streamable_http":
                if not server.url:
                    raise ValueError(
                        f"MCPC: Streamable HTTP server '{server_name}' is missing a URL."
                    )
                session = await self.exit_stack.enter_async_context(
                    _StreamableHTTPClientSession(
                        url=server.url,
                        headers=server.headers or {},
                        timeout_seconds=timeout.total_seconds(),
                    )
                )
                await session.initialize()
            else:
                server_params = StdioServerParameters(
                    command=server.command, args=server.args, env=server.env, cwd=server.cwd
                )
                stdio_transport = await self.exit_stack.enter_async_context(
                    stdio_client(server_params)
                )
                read, write = stdio_transport
                session = await self.exit_stack.enter_async_context(
                    ClientSession(read, write, read_timeout_seconds=timeout)
                )
                await session.initialize()

            self.active_sessions[server_name] = session
            logger.info(
                f"MCPC: Successfully connected to {transport} server '{server_name}'."
            )
            return session
        except Exception as e:
            logger.exception(f"MCPC: Failed to connect to server '{server_name}': {e}")
            raise RuntimeError(
                f"MCPC: Failed to connect to server '{server_name}'."
            ) from e

    async def list_tools(self, server_name: str) -> List[Tool]:
        """List all available tools on the specified server."""
        # Check cache first
        if server_name in self._list_tools_cache:
            logger.debug(f"MCPC: Cache hit for list_tools on server '{server_name}'.")
            return self._list_tools_cache[server_name]

        logger.debug(
            f"MCPC: Cache miss for list_tools on server '{server_name}'. Fetching..."
        )
        session = await self._ensure_server_running_and_get_session(server_name)
        response = await session.list_tools()

        # Store in cache before returning
        self._list_tools_cache[server_name] = response.tools
        logger.debug(f"MCPC: Cached list_tools result for server '{server_name}'.")
        return response.tools

    async def call_tool(
        self, server_name: str, tool_name: str, tool_args: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Call a tool on the specified server.

        Returns:
            Dict containing the metadata and content_items from the tool response.
        """
        session = await self._ensure_server_running_and_get_session(server_name)
        logger.info(f"MCPC: Calling tool '{tool_name}' on server '{server_name}'...")
        response = await session.call_tool(tool_name, tool_args)

        if response.isError:
            error_text = (
                response.content[0].text
                if response.content and hasattr(response.content[0], "text")
                else "Unknown server error"
            )
            logger.error(f"MCPC: Error calling tool '{tool_name}': {error_text}")
            # Return error information within the standard structure
            return {
                "metadata": getattr(response, "metadata", {}),
                "content_items": [{"type": "error", "text": error_text}],
            }

        content_items = []
        if response.content:
            for item in response.content:
                item_dict = {"type": getattr(item, "type", "text")}
                # Extract available attributes from content item
                for attr in [
                    "text",
                    "data",
                    "mimeType",
                    "url",
                    "altText",
                ]:  # Added url and altText
                    if (
                        hasattr(item, attr) and getattr(item, attr) is not None
                    ):  # Check for None
                        item_dict[attr] = getattr(item, attr)
                content_items.append(item_dict)
        else:
            logger.warning(
                f"MCPC: Tool '{tool_name}' returned no content. Returning empty content_items."
            )
            content_items.append(
                {"type": "text", "text": ""}
            )  # Ensure content_items is not empty

        result = {
            "metadata": getattr(response, "metadata", {}),
            "content_items": content_items,
        }
        return result

    async def aclose(self) -> None:
        """Closes all active server connections."""
        logger.info(
            f"MCPC: Closing client instance and {len(self.active_sessions)} active connections..."
        )
        await self.exit_stack.aclose()
        self.active_sessions.clear()
        self._list_tools_cache.clear()  # Clear cache on close
        self.exit_stack = AsyncExitStack()
        logger.info("MCPC: Client instance closed.")

    async def __aenter__(self) -> "MCPClient":
        """Enter the async context manager."""
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        """Exit the async context manager."""
        await self.aclose()
        if exc_type:
            logger.error(f"MCPC: Exception in async context: {exc_value}")


# if __name__ == "__main__":
#     # Test the MCPClient.
#     async def main():
#         server_registery = ServerRegistry()
#         async with MCPClient(server_registery) as client:
#             # Assuming 'example' server and 'example_tool' exist
#             # The old call used: await client.call_tool("example_tool", {"arg1": "value1"})
#             # The new call needs server name:
#             try:
#                 result = await client.call_tool("example", "example_tool", {"arg1": "value1"})
#                 print(f"Tool result: {result}")
#                 # Test error handling by calling a non-existent tool
#                 await client.call_tool("example", "non_existent_tool", {})
#             except ValueError as e:
#                 print(f"Caught expected error: {e}")
#             except Exception as e:
#                 print(f"Caught unexpected error: {e}")

#     asyncio.run(main())
