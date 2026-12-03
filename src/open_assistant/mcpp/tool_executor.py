import json
import datetime
import csv
from io import StringIO
from pathlib import Path
from loguru import logger
from typing import (
    Dict,
    Any,
    List,
    Literal,
    Union,
    AsyncIterator,
)

from .types import ToolCallObject
from .mcp_client import MCPClient
from .tool_manager import ToolManager
from ..artifacts.tools import ARTIFACT_TOOL_NAMES, ArtifactToolService
from ..artifacts.lookup_tools import (
    WORKSPACE_LOOKUP_TOOL_NAMES,
    WorkspaceLookupService,
)
from ..artifacts.generation import ArtifactGenerationManager, GenerationLimits
from ..artifacts.generators import generate_docx, generate_xlsx, generate_pdf, generate_pptx, extension_for
from ..agent.role_router import ROLE_ROUTER_TOOL_NAMES, RoleRouterService


class ToolExecutor:
    def __init__(
        self,
        mcp_client: MCPClient,
        tool_manager: ToolManager,
        allowed_tools: list[str] | None = None,
        artifact_service: ArtifactToolService | None = None,
        artifact_allowed_tools: list[str] | None = None,
        artifact_generation_max_concurrent_jobs: int = 2,
        artifact_generation_max_job_seconds: float = 60.0,
    ):
        self._mcp_client = mcp_client
        self._tool_manager = tool_manager
        # Security boundary: only explicitly allowlisted tools may execute.
        self._allowed_tools = set(allowed_tools or [])
        self._artifact_service = artifact_service
        self._artifact_allowed_tools = set(artifact_allowed_tools or [])
        self._role_router_service: RoleRouterService | None = None
        self._workspace_lookup_service: WorkspaceLookupService | None = None
        self._artifact_generation = ArtifactGenerationManager(
            GenerationLimits(
                max_concurrent_jobs=artifact_generation_max_concurrent_jobs,
                max_job_seconds=artifact_generation_max_job_seconds,
            )
        )
        logger.info(
            f"ToolExecutor allowlist contains {len(self._allowed_tools)} tool(s)."
        )

    def set_role_router_service(self, service: RoleRouterService | None) -> None:
        """Attach or update the specialist role router service (coding / automation)."""
        self._role_router_service = service

    def set_workspace_lookup_service(
        self, service: WorkspaceLookupService | None
    ) -> None:
        """Attach or update the read-only Workspace document lookup service."""
        self._workspace_lookup_service = service

    def configure_artifact_generation(self, *, max_concurrent_jobs: int, max_job_seconds: float) -> None:
        """Replace artifact generation limits for an already-created executor."""
        self._artifact_generation = ArtifactGenerationManager(
            GenerationLimits(
                max_concurrent_jobs=max_concurrent_jobs,
                max_job_seconds=max_job_seconds,
            )
        )

    def parse_tool_call(self, call: Union[Dict[str, Any], ToolCallObject]) -> tuple:
        """Parse tool call from different formats.

        Returns:
            tuple: (tool_name, tool_id, tool_input, is_error, result_content, parse_error)
        """
        tool_name: str = ""
        tool_id: str = ""
        tool_input: Any = None
        is_error: bool = False
        result_content: str | dict = ""
        parse_error: bool = False

        if isinstance(call, ToolCallObject):
            tool_name = call.function.name
            tool_id = call.id
            try:
                tool_input = json.loads(call.function.arguments)
            except json.JSONDecodeError:
                logger.error(
                    f"Failed to decode OpenAI tool arguments for '{tool_name}'"
                )
                result_content = (
                    f"Error: Invalid arguments format for tool '{tool_name}'."
                )
                is_error = True
                parse_error = True
        elif isinstance(call, dict):
            tool_id = call.get("id")
            tool_name = call.get("name")
            tool_input = call.get("input", call.get("args"))

            if tool_input is None:
                logger.warning(
                    f"Empty input for tool '{tool_name}' (ID: {tool_id}). Using empty object."
                )
                tool_input = {}

            if not tool_id or not tool_name:
                logger.error(f"Invalid Dict tool call structure: {call}")
                result_content = "Error: Invalid tool call structure from LLM."
                is_error = True
                parse_error = True
        else:
            logger.error(f"Unsupported tool call type: {type(call)}")
            result_content = "Error: Unsupported tool call type."
            is_error = True
            parse_error = True

        return tool_name, tool_id, tool_input, is_error, result_content, parse_error

    def format_tool_result(
        self,
        caller_mode: Literal["Claude", "OpenAI", "Prompt"],
        tool_id: str,
        result_content: str,
        is_error: bool,
    ) -> Dict[str, Any] | None:
        """Format tool result for LLM API."""
        if caller_mode == "Claude":
            # Claude expects content as a list of blocks or a simple string
            # We will return a list if there are multiple items or non-text items
            if isinstance(result_content, list):
                # Already formatted as list of blocks
                content_to_send = result_content
            elif isinstance(result_content, str) and result_content:
                # Simple text result
                content_to_send = result_content
            elif not result_content and is_error:
                # Error case, send error message as string
                content_to_send = "Error occurred during tool execution."
            else:
                # Fallback for empty or unexpected content
                content_to_send = ""

            return {
                "type": "tool_result",
                "tool_use_id": tool_id,
                "content": content_to_send,
                "is_error": is_error,
            }
        elif caller_mode == "OpenAI":
            # OpenAI expects content as a string
            return {
                "role": "tool",
                "tool_call_id": tool_id,
                "content": str(result_content),
            }
        elif caller_mode == "Prompt":
            # Prompt mode also expects a string content for now
            return {
                "tool_id": tool_id,
                "content": str(result_content),
                "is_error": is_error,
            }
        return None

    def process_tool_from_prompt_json(
        self, data: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Process tool data from JSON in prompt mode."""
        parsed_tools = []
        for item in data:
            server = item.get("mcp_server")
            tool_name = item.get("tool")
            arguments_str = item.get("arguments")
            if all([server, tool_name, arguments_str]):
                try:
                    args_dict = json.loads(arguments_str)
                    parsed_tools.append(
                        {
                            "name": tool_name,
                            "server": server,
                            "args": args_dict,
                            "id": f"prompt_tool_{len(parsed_tools)}",
                        }
                    )
                    logger.info(f"Parsed tool call from prompt JSON: {tool_name}")
                except json.JSONDecodeError:
                    logger.error(
                        "Failed to decode arguments JSON in prompt mode tool call"
                    )
                except Exception as e:
                    logger.error(f"Error processing prompt mode tool dict: {e}")
            else:
                logger.warning("Skipping invalid tool structure in prompt mode JSON")
        return parsed_tools

    async def execute_tools(
        self,
        tool_calls: Union[List[Dict[str, Any]], List[ToolCallObject]],
        caller_mode: Literal["Claude", "OpenAI", "Prompt"],
    ) -> AsyncIterator[Dict[str, Any]]:
        """Execute tools and yield status updates."""
        tool_results_for_llm = []

        logger.info(f"Executing {len(tool_calls)} tool(s) for {caller_mode} caller.")
        for call in tool_calls:
            (
                tool_name,
                tool_id,
                tool_input,
                is_error,
                result_content,
                parse_error,
            ) = self.parse_tool_call(call)

            logger.info(f"Executing tool: {call}")

            if parse_error:
                logger.warning(
                    f"Skipping tool call due to parsing error: {result_content}"
                )
                status_update = {
                    "type": "tool_call_status",
                    "tool_id": tool_id
                    or f"parse_error_{datetime.datetime.now(datetime.timezone.utc).isoformat()}",
                    "tool_name": tool_name or "Unknown Tool",
                    "status": "error",
                    "content": result_content,
                    "timestamp": datetime.datetime.now(
                        datetime.timezone.utc
                    ).isoformat()
                    + "Z",
                }
                yield status_update
                # Even on parse error, we might need to format a result for the LLM
                # Use dummy values or the error message
                formatted_result = self.format_tool_result(
                    caller_mode,
                    tool_id
                    or f"parse_error_{datetime.datetime.now(datetime.timezone.utc).isoformat()}",
                    result_content,
                    True,  # is_error
                )
                if formatted_result:
                    tool_results_for_llm.append(formatted_result)
                continue  # Skip execution logic for this call

            # Yield 'running' status before execution
            yield {
                "type": "tool_call_status",
                "tool_id": tool_id,
                "tool_name": tool_name,
                "status": "running",
                "content": f"Input: {json.dumps(tool_input)}",
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()
                + "Z",
            }

            # Execute the tool only when explicitly allowlisted.
            (
                is_error,
                text_content,
                metadata,
                content_items,
            ) = await self.run_single_tool(tool_name, tool_id, tool_input)

            # Determine content for status update and LLM result format
            status_content = text_content  # Default to text content
            llm_formatted_content = text_content  # Default to text content for LLM

            if content_items:
                image_items = [
                    item for item in content_items if item.get("type") == "image"
                ]
                if image_items:
                    num_images = len(image_items)
                    status_content = (
                        f"{text_content}\n[Tool returned {num_images} image(s)]".strip()
                    )

                    if caller_mode == "Claude":
                        # Format for Claude: list of blocks
                        claude_blocks = []
                        if text_content:
                            claude_blocks.append({"type": "text", "text": text_content})
                        for item in content_items:
                            if (
                                item.get("type") == "image"
                                and "data" in item
                                and "mimeType" in item
                            ):
                                claude_blocks.append(
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": item["mimeType"],
                                            "data": item["data"],
                                        },
                                    }
                                )
                            # Add other non-text types here
                        llm_formatted_content = (
                            claude_blocks if claude_blocks else ""
                        )  # Use blocks or empty string
                    elif caller_mode in ["OpenAI", "Prompt"]:
                        llm_formatted_content = status_content

            # Prepare and yield tool call status update
            status_update = {
                "type": "tool_call_status",
                "tool_id": tool_id,
                "tool_name": tool_name,
                "status": "error" if is_error else "completed",
                "content": status_content
                if not is_error
                else f"Error: {text_content}",  # Use descriptive content or error message
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()
                + "Z",
            }
            if metadata.get("artifacts"):
                status_update["artifacts"] = metadata["artifacts"]

            # For stagehand_navigate tool, include browser view links if available
            if tool_name == "stagehand_navigate" and not is_error:
                live_view_data = metadata.get("liveViewData", {})
                if live_view_data:
                    logger.info(
                        f"Found live view data for stagehand_navigate: {live_view_data}"
                    )
                    status_update["browser_view"] = live_view_data

            yield status_update

            # Format result for LLM and add to list
            formatted_result = self.format_tool_result(
                caller_mode, tool_id, llm_formatted_content, is_error
            )
            if formatted_result:
                tool_results_for_llm.append(formatted_result)

        logger.info(
            f"Finished executing tools with {len(tool_results_for_llm)} results."
        )
        yield {"type": "final_tool_results", "results": tool_results_for_llm}

    async def run_single_tool(
        self, tool_name: str, tool_id: str, tool_input: Any
    ) -> tuple[bool, str, Dict[str, Any], List[Dict[str, Any]]]:
        """Run a single tool using MCPClient.

        Returns:
            tuple: (is_error, text_content, metadata, content_items)
        """
        if tool_name in WORKSPACE_LOOKUP_TOOL_NAMES:
            metadata: Dict[str, Any] = {}
            args = tool_input if isinstance(tool_input, dict) else {}
            if self._workspace_lookup_service is None:
                msg = f"Workspace lookup tool '{tool_name}' is not configured."
                return True, msg, metadata, [{"type": "error", "text": msg}]
            if tool_name == "workspace_search_docs":
                is_err, text_content = self._workspace_lookup_service.search_docs(
                    query=str(args.get("query") or ""),
                    limit=args.get("limit", 8),
                )
            else:
                is_err, text_content = self._workspace_lookup_service.read_doc(
                    filename_or_id=str(args.get("filename_or_id") or ""),
                )
            item_type = "error" if is_err else "text"
            return is_err, text_content, metadata, [{"type": item_type, "text": text_content}]
        if tool_name in ROLE_ROUTER_TOOL_NAMES:
            metadata: Dict[str, Any] = {}
            args = tool_input if isinstance(tool_input, dict) else {}
            if self._role_router_service is None:
                msg = f"Specialist role tool '{tool_name}' is not configured."
                return True, msg, metadata, [{"type": "error", "text": msg}]
            if tool_name == "delegate_coding_task":
                is_err, text_content = await self._role_router_service.run_coding_task(
                    task=str(args.get("task") or ""),
                    context=str(args.get("context") or ""),
                )
            else:
                is_err, text_content = await self._role_router_service.run_automation_task(
                    instruction=str(args.get("instruction") or ""),
                    context=str(args.get("context") or ""),
                )
            item_type = "error" if is_err else "text"
            return is_err, text_content, metadata, [{"type": item_type, "text": text_content}]
        logger.info(f"Executing tool: {tool_name} (ID: {tool_id})")
        metadata: Dict[str, Any] = {}
        content_items: List[Dict[str, Any]] = []
        # Internal artifact tools are intentionally handled outside MCP but remain
        # behind their own explicit allowlist.
        if tool_name in ARTIFACT_TOOL_NAMES:
            if tool_name not in self._artifact_allowed_tools:
                text_content = (
                    f"Artifact tool '{tool_name}' is not permitted to execute. "
                    "Add it to artifact_allowed_tools if this tool is trusted."
                )
                return True, text_content, metadata, [{"type": "error", "text": text_content}]
            try:
                if self._artifact_service is None:
                    raise RuntimeError("Artifact generation is not configured")
                if not isinstance(tool_input, dict):
                    raise ValueError("Artifact tool input must be an object")
                if tool_name == "artifact_create_file":
                    filename = tool_input.get("filename", "")
                    content = tool_input.get("content", "")
                    ext = Path(filename).suffix.lower() if isinstance(filename, str) else ""

                    # Safety/compatibility net: local models sometimes call the generic
                    # text-file tool with a binary document extension even when the
                    # dedicated generator is available. Route it through the proper
                    # generator instead of creating a fake .docx/.xlsx/.pdf/.pptx.
                    legacy_routes = {
                        ".docx": "artifact_create_document",
                        ".pdf": "artifact_create_pdf",
                        ".pptx": "artifact_create_presentation",
                        ".xlsx": "artifact_create_spreadsheet",
                    }
                    routed_tool = legacy_routes.get(ext)
                    if routed_tool:
                        if routed_tool not in self._artifact_allowed_tools:
                            raise PermissionError(
                                f"Dedicated generator '{routed_tool}' is not permitted"
                            )
                        title = Path(filename).stem or "Document"
                        if not isinstance(content, str):
                            raise ValueError("content must be a string")
                        if routed_tool in {"artifact_create_document", "artifact_create_pdf"}:
                            paragraphs = content.splitlines() or [content]
                            if routed_tool == "artifact_create_document":
                                data = await self._artifact_generation.run(
                                    generate_docx, title=title, paragraphs=paragraphs
                                )
                                _, mime = extension_for("docx")
                                artifact = self._artifact_service.create_generated_file(
                                    filename, data, "document", mime
                                )
                            else:
                                data = await self._artifact_generation.run(
                                    generate_pdf, title=title, paragraphs=paragraphs
                                )
                                _, mime = extension_for("pdf")
                                artifact = self._artifact_service.create_generated_file(
                                    filename, data, "document", mime
                                )
                        elif routed_tool == "artifact_create_presentation":
                            bullets = [line.strip() for line in content.splitlines() if line.strip()]
                            slides = [{"title": title, "bullets": bullets[:50] or [content[:1000]]}]
                            data = await self._artifact_generation.run(
                                generate_pptx, title=title, slides=slides
                            )
                            _, mime = extension_for("pptx")
                            artifact = self._artifact_service.create_generated_file(
                                filename, data, "presentation", mime
                            )
                        else:
                            # Treat plain/CSV-like content as one worksheet. This produces
                            # a valid workbook even when the model used the generic tool.
                            rows = []
                            for row in csv.reader(StringIO(content)):
                                rows.append(row)
                            if not rows:
                                rows = [[content]]
                            data = await self._artifact_generation.run(
                                generate_xlsx, sheets=[{"name": "Sheet1", "rows": rows}]
                            )
                            _, mime = extension_for("xlsx")
                            artifact = self._artifact_service.create_generated_file(
                                filename, data, "spreadsheet", mime
                            )
                        metadata["artifacts"] = [artifact]
                        metadata["artifact_operation"] = "created_generated"
                        text_content = json.dumps({
                            "artifact": artifact,
                            "operation": "created_generated",
                            "generator": routed_tool,
                        }, ensure_ascii=False)
                    else:
                        artifact = self._artifact_service.create_file(
                            filename, content, tool_input.get("artifact_type")
                        )
                        metadata["artifacts"] = [artifact]
                        text_content = json.dumps({"artifact": artifact}, ensure_ascii=False)
                elif tool_name == "artifact_create_project":
                    artifacts = self._artifact_service.create_project(
                        tool_input.get("project_name", ""),
                        tool_input.get("files", []),
                    )
                    metadata["artifacts"] = artifacts
                    text_content = json.dumps({"artifacts": artifacts}, ensure_ascii=False)
                elif tool_name == "artifact_edit_file":
                    artifact = self._artifact_service.edit_file(
                        tool_input.get("artifact_id", ""),
                        tool_input.get("content", ""),
                    )
                    metadata["artifacts"] = [artifact]
                    metadata["artifact_operation"] = "updated"
                    text_content = json.dumps({"artifact": artifact, "operation": "updated"}, ensure_ascii=False)
                elif tool_name == "artifact_list":
                    artifacts = self._artifact_service.list_artifacts()
                    metadata["artifacts"] = artifacts
                    metadata["artifact_operation"] = "listed"
                    text_content = json.dumps({"artifacts": artifacts}, ensure_ascii=False)
                elif tool_name == "artifact_create_document":
                    filename = tool_input.get("filename", "")
                    expected, mime = extension_for("docx")
                    if not str(filename).lower().endswith(expected):
                        filename = f"{filename}{expected}"
                    data = await self._artifact_generation.run(
                        generate_docx,
                        title=tool_input.get("title", ""),
                        paragraphs=tool_input.get("paragraphs", []),
                    )
                    artifact = self._artifact_service.create_generated_file(
                        filename, data, "document", mime
                    )
                    metadata["artifacts"] = [artifact]
                    text_content = json.dumps({"artifact": artifact}, ensure_ascii=False)
                elif tool_name == "artifact_create_spreadsheet":
                    filename = tool_input.get("filename", "")
                    expected, mime = extension_for("xlsx")
                    if not str(filename).lower().endswith(expected):
                        filename = f"{filename}{expected}"
                    data = await self._artifact_generation.run(
                        generate_xlsx,
                        sheets=tool_input.get("sheets", []),
                    )
                    artifact = self._artifact_service.create_generated_file(
                        filename, data, "spreadsheet", mime
                    )
                    metadata["artifacts"] = [artifact]
                    text_content = json.dumps({"artifact": artifact}, ensure_ascii=False)
                elif tool_name == "artifact_create_pdf":
                    filename = tool_input.get("filename", "")
                    expected, mime = extension_for("pdf")
                    if not str(filename).lower().endswith(expected):
                        filename = f"{filename}{expected}"
                    data = await self._artifact_generation.run(
                        generate_pdf,
                        title=tool_input.get("title", ""),
                        paragraphs=tool_input.get("paragraphs", []),
                    )
                    artifact = self._artifact_service.create_generated_file(
                        filename, data, "document", mime
                    )
                    metadata["artifacts"] = [artifact]
                    text_content = json.dumps({"artifact": artifact}, ensure_ascii=False)
                elif tool_name == "artifact_create_presentation":
                    filename = tool_input.get("filename", "")
                    expected, mime = extension_for("pptx")
                    if not str(filename).lower().endswith(expected):
                        filename = f"{filename}{expected}"
                    data = await self._artifact_generation.run(
                        generate_pptx,
                        title=tool_input.get("title", ""),
                        slides=tool_input.get("slides", []),
                    )
                    artifact = self._artifact_service.create_generated_file(
                        filename, data, "presentation", mime
                    )
                    metadata["artifacts"] = [artifact]
                    text_content = json.dumps({"artifact": artifact}, ensure_ascii=False)
                else:
                    raise ValueError(f"Unsupported artifact tool: {tool_name}")
                content_items = [{"type": "text", "text": text_content}]
                return False, text_content, metadata, content_items
            except FileExistsError as e:
                logger.error(f"Artifact tool '{tool_name}' failed: {e}")
                payload = {"success": False, "error_code": "ARTIFACT_EXISTS", "message": str(e)}
                text_content = json.dumps(payload, ensure_ascii=False)
                return True, text_content, metadata, [{"type": "error", "text": text_content}]
            except PermissionError as e:
                logger.error(f"Artifact tool '{tool_name}' denied: {e}")
                payload = {"success": False, "error_code": "ARTIFACT_PERMISSION_DENIED", "message": str(e)}
                text_content = json.dumps(payload, ensure_ascii=False)
                return True, text_content, metadata, [{"type": "error", "text": text_content}]
            except FileNotFoundError as e:
                logger.error(f"Artifact tool '{tool_name}' failed: {e}")
                payload = {"success": False, "error_code": "ARTIFACT_NOT_FOUND", "message": str(e)}
                text_content = json.dumps(payload, ensure_ascii=False)
                return True, text_content, metadata, [{"type": "error", "text": text_content}]
            except Exception as e:
                logger.error(f"Artifact tool '{tool_name}' failed: {e}")
                payload = {"success": False, "error_code": "ARTIFACT_TOOL_ERROR", "message": str(e)}
                text_content = json.dumps(payload, ensure_ascii=False)
                return True, text_content, metadata, [{"type": "error", "text": text_content}]

        tool_info = self._tool_manager.get_tool(tool_name) if self._tool_manager else None

        is_error = False
        text_content = ""
        metadata = {}
        content_items = []

        if tool_input is None:
            tool_input = {}

        if tool_name not in self._allowed_tools:
            logger.warning(
                f"Blocked MCP tool '{tool_name}' (ID: {tool_id}) because it is not in the explicit allowlist."
            )
            text_content = (
                f"Tool '{tool_name}' is not permitted to execute. "
                "Ask the user to add it to mcp_allowed_tools if this tool is trusted."
            )
            content_items = [{"type": "error", "text": text_content}]
            is_error = True
        elif not tool_info:
            logger.error(f"Tool '{tool_name}' not found in ToolManager.")
            text_content = f"Error: Tool '{tool_name}' is not available."
            content_items = [{"type": "error", "text": text_content}]
            is_error = True
        elif not tool_info.related_server:
            logger.error(f"Tool '{tool_name}' does not have a related server defined.")
            text_content = f"Error: Configuration error for tool '{tool_name}'. No server specified."
            content_items = [{"type": "error", "text": text_content}]
            is_error = True
        else:
            try:
                coerced_args = dict(tool_input) if isinstance(tool_input, dict) else {}
                props = (getattr(tool_info, "input_schema", None) or {}).get("properties") or {}
                for pk, pval in list(coerced_args.items()):
                    pschema = props.get(pk)
                    if not isinstance(pschema, dict):
                        continue
                    ptype = pschema.get("type")
                    if ptype == "integer" and isinstance(pval, str) and pval.strip().lstrip("+-").isdigit():
                        coerced_args[pk] = int(pval.strip())
                    elif ptype == "number" and isinstance(pval, str):
                        try:
                            coerced_args[pk] = float(pval.strip())
                        except ValueError:
                            pass
                    elif ptype == "boolean" and isinstance(pval, str):
                        low = pval.strip().lower()
                        if low in {"true", "1", "yes"}:
                            coerced_args[pk] = True
                        elif low in {"false", "0", "no"}:
                            coerced_args[pk] = False

                result_dict = await self._mcp_client.call_tool(
                    server_name=tool_info.related_server,
                    tool_name=tool_name,
                    tool_args=coerced_args,
                )

                metadata = result_dict.get("metadata", {})
                content_items = result_dict.get("content_items", [])

                # Check if the first content item is an error reported by MCPClient
                if content_items and content_items[0].get("type") == "error":
                    is_error = True
                    text_content = content_items[0].get(
                        "text", "Unknown error from tool execution."
                    )
                elif content_items and content_items[0].get("type") == "text":
                    text_content = content_items[0].get("text", "")
                # If no text item is first, text_content remains ""

                if not is_error:
                    logger.info(f"Tool '{tool_name}' executed successfully.")
                    if content_items:
                        logger.info(f"Content items from tool '{tool_name}':")
                        for item in content_items:
                            item_type = item.get("type", "unknown")
                            logger.info(f"  Type: {item_type}")
                            for key, value in item.items():
                                if (
                                    key != "type" and key != "data"
                                ):  # Avoid logging large data
                                    log_value = (
                                        f"(length: {len(value)})"
                                        if isinstance(value, str) and len(value) > 100
                                        else value
                                    )
                                    logger.info(f"    {key}: {log_value}")

            except (ValueError, RuntimeError, ConnectionError) as e:
                logger.exception(f"Error executing tool '{tool_name}': {e}")
                text_content = f"Error executing tool '{tool_name}': {e}"
                content_items = [{"type": "error", "text": text_content}]
                is_error = True
            except Exception as e:
                logger.exception(f"Unexpected error executing tool '{tool_name}': {e}")
                text_content = f"Unexpected error executing tool '{tool_name}': {e}"
                content_items = [{"type": "error", "text": text_content}]
                is_error = True

        return is_error, text_content, metadata, content_items
