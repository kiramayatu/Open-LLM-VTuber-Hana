from typing import (
    AsyncIterator,
    List,
    Dict,
    Any,
    Callable,
    Literal,
    Union,
    Optional,
    Sequence,
)
from loguru import logger
from .agent_interface import AgentInterface
from ..output_types import SentenceOutput, DisplayText
from ..stateless_llm.stateless_llm_interface import StatelessLLMInterface
from ..stateless_llm.claude_llm import AsyncLLM as ClaudeAsyncLLM
from ..stateless_llm.openai_compatible_llm import AsyncLLM as OpenAICompatibleAsyncLLM
from ..vision_sidecar import analyze_images_with_vision_llm
from ..role_router import (
    ROLE_ROUTER_TOOL_NAMES,
    RoleRouterService,
    get_role_tools_claude,
    get_role_tools_openai,
)
from ...chat_history_manager import get_history
from ..transformers import (
    sentence_divider,
    actions_extractor,
    tts_filter,
    display_processor,
)
from ...config_manager import TTSPreprocessorConfig
from ..input_types import BatchInput, TextData, TextSource
from prompts import prompt_loader
from ...mcpp.tool_manager import ToolManager
from ...mcpp.json_detector import StreamJSONDetector
from ...mcpp.types import ToolCallObject
from ...mcpp.tool_executor import ToolExecutor
from ...artifacts.workspace import WorkspaceManager
from ...artifacts.manager import ArtifactManager
from ...artifacts.tools import ARTIFACT_TOOLS_OPENAI, ARTIFACT_TOOLS_CLAUDE, ArtifactToolService
from ...artifacts.skills import AssistantKnowledgeStore
from ...artifacts.lookup_tools import (
    WorkspaceLookupService,
    get_workspace_lookup_tools_claude,
    get_workspace_lookup_tools_openai,
)


class BasicMemoryAgent(AgentInterface):
    """Agent with basic chat memory and tool calling support."""

    _system: str = "You are a helpful assistant."

    def __init__(
        self,
        llm: StatelessLLMInterface,
        system: str,
        live2d_model,
        tts_preprocessor_config: TTSPreprocessorConfig = None,
        faster_first_response: bool = True,
        segment_method: str = "pysbd",
        use_mcpp: bool = False,
        interrupt_method: Literal["system", "user"] = "user",
        tool_prompts: Dict[str, str] = None,
        tool_manager: Optional[ToolManager] = None,
        tool_executor: Optional[ToolExecutor] = None,
        mcp_prompt_string: str = "",
        artifact_generation_enabled: bool = True,
        artifact_allowed_tools: Optional[list[str]] = None,
        artifact_workspace_root: str = "generated_files",
        artifact_workspace_conversation_id: str | None = None,
        artifact_generation_max_concurrent_jobs: int = 2,
        artifact_generation_max_job_seconds: float = 60.0,
    ):
        """Initialize agent with LLM and configuration."""
        super().__init__()
        self._memory = []
        self._live2d_model = live2d_model
        self._tts_preprocessor_config = tts_preprocessor_config
        self._faster_first_response = faster_first_response
        self._segment_method = segment_method
        self._use_mcpp = use_mcpp
        self.interrupt_method = interrupt_method
        self._tool_prompts = tool_prompts or {}
        self._interrupt_handled = False
        self.prompt_mode_flag = False
        self._vision_llm: Optional[StatelessLLMInterface] = None
        self._coding_llm: Optional[StatelessLLMInterface] = None
        self._automation_llm: Optional[StatelessLLMInterface] = None

        self._tool_manager = tool_manager
        self._tool_executor = tool_executor
        self._mcp_prompt_string = mcp_prompt_string
        self._json_detector = StreamJSONDetector()
        self._artifact_generation_enabled = bool(artifact_generation_enabled)
        self._artifact_allowed_tools = set(artifact_allowed_tools or [])
        self._artifact_workspace_manager = WorkspaceManager(artifact_workspace_root) if self._artifact_generation_enabled else None
        self._artifact_manager = ArtifactManager(
            self._artifact_workspace_manager._db_path
        ) if self._artifact_workspace_manager else None
        self._artifact_workspace_conversation_id = artifact_workspace_conversation_id
        self._artifact_service = (
            ArtifactToolService(
                self._artifact_workspace_manager,
                self._artifact_manager,
                conversation_id=self._artifact_workspace_conversation_id,
            )
            if self._artifact_workspace_manager and self._artifact_manager
            else None
        )
        self._knowledge_store: Optional[AssistantKnowledgeStore] = None
        self._workspace_lookup_service: Optional[WorkspaceLookupService] = None
        try:
            self._knowledge_store = AssistantKnowledgeStore(artifact_workspace_root)
            self._workspace_lookup_service = WorkspaceLookupService(
                self._knowledge_store
            )
        except Exception as exc:
            logger.warning(f"Failed to initialize WorkspaceLookupService: {exc}")

        if (
            self._artifact_service is not None
            or self._workspace_lookup_service is not None
        ) and self._tool_executor is None:
            self._tool_executor = ToolExecutor(
                mcp_client=None,
                tool_manager=tool_manager,
                allowed_tools=[],
                artifact_service=self._artifact_service,
                artifact_allowed_tools=self._artifact_allowed_tools,
                artifact_generation_max_concurrent_jobs=artifact_generation_max_concurrent_jobs,
                artifact_generation_max_job_seconds=artifact_generation_max_job_seconds,
            )
        elif self._tool_executor is not None and hasattr(self._tool_executor, "_artifact_service"):
            self._tool_executor._artifact_service = self._artifact_service
            self._tool_executor._artifact_allowed_tools = set(self._artifact_allowed_tools)
            self._tool_executor.configure_artifact_generation(
                max_concurrent_jobs=artifact_generation_max_concurrent_jobs,
                max_job_seconds=artifact_generation_max_job_seconds,
            )
        if self._tool_executor is not None and hasattr(
            self._tool_executor, "set_workspace_lookup_service"
        ):
            self._tool_executor.set_workspace_lookup_service(
                self._workspace_lookup_service
            )

        self._formatted_tools_openai = []
        self._formatted_tools_claude = []
        if self._tool_manager:
            self._formatted_tools_openai = self._tool_manager.get_formatted_tools(
                "OpenAI"
            )
            self._formatted_tools_claude = self._tool_manager.get_formatted_tools(
                "Claude"
            )
            logger.debug(
                f"Agent received pre-formatted tools - OpenAI: {len(self._formatted_tools_openai)}, Claude: {len(self._formatted_tools_claude)}"
            )
        if self._artifact_generation_enabled:
            self._formatted_tools_openai.extend(
                tool for tool in ARTIFACT_TOOLS_OPENAI
                if tool["function"]["name"] in self._artifact_allowed_tools
            )
            self._formatted_tools_claude.extend(
                tool for tool in ARTIFACT_TOOLS_CLAUDE
                if tool["name"] in self._artifact_allowed_tools
            )
        else:
            logger.debug(
                "ToolManager not provided, agent will not have pre-formatted tools."
            )

        self._set_llm(llm)
        self.set_system(system if system else self._system)

        if self._use_mcpp and not all(
            [
                self._tool_manager,
                self._tool_executor,
                self._json_detector,
            ]
        ):
            logger.warning(
                "use_mcpp is True, but some MCP components are missing in the agent. Tool calling might not work as expected."
            )
        elif not self._use_mcpp and self._tool_manager is not None:
            logger.warning(
                "use_mcpp is False, but some MCP components were passed to the agent."
            )

        logger.info("BasicMemoryAgent initialized.")

    def _set_llm(self, llm: StatelessLLMInterface):
        """Set the LLM for chat completion."""
        self._llm = llm
        self.chat = self._chat_function_factory()

    def set_system(self, system: str):
        """Set the system prompt."""
        logger.debug(f"Memory Agent: Setting system prompt: '''{system}'''")

        if self.interrupt_method == "user":
            system = f"{system}\n\nIf you received `[interrupted by user]` signal, you were interrupted."

        self._system = system

    def _add_message(
        self,
        message: Union[str, List[Dict[str, Any]]],
        role: str,
        display_text: DisplayText | None = None,
        skip_memory: bool = False,
    ):
        """Add message to memory."""
        if skip_memory:
            return

        text_content = ""
        if isinstance(message, list):
            for item in message:
                if item.get("type") == "text":
                    text_content += item["text"] + " "
            text_content = text_content.strip()
        elif isinstance(message, str):
            text_content = message
        else:
            logger.warning(
                f"_add_message received unexpected message type: {type(message)}"
            )
            text_content = str(message)

        if not text_content and role == "assistant":
            return

        message_data = {
            "role": role,
            "content": text_content,
        }

        if display_text:
            if display_text.name:
                message_data["name"] = display_text.name
            if display_text.avatar:
                message_data["avatar"] = display_text.avatar

        if (
            self._memory
            and self._memory[-1]["role"] == role
            and self._memory[-1]["content"] == text_content
        ):
            return

        self._memory.append(message_data)

    def set_memory_from_history(self, conf_uid: str, history_uid: str) -> None:
        """Load memory from chat history."""
        messages = get_history(conf_uid, history_uid)

        self._memory = []
        for msg in messages:
            role = "user" if msg["role"] == "human" else "assistant"
            content = msg["content"]
            if isinstance(content, str) and content:
                self._memory.append(
                    {
                        "role": role,
                        "content": content,
                    }
                )
            else:
                logger.warning(f"Skipping invalid message from history: {msg}")
        logger.info(f"Loaded {len(self._memory)} messages from history.")

    def handle_interrupt(self, heard_response: str) -> None:
        """Handle user interruption."""
        if self._interrupt_handled:
            return

        self._interrupt_handled = True

        if self._memory and self._memory[-1]["role"] == "assistant":
            if not self._memory[-1]["content"].endswith("..."):
                self._memory[-1]["content"] = heard_response + "..."
            else:
                self._memory[-1]["content"] = heard_response + "..."
        else:
            if heard_response:
                self._memory.append(
                    {
                        "role": "assistant",
                        "content": heard_response + "...",
                    }
                )

        interrupt_role = "system" if self.interrupt_method == "system" else "user"
        self._memory.append(
            {
                "role": interrupt_role,
                "content": "[Interrupted by user]",
            }
        )
        logger.info(f"Handled interrupt with role '{interrupt_role}'.")

    def _to_text_prompt(self, input_data: BatchInput) -> str:
        """Format input data to text prompt."""
        message_parts = []

        for text_data in input_data.texts:
            if text_data.source == TextSource.INPUT:
                message_parts.append(text_data.content)
            elif text_data.source == TextSource.CLIPBOARD:
                message_parts.append(
                    f"[User shared content from clipboard: {text_data.content}]"
                )

        if input_data.images:
            message_parts.append("\n[User has also provided images]")

        return "\n".join(message_parts).strip()

    def _to_messages(self, input_data: BatchInput) -> List[Dict[str, Any]]:
        """Prepare messages for LLM API call."""
        messages = self._memory.copy()
        user_content = []
        text_prompt = self._to_text_prompt(input_data)
        if text_prompt:
            user_content.append({"type": "text", "text": text_prompt})

        if input_data.images:
            image_added = False
            for img_data in input_data.images:
                if isinstance(img_data.data, str) and img_data.data.startswith(
                    "data:image"
                ):
                    user_content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": img_data.data, "detail": "auto"},
                        }
                    )
                    image_added = True
                else:
                    logger.error(
                        f"Invalid image data format: {type(img_data.data)}. Skipping image."
                    )

            if not image_added and not text_prompt:
                logger.warning(
                    "User input contains images but none could be processed."
                )

        if user_content:
            user_message = {"role": "user", "content": user_content}
            messages.append(user_message)

            skip_memory = False
            if input_data.metadata and input_data.metadata.get("skip_memory", False):
                skip_memory = True

            if not skip_memory:
                self._add_message(
                    text_prompt if text_prompt else "[User provided image(s)]", "user"
                )
        else:
            logger.warning("No content generated for user message.")

        return messages

    @staticmethod
    def _build_clock_and_tool_rules(tools: Optional[List[Dict[str, Any]]] = None) -> str:
        """Build a turn-fresh local clock and external-tool enforcement note."""
        from datetime import datetime as _dt

        _now = _dt.now().astimezone()
        _tz_iso = _now.strftime("%z")
        if len(_tz_iso) == 5:
            _tz_iso = f"{_tz_iso[:3]}:{_tz_iso[3:]}"
        _tz_name = _now.tzname() or _tz_iso

        ext_names: list[str] = []
        for tool in tools or []:
            name = tool.get("function", {}).get("name") or tool.get("name") or ""
            if name and not name.startswith("artifact_"):
                ext_names.append(name)

        ext_note = (
            f"Active external/MCP tools: {', '.join(ext_names)}. "
            "You MUST call the appropriate external/MCP tool directly when asked to schedule, check, update, or delete calendar events or perform external actions—NEVER claim you cannot do it or substitute artifact_create_file. "
            "If an update or delete tool requires an ID (such as Event_ID), NEVER ask the user for the ID—call the search/list tool (e.g. Get_many_events_in_Google_Calendar) first to look up the event ID yourself (always use Limit>=20, NEVER Limit=1, so overlapping events aren't missed), then call the update/delete tool."
            if ext_names
            else "NEVER use artifact_create_file to fake or simulate external actions (like Google Calendar events, reminders, or searches)."
        )
        return (
            f"\n\n[Clock & Tool Rules] Current local date & time: {_now.strftime('%A, %Y-%m-%d %H:%M:%S')} ({_tz_name}, {_tz_iso}). "
            f"1) For ANY scheduling/calendar tool calls, ALWAYS use {_now.strftime('%Y-%m-%d')} for 'today' "
            f"and timezone offset {_tz_iso} (never guess 2023/2024 dates or UTC/America/New_York). "
            f"2) {ext_note}"
        )

    @staticmethod
    def _extract_last_user_text(messages: List[Dict[str, Any]]) -> str:
        """Return plain text of the latest user message in messages."""
        for msg in reversed(messages):
            if msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [
                    str(p.get("text", ""))
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                ]
                return " ".join(parts)
        return ""

    @classmethod
    def _detect_forced_calendar_tool(
        cls,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> tuple[str, Optional[str], Optional[set[str]]]:
        """Return (directive_text, forced_tool_name, narrowed_tool_names) for calendar trigger words."""
        user_text = cls._extract_last_user_text(messages).strip()
        if not user_text or user_text.startswith("[Proactive Reminder"):
            return ("", None, None)

        tool_names = {
            (t.get("function", {}).get("name") or t.get("name") or "")
            for t in (tools or [])
        }
        has_get = "Get_many_events_in_Google_Calendar" in tool_names
        has_create = "Create_an_event_in_Google_Calendar" in tool_names
        has_update = "Update_an_event_in_Google_Calendar" in tool_names
        has_delete = "Delete_an_event_in_Google_Calendar" in tool_names
        if not (has_get or has_create or has_update or has_delete):
            return ("", None, None)

        lowered = user_text.lower()
        cal_nouns = (
            "calendar",
            "event",
            "meeting",
            "appointment",
            "reminder",
            "schedule",
        )
        if not any(noun in lowered for noun in cal_nouns):
            return ("", None, None)

        if (has_delete or has_update) and any(
            v in lowered
            for v in (
                "delete",
                "remove",
                "cancel",
                "update",
                "reschedule",
                "move",
                "change",
                "delay",
                "postpone",
            )
        ):
            lookup_hint = (
                "call Get_many_events_in_Google_Calendar NOW to fetch the Event_ID yourself, then "
                if has_get
                else ""
            )
            forced = (
                "Get_many_events_in_Google_Calendar"
                if has_get
                else (
                    "Delete_an_event_in_Google_Calendar"
                    if has_delete
                    else "Update_an_event_in_Google_Calendar"
                )
            )
            narrowed = {
                t
                for t in (
                    "Get_many_events_in_Google_Calendar",
                    "Delete_an_event_in_Google_Calendar",
                    "Update_an_event_in_Google_Calendar",
                )
                if t in tool_names
            }
            return (
                "[MANDATORY ACTION] The user asked to modify or delete a calendar event. "
                "IGNORE any earlier conversation claim that you lack Event_IDs or cannot do this. "
                f"You MUST {lookup_hint}call the delete/update calendar tool immediately. "
                "Do NOT ask the user for Event_ID.",
                forced,
                narrowed,
            )

        if has_create and any(
            v in lowered for v in ("add", "create", "schedule", "remind", "book", "set")
        ):
            return (
                "[MANDATORY ACTION] The user asked to add/schedule a calendar event or reminder. "
                "IGNORE any earlier refusal in chat history. "
                "You MUST call Create_an_event_in_Google_Calendar NOW. "
                "Do NOT claim you cannot set reminders and do NOT use artifact_create_file.",
                "Create_an_event_in_Google_Calendar",
                {"Create_an_event_in_Google_Calendar"},
            )

        if has_get and any(
            v in lowered
            for v in ("check", "list", "show", "what", "do i have", "any ", "agenda")
        ):
            return (
                "[MANDATORY ACTION] The user is asking about their calendar schedule. "
                "You MUST call Get_many_events_in_Google_Calendar NOW to check real events.",
                "Get_many_events_in_Google_Calendar",
                {"Get_many_events_in_Google_Calendar"},
            )

        return ("", None, None)

    @classmethod
    def _build_turn_tool_directive(
        cls,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Return a mandatory turn-only tool directive when trigger words match."""
        directive, _, _ = cls._detect_forced_calendar_tool(messages, tools)
        return directive

    async def _claude_tool_interaction_loop(
        self,
        initial_messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> AsyncIterator[Union[str, Dict[str, Any]]]:
        """Handle Claude interaction loop with tool support."""
        messages = initial_messages.copy()
        current_turn_text = ""
        pending_tool_calls = []
        current_assistant_message_content = []
        directive = self._build_turn_tool_directive(messages, tools)
        system_prompt = f"{self._system}{self._build_clock_and_tool_rules(tools)}"
        if directive:
            system_prompt = f"{system_prompt}\n\n{directive}"

        while True:
            stream = self._llm.chat_completion(messages, system_prompt, tools=tools)
            pending_tool_calls.clear()
            current_assistant_message_content.clear()

            async for event in stream:
                if event["type"] == "text_delta":
                    text = event["text"]
                    current_turn_text += text
                    yield text
                    if (
                        not current_assistant_message_content
                        or current_assistant_message_content[-1]["type"] != "text"
                    ):
                        current_assistant_message_content.append(
                            {"type": "text", "text": text}
                        )
                    else:
                        current_assistant_message_content[-1]["text"] += text
                elif event["type"] == "tool_use_complete":
                    tool_call_data = event["data"]
                    logger.info(
                        f"Tool request: {tool_call_data['name']} (ID: {tool_call_data['id']})"
                    )
                    pending_tool_calls.append(tool_call_data)
                    current_assistant_message_content.append(
                        {
                            "type": "tool_use",
                            "id": tool_call_data["id"],
                            "name": tool_call_data["name"],
                            "input": tool_call_data["input"],
                        }
                    )
                # elif event["type"] == "message_delta":
                #     if event["data"]["delta"].get("stop_reason"):
                #         stop_reason = event["data"]["delta"].get("stop_reason")
                elif event["type"] == "message_stop":
                    break
                elif event["type"] == "error":
                    logger.error(f"LLM API Error: {event['message']}")
                    yield f"[Error from LLM: {event['message']}]"
                    return

            if pending_tool_calls:
                filtered_assistant_content = [
                    block
                    for block in current_assistant_message_content
                    if not (
                        block.get("type") == "text"
                        and not block.get("text", "").strip()
                    )
                ]

                if filtered_assistant_content:
                    messages.append(
                        {"role": "assistant", "content": filtered_assistant_content}
                    )
                    assistant_text_for_memory = "".join(
                        [
                            c["text"]
                            for c in filtered_assistant_content
                            if c["type"] == "text"
                        ]
                    ).strip()
                    if assistant_text_for_memory:
                        self._add_message(assistant_text_for_memory, "assistant")

                tool_results_for_llm = []
                if not self._tool_executor:
                    logger.error(
                        "Claude Tool interaction requested but ToolExecutor is not available."
                    )
                    yield "[Error: ToolExecutor not configured]"
                    return

                tool_executor_iterator = self._tool_executor.execute_tools(
                    tool_calls=pending_tool_calls,
                    caller_mode="Claude",
                )
                try:
                    while True:
                        update = await anext(tool_executor_iterator)
                        if update.get("type") == "final_tool_results":
                            tool_results_for_llm = update.get("results", [])
                            break
                        else:
                            yield update
                except StopAsyncIteration:
                    logger.warning(
                        "Tool executor finished without final results marker."
                    )

                if tool_results_for_llm:
                    messages.append({"role": "user", "content": tool_results_for_llm})

                # stop_reason = None
                continue
            else:
                if current_turn_text:
                    self._add_message(current_turn_text, "assistant")
                return

    async def _openai_tool_interaction_loop(
        self,
        initial_messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> AsyncIterator[Union[str, Dict[str, Any]]]:
        """Handle OpenAI interaction with tool support."""
        messages = initial_messages.copy()
        current_turn_text = ""
        pending_tool_calls: Union[List[ToolCallObject], List[Dict[str, Any]]] = []
        base_system = f"{self._system}{self._build_clock_and_tool_rules(tools)}"
        directive, forced_tool_name, narrowed_tool_names = (
            self._detect_forced_calendar_tool(messages, tools)
        )
        if directive:
            messages.append({"role": "system", "content": directive})
        current_system_prompt = base_system
        forced_tool_pending = bool(forced_tool_name)
        forced_retry_count = 0

        while True:
            tool_choice_for_api = None
            if self.prompt_mode_flag:
                if self._mcp_prompt_string:
                    current_system_prompt = (
                        f"{base_system}\n\n{self._mcp_prompt_string}"
                    )
                else:
                    logger.warning("Prompt mode active but mcp_prompt_string is empty!")
                    current_system_prompt = base_system
                tools_for_api = None
            else:
                current_system_prompt = base_system
                if forced_tool_pending and narrowed_tool_names:
                    narrowed = [
                        t
                        for t in tools
                        if (t.get("function", {}).get("name") or t.get("name"))
                        in narrowed_tool_names
                    ]
                    tools_for_api = narrowed or tools
                    tool_choice_for_api = {
                        "type": "function",
                        "function": {"name": forced_tool_name},
                    }
                else:
                    tools_for_api = tools

            if tool_choice_for_api is not None:
                try:
                    stream = self._llm.chat_completion(
                        messages,
                        current_system_prompt,
                        tools=tools_for_api,
                        tool_choice=tool_choice_for_api,
                    )
                except TypeError:
                    stream = self._llm.chat_completion(
                        messages, current_system_prompt, tools=tools_for_api
                    )
            else:
                stream = self._llm.chat_completion(
                    messages, current_system_prompt, tools=tools_for_api
                )
            pending_tool_calls.clear()
            current_turn_text = ""
            buffered_chunks: List[str] = []
            buffer_text_for_forced = forced_tool_pending and not self.prompt_mode_flag
            assistant_message_for_api = None
            detected_prompt_json = None
            goto_next_while_iteration = False

            async for event in stream:
                if self.prompt_mode_flag:
                    if isinstance(event, str):
                        current_turn_text += event
                        if self._json_detector:
                            potential_json = self._json_detector.process_chunk(event)
                            if potential_json:
                                try:
                                    if isinstance(potential_json, list):
                                        detected_prompt_json = potential_json
                                    elif isinstance(potential_json, dict):
                                        detected_prompt_json = [potential_json]

                                    if detected_prompt_json:
                                        break
                                except Exception as e:
                                    logger.error(f"Error parsing detected JSON: {e}")
                                    if self._json_detector:
                                        self._json_detector.reset()
                                    yield f"[Error parsing tool JSON: {e}]"
                                    goto_next_while_iteration = True
                                    break
                        yield event
                else:
                    if event == "__API_NOT_SUPPORT_TOOLS__":
                        logger.warning(
                            f"LLM {getattr(self._llm, 'model', '')} has no native tool support. Switching to prompt mode."
                        )
                        self.prompt_mode_flag = True
                        tools = []
                        if self._tool_manager and hasattr(self._tool_manager, "disable"):
                            self._tool_manager.disable()
                        if self._json_detector:
                            self._json_detector.reset()
                        goto_next_while_iteration = True
                        break
                    elif isinstance(event, str):
                        current_turn_text += event
                        if buffer_text_for_forced:
                            buffered_chunks.append(event)
                        else:
                            yield event
                    elif isinstance(event, list) and all(
                        isinstance(tc, ToolCallObject) for tc in event
                    ):
                        pending_tool_calls = event
                        assistant_message_for_api = {
                            "role": "assistant",
                            "content": current_turn_text if current_turn_text else None,
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": tc.type,
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    },
                                }
                                for tc in pending_tool_calls
                            ],
                        }
                        break
            if goto_next_while_iteration:
                continue

            if detected_prompt_json:
                logger.info("Processing tools detected via prompt mode JSON.")
                self._add_message(current_turn_text, "assistant")

                parsed_tools = self._tool_executor.process_tool_from_prompt_json(
                    detected_prompt_json
                )
                if parsed_tools:
                    tool_results_for_llm = []
                    if not self._tool_executor:
                        logger.error(
                            "Prompt Tool interaction requested but ToolExecutor/MCPClient is not available."
                        )
                        yield "[Error: ToolExecutor/MCPClient not configured for prompt mode]"
                        continue

                    tool_executor_iterator = self._tool_executor.execute_tools(
                        tool_calls=parsed_tools,
                        caller_mode="Prompt",
                    )
                    try:
                        while True:
                            update = await anext(tool_executor_iterator)
                            if update.get("type") == "final_tool_results":
                                tool_results_for_llm = update.get("results", [])
                                break
                            else:
                                yield update
                    except StopAsyncIteration:
                        logger.warning(
                            "Prompt mode tool executor finished without final results marker."
                        )

                    if tool_results_for_llm:
                        result_strings = [
                            res.get("content", "Error: Malformed result")
                            for res in tool_results_for_llm
                        ]
                        combined_results_str = "\n".join(result_strings)
                        messages.append(
                            {"role": "user", "content": combined_results_str}
                        )
                continue

            elif pending_tool_calls and assistant_message_for_api:
                forced_tool_pending = False
                messages.append(assistant_message_for_api)
                if current_turn_text:
                    self._add_message(current_turn_text, "assistant")

                tool_results_for_llm = []
                if not self._tool_executor:
                    logger.error(
                        "OpenAI Tool interaction requested but ToolExecutor/MCPClient is not available."
                    )
                    yield "[Error: ToolExecutor/MCPClient not configured for OpenAI mode]"
                    continue

                tool_executor_iterator = self._tool_executor.execute_tools(
                    tool_calls=pending_tool_calls,
                    caller_mode="OpenAI",
                )
                try:
                    while True:
                        update = await anext(tool_executor_iterator)
                        if update.get("type") == "final_tool_results":
                            tool_results_for_llm = update.get("results", [])
                            break
                        else:
                            yield update
                except StopAsyncIteration:
                    logger.warning(
                        "OpenAI tool executor finished without final results marker."
                    )

                if tool_results_for_llm:
                    messages.extend(tool_results_for_llm)
                continue

            else:
                if buffer_text_for_forced and forced_retry_count < 1:
                    forced_retry_count += 1
                    logger.warning(
                        f"Model returned text without calling required tool '{forced_tool_name}'; discarding hallucinated reply and retrying."
                    )
                    messages.append(
                        {
                            "role": "system",
                            "content": (
                                f"ERROR: You replied with text without calling {forced_tool_name}. "
                                f"You MUST emit a tool call to {forced_tool_name} right now. "
                                "Do NOT claim the action is done until the tool has actually executed."
                            ),
                        }
                    )
                    continue
                if buffer_text_for_forced and buffered_chunks:
                    for chunk in buffered_chunks:
                        yield chunk
                if current_turn_text:
                    self._add_message(current_turn_text, "assistant")
                return

    def set_role_llms(
        self,
        *,
        vision_llm: Optional[StatelessLLMInterface] = None,
        coding_llm: Optional[StatelessLLMInterface] = None,
        automation_llm: Optional[StatelessLLMInterface] = None,
    ) -> None:
        """Attach or update specialist sidecar LLM instances for multi-LLM routing."""
        self._vision_llm = vision_llm
        self._coding_llm = coding_llm
        self._automation_llm = automation_llm

        has_coding = coding_llm is not None
        has_automation = automation_llm is not None
        self._role_router_service = (
            RoleRouterService(coding_llm=coding_llm, automation_llm=automation_llm)
            if (has_coding or has_automation)
            else None
        )

        if self._role_router_service is not None and self._tool_executor is None:
            self._tool_executor = ToolExecutor(
                mcp_client=None,
                tool_manager=self._tool_manager,
                allowed_tools=[],
            )
        if self._tool_executor is not None and hasattr(
            self._tool_executor, "set_role_router_service"
        ):
            self._tool_executor.set_role_router_service(self._role_router_service)

        # Rebuild role-router tools cleanly without duplicating on hot-swaps
        self._formatted_tools_openai = [
            t
            for t in self._formatted_tools_openai
            if t.get("function", {}).get("name") not in ROLE_ROUTER_TOOL_NAMES
        ] + get_role_tools_openai(has_coding=has_coding, has_automation=has_automation)
        self._formatted_tools_claude = [
            t
            for t in self._formatted_tools_claude
            if t.get("name") not in ROLE_ROUTER_TOOL_NAMES
        ] + get_role_tools_claude(has_coding=has_coding, has_automation=has_automation)

    def set_mcp_tools(
        self,
        *,
        tool_manager: Optional[ToolManager],
        mcp_client: Optional[Any],
        allowed_tools: Sequence[str] | set[str],
        mcp_prompt_string: str = "",
    ) -> None:
        """Hot-swap MCP tools and allowlist while preserving built-in artifact/role/workspace tools."""
        self._tool_manager = tool_manager
        self._mcp_prompt_string = mcp_prompt_string or ""
        self._use_mcpp = bool(tool_manager is not None and len(allowed_tools) > 0)

        if self._tool_executor is None:
            self._tool_executor = ToolExecutor(
                mcp_client=mcp_client,
                tool_manager=tool_manager,
                allowed_tools=list(allowed_tools),
                artifact_service=self._artifact_service,
                artifact_allowed_tools=list(self._artifact_allowed_tools),
            )
            if self._role_router_service is not None:
                self._tool_executor.set_role_router_service(self._role_router_service)
            if self._workspace_lookup_service is not None:
                self._tool_executor.set_workspace_lookup_service(
                    self._workspace_lookup_service
                )
        else:
            self._tool_executor._mcp_client = mcp_client
            self._tool_executor._tool_manager = tool_manager
            self._tool_executor._allowed_tools = set(allowed_tools)

        # Rebuild tool schemas cleanly without duplicating artifact or role-router tools
        new_openai: List[Dict[str, Any]] = []
        new_claude: List[Dict[str, Any]] = []
        if tool_manager is not None:
            new_openai.extend(tool_manager.get_formatted_tools("OpenAI"))
            new_claude.extend(tool_manager.get_formatted_tools("Claude"))
        if self._artifact_generation_enabled:
            new_openai.extend(
                tool
                for tool in ARTIFACT_TOOLS_OPENAI
                if tool["function"]["name"] in self._artifact_allowed_tools
            )
            new_claude.extend(
                tool
                for tool in ARTIFACT_TOOLS_CLAUDE
                if tool["name"] in self._artifact_allowed_tools
            )
        has_coding = self._coding_llm is not None
        has_automation = self._automation_llm is not None
        new_openai.extend(
            get_role_tools_openai(has_coding=has_coding, has_automation=has_automation)
        )
        new_claude.extend(
            get_role_tools_claude(has_coding=has_coding, has_automation=has_automation)
        )
        self._formatted_tools_openai = new_openai
        self._formatted_tools_claude = new_claude

    def _chat_function_factory(
        self,
    ) -> Callable[[BatchInput], AsyncIterator[Union[SentenceOutput, Dict[str, Any]]]]:
        """Create the chat pipeline function."""

        @staticmethod
        def _append_turn_context(messages: List[Dict[str, Any]], header: str, block: str) -> None:
            if not messages or not block:
                return
            last_msg = messages[-1]
            if last_msg.get("role") != "user":
                return
            addition = f"\n\n{header}\n{block}"
            if isinstance(last_msg.get("content"), list):
                last_msg["content"] = list(last_msg["content"]) + [{"type": "text", "text": addition}]
            elif isinstance(last_msg.get("content"), str):
                last_msg["content"] = last_msg["content"] + addition

        async def _post_turn_learn(raw_text: str, vision_obs: str) -> None:
            try:
                from ...artifacts.memory_store import PersonalMemoryStore

                ws_root = getattr(self, "_artifact_workspace_root", None) or getattr(
                    getattr(self, "_workspace_manager", None), "root_dir", "generated_files"
                )
                regex_events: list[dict[str, Any]] = []
                allow_llm_extract = False
                with PersonalMemoryStore(ws_root) as mstore:
                    b_cfg = mstore.get_settings()
                    allow_llm_extract = bool(
                        b_cfg.get("memories_enabled", True) and b_cfg.get("learn_from_chat", True)
                    )
                    if raw_text:
                        regex_events = mstore.extract_from_turn_background(raw_text)
                    if vision_obs:
                        low = vision_obs.lower()
                        if any(k in low for k in ("vs code", "vscode", "ide", "terminal", "code", "python", "javascript")):
                            mstore.record_observation("vision_coding", source="vision", label="User codes in an IDE / terminal")
                        elif any(k in low for k in ("manga", "comic", "manhwa", "panel")):
                            mstore.record_observation("vision_reading_manga", source="vision", label="User reads manga or comics on screen")
                        else:
                            mstore.record_observation("vision_screen_share", source="vision", label="User shares screen/camera during sessions")

                # Autonomous background learning from natural back-and-forth conversation
                # (no special trigger phrases required; uses recent context so short replies like
                # "fantasy and isekai" after Hana's question are understood accurately).
                import re as _re

                clean_raw = (raw_text or "").strip()
                trivial_filler = bool(
                    _re.fullmatch(
                        r"(?:hi+|hey+|hello+|yo+|ok(?:ay)?|yes|yeah|yep|no|nope|nah|thanks?|thx|lol|haha+|hmm+|nice|cool|good|sure|bye+)[!?.~\s]*",
                        clean_raw,
                        flags=_re.IGNORECASE,
                    )
                )
                if (
                    allow_llm_extract
                    and not regex_events
                    and len(clean_raw) >= 4
                    and not trivial_filler
                    and not clean_raw.startswith("@")
                    and self._llm is not None
                    and hasattr(self._llm, "chat_completion")
                ):
                    recent_lines: list[str] = []
                    for msg in list(getattr(self, "_memory", []) or [])[-4:]:
                        role = msg.get("role", "")
                        content = msg.get("content", "")
                        if isinstance(content, list):
                            content = " ".join(
                                str(p.get("text", "")) for p in content if isinstance(p, dict)
                            )
                        content = str(content or "").strip()
                        if role in {"user", "assistant"} and content:
                            # Strip injected turn context blocks so we only inspect real dialogue
                            content = content.split("\n\n[Personal Memory Context]")[0].split(
                                "\n\n[Relevant Workspace Knowledge"
                            )[0].strip()
                            if content:
                                speaker = "User" if role == "user" else "Assistant"
                                recent_lines.append(f"{speaker}: {content[:260]}")
                    if not recent_lines or not recent_lines[-1].startswith("User:"):
                        recent_lines.append(f"User: {clean_raw[:400]}")
                    convo_snippet = "\n".join(recent_lines[-4:])

                    extract_sys = (
                        "You are an autonomous memory curator observing a casual conversation.\n"
                        "From the User's latest message (using the Assistant's previous question for context), "
                        "extract up to 2 genuinely useful, lasting facts about the User.\n"
                        "Format each line as ONE of:\n"
                        "- CORE: <stable identity fact, e.g. name, job, location, language>\n"
                        "- PREF: <taste, hobby, favorite genre/food, communication preference>\n"
                        "- EPISODIC: <current project, plan, or recent event>\n"
                        "- SKILL: <short title> | <reusable step-by-step rule ONLY if user described a recurring workflow>\n"
                        "Ignore small talk, greetings, or questions with no personal info. "
                        "If nothing worth remembering, reply with exactly: NONE"
                    )
                    extract_msgs = [{"role": "user", "content": convo_snippet}]
                    chunks: list[str] = []
                    async for ev in self._llm.chat_completion(extract_msgs, system=extract_sys):
                        if isinstance(ev, dict) and ev.get("type") == "text_delta":
                            chunks.append(ev.get("text", ""))
                        elif isinstance(ev, str):
                            chunks.append(ev)

                    raw_out = "".join(chunks).strip()
                    raw_out = _re.sub(
                        r"<think>[\s\S]*?</think>", "", raw_out, flags=_re.IGNORECASE
                    ).strip()
                    if raw_out and raw_out.upper() != "NONE":
                        from ...artifacts.skill_distiller import has_unsafe_directive
                        from ...artifacts.skills import AssistantKnowledgeStore

                        cat_map = {
                            "CORE": "core_profile",
                            "PREF": "preference",
                            "EPISODIC": "episodic",
                        }
                        saved = 0
                        with PersonalMemoryStore(ws_root) as mstore:
                            for ln in raw_out.splitlines():
                                cleaned_ln = _re.sub(r"^\s*[-*•\d.)]+\s*", "", ln).strip()
                                if not cleaned_ln or cleaned_ln.upper() == "NONE":
                                    continue
                                m_skill = _re.match(r"^SKILL\s*:\s*(.+?)\s*\|\s*(.+)$", cleaned_ln, flags=_re.IGNORECASE)
                                if m_skill:
                                    s_title = m_skill.group(1).strip()[:80]
                                    s_body = m_skill.group(2).strip()[:300]
                                    if len(s_title) >= 3 and len(s_body) >= 10 and not has_unsafe_directive(s_body):
                                        with AssistantKnowledgeStore(ws_root) as kstore:
                                            kstore.create_skill_smart(
                                                title=s_title,
                                                content=f"- {s_body}",
                                                trigger_mode="pending_review",
                                                enabled=False,
                                            )
                                        logger.info(f"⚡ Auto-proposed pending skill from chat: {s_title}")
                                    continue
                                m_tag = _re.match(
                                    r"^(CORE|PREF|EPISODIC)\s*:\s*(.+)$",
                                    cleaned_ln,
                                    flags=_re.IGNORECASE,
                                )
                                if m_tag:
                                    cat = cat_map[m_tag.group(1).upper()]
                                    fact = m_tag.group(2).strip()
                                else:
                                    cat = "preference"
                                    fact = cleaned_ln
                                if len(fact) >= 6 and fact.upper() != "NONE":
                                    _, status = mstore.add_memory(
                                        fact[:220],
                                        category=cat,
                                        scope="global",
                                        confidence=0.86,
                                    )
                                    if status in {"created", "updated"}:
                                        saved += 1
                                        if saved >= 2:
                                            break
                        if saved:
                            logger.info(f"🧠 Auto-learned {saved} memory item(s) from conversation.")
            except Exception as exc:
                logger.warning(f"Background memory learning failed ({type(exc).__name__}): {exc}")

        @tts_filter(self._tts_preprocessor_config)
        @display_processor()
        @actions_extractor(self._live2d_model)
        @sentence_divider(
            faster_first_response=self._faster_first_response,
            segment_method=self._segment_method,
            valid_tags=["think"],
        )
        async def chat_with_memory(
            input_data: BatchInput,
        ) -> AsyncIterator[Union[str, Dict[str, Any]]]:
            """Process chat with memory and tools."""
            self.reset_interrupt()
            self.prompt_mode_flag = False

            effective_input = input_data
            vision_obs_text = ""
            if input_data.images and self._vision_llm is not None:
                user_text = self._to_text_prompt(
                    BatchInput(texts=list(input_data.texts), images=None)
                )
                vision_res = await analyze_images_with_vision_llm(
                    input_data.images,
                    user_text,
                    self._vision_llm,
                )
                extra_texts = list(input_data.texts)
                if vision_res.ok and vision_res.observation:
                    vision_obs_text = vision_res.observation
                    extra_texts.append(
                        TextData(
                            source=TextSource.INPUT,
                            content=(
                                "[Visual Observation from user's screen/camera — "
                                "use this directly to answer the user naturally in character]:\n"
                                f"{vision_res.observation}"
                            ),
                        )
                    )
                else:
                    extra_texts.append(
                        TextData(
                            source=TextSource.INPUT,
                            content=(
                                "[System Note: The user shared an image/screen, but the "
                                f"Vision sidecar could not analyze it ({vision_res.error}). "
                                "Let the user know briefly in character.]"
                            ),
                        )
                    )
                effective_input = BatchInput(
                    texts=extra_texts,
                    images=None,
                    files=input_data.files,
                    metadata=input_data.metadata,
                )

            messages = self._to_messages(effective_input)
            raw_user_text = self._to_text_prompt(effective_input)

            # Inject relevant 3-tier personal memories & matched on-demand skills for this turn
            try:
                from ...artifacts.memory_store import PersonalMemoryStore
                from ...artifacts.skills import AssistantKnowledgeStore

                ws_root = getattr(self, "_artifact_workspace_root", None) or getattr(
                    getattr(self, "_workspace_manager", None), "root_dir", "generated_files"
                )
                with PersonalMemoryStore(ws_root) as mstore:
                    mem_block = mstore.build_memory_prompt_block(raw_user_text)
                if mem_block:
                    _append_turn_context(messages, "[Personal Memory Context]", mem_block)
                with AssistantKnowledgeStore(ws_root) as kstore:
                    matched_skill_block = kstore.build_matched_ondemand_skills_block(raw_user_text)
                if matched_skill_block:
                    _append_turn_context(messages, "[Matched On-Demand Skills]", matched_skill_block)
            except Exception as exc:
                logger.debug(f"Personal memory/skill recall skipped: {exc}")

            # Resolve @filename.ext mentions into framed document context for this turn only
            # (without bloating long-term conversation memory).
            resolved_mentions = []
            if self._workspace_lookup_service is not None and messages:
                resolved_mentions = self._workspace_lookup_service.resolve_at_mentions(
                    raw_user_text
                )
                if resolved_mentions:
                    mention_block = "\n\n".join(
                        framed for _, framed in resolved_mentions
                    )
                    _append_turn_context(messages, "[Referenced Workspace Documents]", mention_block)

            has_workspace_docs = (
                self._workspace_lookup_service is not None
                and self._workspace_lookup_service.has_indexed_documents()
            )
            # Auto-inject top Hybrid RAG chunks when user asks a question matching indexed docs
            # (so local LLMs that skip tool-calling still answer accurately with citations).
            if has_workspace_docs and not resolved_mentions and len(raw_user_text.strip()) >= 8 and messages:
                try:
                    from ...artifacts.skills import AssistantKnowledgeStore

                    ws_root = getattr(self, "_artifact_workspace_root", None) or getattr(
                        getattr(self, "_workspace_manager", None), "root_dir", "generated_files"
                    )
                    with AssistantKnowledgeStore(ws_root) as kstore:
                        rag_hits = kstore.search_documents(raw_user_text, limit=3)
                    strong_hits = [h for h in rag_hits if float(h.get("score") or 0.0) >= 0.022]
                    if strong_hits:
                        rag_lines = [
                            f"- [{h.get('citation') or h.get('filename')}]: {h.get('snippet', '')}"
                            for h in strong_hits[:3]
                        ]
                        _append_turn_context(
                            messages,
                            "[Relevant Workspace Knowledge (Hybrid RAG — cite filename if used)]",
                            "\n".join(rag_lines),
                        )
                except Exception as exc:
                    logger.debug(f"Auto Hybrid RAG recall skipped: {exc}")
            tools = None
            tool_mode = None
            llm_supports_native_tools = False

            if (
                (self._use_mcpp and self._tool_manager)
                or self._artifact_generation_enabled
                or self._coding_llm is not None
                or self._automation_llm is not None
                or has_workspace_docs
            ):
                tools = None
                if isinstance(self._llm, ClaudeAsyncLLM):
                    tool_mode = "Claude"
                    tools = list(self._formatted_tools_claude)
                    if has_workspace_docs:
                        tools.extend(get_workspace_lookup_tools_claude())
                    llm_supports_native_tools = True
                elif isinstance(self._llm, OpenAICompatibleAsyncLLM):
                    tool_mode = "OpenAI"
                    tools = list(self._formatted_tools_openai)
                    if has_workspace_docs:
                        tools.extend(get_workspace_lookup_tools_openai())
                    llm_supports_native_tools = True
                else:
                    logger.warning(
                        f"LLM type {type(self._llm)} not explicitly handled for tool mode determination."
                    )

                if llm_supports_native_tools and not tools:
                    logger.warning(
                        f"No tools available/formatted for '{tool_mode}' mode, despite MCP being enabled."
                    )

            try:
                if tool_mode == "Claude":
                    logger.debug(
                        f"Starting Claude tool interaction loop with {len(tools)} tools."
                    )
                    async for output in self._claude_tool_interaction_loop(
                        messages, tools if tools else []
                    ):
                        yield output
                elif tool_mode == "OpenAI":
                    logger.debug(
                        f"Starting OpenAI tool interaction loop with {len(tools)} tools."
                    )
                    async for output in self._openai_tool_interaction_loop(
                        messages, tools if tools else []
                    ):
                        yield output
                else:
                    logger.info("Starting simple chat completion.")
                    token_stream = self._llm.chat_completion(messages, self._system)
                    complete_response = ""
                    async for event in token_stream:
                        text_chunk = ""
                        if isinstance(event, dict) and event.get("type") == "text_delta":
                            text_chunk = event.get("text", "")
                        elif isinstance(event, str):
                            text_chunk = event
                        else:
                            continue
                        if text_chunk:
                            yield text_chunk
                            complete_response += text_chunk
                    if complete_response:
                        self._add_message(complete_response, "assistant")
            finally:
                try:
                    import asyncio

                    asyncio.create_task(_post_turn_learn(raw_user_text, vision_obs_text))
                except RuntimeError:
                    pass

        return chat_with_memory

    async def chat(
        self,
        input_data: BatchInput,
    ) -> AsyncIterator[Union[SentenceOutput, Dict[str, Any]]]:
        """Run chat pipeline."""
        chat_func_decorated = self._chat_function_factory()
        async for output in chat_func_decorated(input_data):
            yield output

    def reset_interrupt(self) -> None:
        """Reset interrupt flag."""
        self._interrupt_handled = False

    def start_group_conversation(
        self, human_name: str, ai_participants: List[str]
    ) -> None:
        """Start a group conversation."""
        if not self._tool_prompts:
            logger.warning("Tool prompts dictionary is not set.")
            return

        other_ais = ", ".join(name for name in ai_participants)
        prompt_name = self._tool_prompts.get("group_conversation_prompt", "")

        if not prompt_name:
            logger.warning("No group conversation prompt name found.")
            return

        try:
            group_context = prompt_loader.load_util(prompt_name).format(
                human_name=human_name, other_ais=other_ais
            )
            self._memory.append({"role": "user", "content": group_context})
        except FileNotFoundError:
            logger.error(f"Group conversation prompt file not found: {prompt_name}")
        except KeyError as e:
            logger.error(f"Missing formatting key in group conversation prompt: {e}")
        except Exception as e:
            logger.error(f"Failed to load group conversation prompt: {e}")
