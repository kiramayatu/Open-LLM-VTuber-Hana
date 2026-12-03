import json
import weakref
from pathlib import Path
from typing import Callable
from loguru import logger
from fastapi import WebSocket

from prompts import prompt_loader
from .live2d_model import Live2dModel
from .asr.asr_interface import ASRInterface
from .tts.tts_interface import TTSInterface
from .vad.vad_interface import VADInterface
from .agent.agents.agent_interface import AgentInterface
from .translate.translate_interface import TranslateInterface

from .mcpp.server_registry import ServerRegistry
from .mcpp.tool_manager import ToolManager
from .mcpp.mcp_client import MCPClient
from .mcpp.tool_executor import ToolExecutor
from .mcpp.tool_adapter import ToolAdapter

from .asr.asr_factory import ASRFactory
from .tts.tts_factory import TTSFactory
from .vad.vad_factory import VADFactory
from .agent.agent_factory import AgentFactory
from .translate.translate_factory import TranslateFactory

from .config_manager.llm_provider import LLMProviderStore
from .config_manager.llm_provider_runtime import (
    load_managed_role_llms,
    managed_store_path,
    resolve_managed_single_llm,
)
from .config_manager.tts_provider import TTSProviderStore
from .config_manager.tts_provider_runtime import (
    managed_tts_store_path,
    persist_active_tts_to_conf,
    resolve_managed_tts,
)

from .config_manager import (
    Config,
    AgentConfig,
    CharacterConfig,
    SystemConfig,
    ASRConfig,
    TTSConfig,
    VADConfig,
    TranslatorConfig,
    read_yaml,
    validate_config,
)


class ServiceContext:
    """Initializes, stores, and updates the asr, tts, and llm instances and other
    configurations for a connected client."""

    def __init__(self):
        self.config: Config = None
        self.system_config: SystemConfig = None
        self.character_config: CharacterConfig = None

        self.live2d_model: Live2dModel = None
        self.asr_engine: ASRInterface = None
        self.tts_engine: TTSInterface = None
        self.agent_engine: AgentInterface = None
        # translate_engine can be none if translation is disabled
        self.vad_engine: VADInterface | None = None
        self.translate_engine: TranslateInterface | None = None

        self.mcp_server_registery: ServerRegistry | None = None
        self.tool_adapter: ToolAdapter | None = None
        self.tool_manager: ToolManager | None = None
        self.mcp_client: MCPClient | None = None
        self.tool_executor: ToolExecutor | None = None

        # the system prompt is a combination of the persona prompt and live2d expression prompt
        self.system_prompt: str = None

        # Store the generated MCP prompt string (if MCP enabled)
        self.mcp_prompt: str = ""

        self.history_uid: str = ""  # Add history_uid field

        self.send_text: Callable = None
        self.client_uid: str = None
        self.vision_llm = None
        self.coding_llm = None
        self.automation_llm = None
        self.role_providers: dict[str, dict] = {}
        self._session_contexts: weakref.WeakSet["ServiceContext"] = weakref.WeakSet()

    def register_session_context(self, session_ctx: "ServiceContext") -> None:
        """Track a cloned WebSocket session context so runtime provider switches propagate live."""
        if session_ctx is not self:
            self._session_contexts.add(session_ctx)
            session_ctx.vision_llm = self.vision_llm
            session_ctx.coding_llm = self.coding_llm
            session_ctx.automation_llm = self.automation_llm
            session_ctx.role_providers = dict(self.role_providers)
            if session_ctx.agent_engine and hasattr(session_ctx.agent_engine, "set_role_llms"):
                session_ctx.agent_engine.set_role_llms(
                    vision_llm=self.vision_llm,
                    coding_llm=self.coding_llm,
                    automation_llm=self.automation_llm,
                )

    def __str__(self):
        return (
            f"ServiceContext:\n"
            f"  System Config: {'Loaded' if self.system_config else 'Not Loaded'}\n"
            f"    Details: {json.dumps(self.system_config.model_dump(), indent=6) if self.system_config else 'None'}\n"
            f"  Live2D Model: {self.live2d_model.model_info if self.live2d_model else 'Not Loaded'}\n"
            f"  ASR Engine: {type(self.asr_engine).__name__ if self.asr_engine else 'Not Loaded'}\n"
            f"    Config: {json.dumps(self.character_config.asr_config.model_dump(), indent=6) if self.character_config.asr_config else 'None'}\n"
            f"  TTS Engine: {type(self.tts_engine).__name__ if self.tts_engine else 'Not Loaded'}\n"
            f"    Config: {json.dumps(self.character_config.tts_config.model_dump(), indent=6) if self.character_config.tts_config else 'None'}\n"
            f"  LLM Engine: {type(self.agent_engine).__name__ if self.agent_engine else 'Not Loaded'}\n"
            f"    Agent Config: {json.dumps(self.character_config.agent_config.model_dump(), indent=6) if self.character_config.agent_config else 'None'}\n"
            f"  VAD Engine: {type(self.vad_engine).__name__ if self.vad_engine else 'Not Loaded'}\n"
            f"    Agent Config: {json.dumps(self.character_config.vad_config.model_dump(), indent=6) if self.character_config.vad_config else 'None'}\n"
            f"  System Prompt: {self.system_prompt or 'Not Set'}\n"
            f"  MCP Enabled: {'Yes' if self.mcp_client else 'No'}"
        )

    # ==== Initializers

    async def _init_mcp_components(self, use_mcpp, enabled_servers, allowed_tools=None):
        """Initializes MCP components based on configuration, dynamically fetching tool info."""
        logger.debug(
            f"Initializing MCP components: use_mcpp={use_mcpp}, enabled_servers={enabled_servers}"
        )

        # Reset MCP components first
        self.mcp_server_registery = None
        self.tool_manager = None
        self.mcp_client = None
        self.tool_executor = None
        self.json_detector = None
        self.mcp_prompt = ""

        if use_mcpp and enabled_servers:
            # 1. Initialize ServerRegistry
            self.mcp_server_registery = ServerRegistry()
            logger.info("ServerRegistry initialized or referenced.")

            # 2. Use ToolAdapter to get the MCP prompt and tools
            if not self.tool_adapter:
                logger.error(
                    "ToolAdapter not initialized before calling _init_mcp_components."
                )
                self.mcp_prompt = "[Error: ToolAdapter not initialized]"
                return  # Exit if ToolAdapter is mandatory and not initialized

            try:
                (
                    mcp_prompt_string,
                    openai_tools,
                    claude_tools,
                ) = await self.tool_adapter.get_tools(enabled_servers, allowed_tools)
                # Store the generated prompt string
                self.mcp_prompt = mcp_prompt_string
                logger.info(
                    f"Dynamically generated MCP prompt string (length: {len(self.mcp_prompt)})."
                )
                logger.info(
                    f"Dynamically formatted tools - OpenAI: {len(openai_tools)}, Claude: {len(claude_tools)}."
                )

                # 3. Initialize ToolManager with the fetched formatted tools

                _, raw_tools_dict = await self.tool_adapter.get_server_and_tool_info(
                    enabled_servers
                )
                self.tool_manager = ToolManager(
                    formatted_tools_openai=openai_tools,
                    formatted_tools_claude=claude_tools,
                    initial_tools_dict=raw_tools_dict,
                )
                logger.info("ToolManager initialized with dynamically fetched tools.")

            except Exception as e:
                logger.error(
                    f"Failed during dynamic MCP tool construction: {e}", exc_info=True
                )
                # Ensure dependent components are not created if construction fails
                self.tool_manager = None
                self.mcp_prompt = "[Error constructing MCP tools/prompt]"

            # 4. Initialize MCPClient
            if self.mcp_server_registery:
                self.mcp_client = MCPClient(
                    self.mcp_server_registery, self.send_text, self.client_uid
                )
                logger.info("MCPClient initialized for this session.")
            else:
                logger.error(
                    "MCP enabled but ServerRegistry not available. MCPClient not created."
                )
                self.mcp_client = None  # Ensure it's None

            # 5. Initialize ToolExecutor
            if self.mcp_client and self.tool_manager:
                self.tool_executor = ToolExecutor(self.mcp_client, self.tool_manager, allowed_tools)
                logger.info("ToolExecutor initialized for this session.")
            else:
                logger.warning(
                    "MCPClient or ToolManager not available. ToolExecutor not created."
                )
                self.tool_executor = None  # Ensure it's None

            logger.info("StreamJSONDetector initialized for this session.")

        elif use_mcpp and not enabled_servers:
            logger.warning(
                "use_mcpp is True, but mcp_enabled_servers list is empty. MCP components not initialized."
            )
        else:
            logger.debug(
                "MCP components not initialized (use_mcpp is False or no enabled servers)."
            )

    @staticmethod
    def _has_enabled_mcp_store_servers(store_path: str | None = None) -> bool:
        """Return True if MCPConfigStore currently has at least one enabled MCP server."""
        try:
            from .config_manager.mcp_store import DEFAULT_MCP_STORE_PATH, MCPConfigStore

            with MCPConfigStore(store_path or DEFAULT_MCP_STORE_PATH) as store:
                return bool(store.get_enabled_servers())
        except Exception as exc:
            logger.debug(f"Could not inspect MCPConfigStore: {exc}")
            return False

    async def close(self):
        """Clean up resources, especially the MCPClient."""
        logger.info("Closing ServiceContext resources...")
        if self.mcp_client:
            logger.info(f"Closing MCPClient for context instance {id(self)}...")
            await self.mcp_client.aclose()
            self.mcp_client = None
        if self.agent_engine and hasattr(self.agent_engine, "close"):
            await self.agent_engine.close()  # Ensure agent resources are also closed
        logger.info("ServiceContext closed.")

    async def load_cache(
        self,
        config: Config,
        system_config: SystemConfig,
        character_config: CharacterConfig,
        live2d_model: Live2dModel,
        asr_engine: ASRInterface,
        tts_engine: TTSInterface,
        vad_engine: VADInterface,
        agent_engine: AgentInterface,
        translate_engine: TranslateInterface | None,
        mcp_server_registery: ServerRegistry | None = None,
        tool_adapter: ToolAdapter | None = None,
        tool_manager: ToolManager | None = None,
        mcp_client: MCPClient | None = None,
        mcp_prompt: str = "",
        send_text: Callable = None,
        client_uid: str = None,
    ) -> None:
        """
        Load the ServiceContext with the reference of the provided instances.
        Pass by reference so no reinitialization will be done.
        """
        if not character_config:
            raise ValueError("character_config cannot be None")
        if not system_config:
            raise ValueError("system_config cannot be None")

        self.config = config
        self.system_config = system_config
        self.character_config = character_config
        self.live2d_model = live2d_model
        self.asr_engine = asr_engine
        self.tts_engine = tts_engine
        self.vad_engine = vad_engine
        self.agent_engine = agent_engine
        self.translate_engine = translate_engine
        # Load potentially shared components by reference
        self.mcp_server_registery = mcp_server_registery
        self.tool_adapter = tool_adapter
        self.send_text = send_text
        self.client_uid = client_uid

        if tool_manager is not None or mcp_client is not None:
            self.tool_manager = tool_manager
            self.mcp_client = mcp_client
            self.mcp_prompt = mcp_prompt
        elif self._has_enabled_mcp_store_servers():
            await self.refresh_mcp_servers()
        else:
            # Initialize session-specific MCP components from conf.yaml fallback
            await self._init_mcp_components(
                self.character_config.agent_config.agent_settings.basic_memory_agent.use_mcpp,
                self.character_config.agent_config.agent_settings.basic_memory_agent.mcp_enabled_servers,
                self.character_config.agent_config.agent_settings.basic_memory_agent.mcp_allowed_tools,
            )

        logger.debug(f"Loaded service context with cache: {character_config}")

    async def load_from_config(self, config: Config) -> None:
        """
        Load the ServiceContext with the config.
        Reinitialize the instances if the config is different.

        Parameters:
        - config (Dict): The configuration dictionary.
        """
        if not self.config:
            self.config = config

        if not self.system_config:
            self.system_config = config.system_config

        if not self.character_config:
            self.character_config = config.character_config

        # update all sub-configs

        # init live2d from character config
        self.init_live2d(config.character_config.live2d_model_name)

        # init asr from character config
        self.init_asr(config.character_config.asr_config)

        # init tts from character config
        self.init_tts(config.character_config.tts_config)

        # init vad from character config
        self.init_vad(config.character_config.vad_config)

        # Initialize shared ToolAdapter if it doesn't exist yet
        if (
            not self.tool_adapter
            and config.character_config.agent_config.agent_settings.basic_memory_agent.use_mcpp
        ):
            if not self.mcp_server_registery:
                logger.info(
                    "Initializing shared ServerRegistry within load_from_config."
                )
                self.mcp_server_registery = ServerRegistry()
            logger.info("Initializing shared ToolAdapter within load_from_config.")
            self.tool_adapter = ToolAdapter(server_registery=self.mcp_server_registery)

        # Initialize MCP Components before initializing Agent
        await self._init_mcp_components(
            config.character_config.agent_config.agent_settings.basic_memory_agent.use_mcpp,
            config.character_config.agent_config.agent_settings.basic_memory_agent.mcp_enabled_servers,
            config.character_config.agent_config.agent_settings.basic_memory_agent.mcp_allowed_tools,
        )

        # init agent from character config
        await self.init_agent(
            config.character_config.agent_config,
            config.character_config.persona_prompt,
        )

        # Hydrate dynamic MCP servers & tools from MCPConfigStore on startup / config switch
        if self._has_enabled_mcp_store_servers():
            await self.refresh_mcp_servers()

        self.init_translate(
            config.character_config.tts_preprocessor_config.translator_config
        )

        # store typed config references
        self.config = config
        self.system_config = config.system_config or self.system_config
        self.character_config = config.character_config

    def init_live2d(self, live2d_model_name: str) -> None:
        logger.info(f"Initializing Live2D: {live2d_model_name}")
        try:
            self.live2d_model = Live2dModel(live2d_model_name)
            self.character_config.live2d_model_name = live2d_model_name
        except Exception as e:
            logger.critical(f"Error initializing Live2D: {e}")
            from .avatar_manager import load_model_dict, persist_active_character_to_conf

            entries = load_model_dict()
            valid_entries = [m for m in entries if isinstance(m, dict) and m.get("name")]
            if valid_entries:
                fallback_name = valid_entries[0]["name"]
                logger.warning(
                    f"Avatar '{live2d_model_name}' unavailable. Falling back to '{fallback_name}'"
                )
                try:
                    self.live2d_model = Live2dModel(fallback_name)
                    self.character_config.live2d_model_name = fallback_name
                    persist_active_character_to_conf(self.character_config)
                except Exception as fallback_err:
                    logger.critical(
                        f"Fallback Live2D initialization also failed: {fallback_err}"
                    )
            else:
                logger.critical("Try to proceed without Live2D...")

    def init_asr(self, asr_config: ASRConfig) -> None:
        if not self.asr_engine or (self.character_config.asr_config != asr_config):
            logger.info(f"Initializing ASR: {asr_config.asr_model}")
            self.asr_engine = ASRFactory.get_asr_system(
                asr_config.asr_model,
                **getattr(asr_config, asr_config.asr_model).model_dump(),
            )
            # saving config should be done after successful initialization
            self.character_config.asr_config = asr_config
        else:
            logger.info("ASR already initialized with the same config.")

    def init_tts(self, tts_config: TTSConfig, *, force: bool = False) -> None:
        engine_type = tts_config.tts_model
        sub_cfg = getattr(tts_config, engine_type.lower(), None)
        engine_kwargs = sub_cfg.model_dump() if sub_cfg is not None else {}
        managed_tts_id = None

        tts_store_file = managed_tts_store_path()
        if tts_store_file.exists():
            tts_store = TTSProviderStore(tts_store_file)
            try:
                engine_type, engine_kwargs, managed_tts_id = resolve_managed_tts(
                    tts_config, tts_store
                )
            finally:
                tts_store.close()

        if (
            force
            or not self.tts_engine
            or (self.character_config.tts_config != tts_config)
            or managed_tts_id is not None
        ):
            if managed_tts_id:
                logger.info(
                    f"Initializing Managed TTS ({managed_tts_id}): {engine_type}"
                )
            else:
                logger.info(f"Initializing TTS: {engine_type}")
            self.tts_engine = TTSFactory.get_tts_engine(
                engine_type,
                **engine_kwargs,
            )
            # saving config should be done after successful initialization
            self.character_config.tts_config = tts_config
        else:
            logger.info("TTS already initialized with the same config.")

    async def refresh_managed_tts_provider(self) -> bool:
        """Rebuild the default TTS engine after a managed TTS provider selection change."""
        if not self.character_config or not self.character_config.tts_config:
            return False
        self.init_tts(self.character_config.tts_config, force=True)
        for session_ctx in list(self._session_contexts):
            session_ctx.tts_engine = self.tts_engine
        tts_store_file = managed_tts_store_path()
        if tts_store_file.exists():
            with TTSProviderStore(tts_store_file) as store:
                active = store.get_active()
                if active is not None:
                    persist_active_tts_to_conf(active)
        return True

    def init_vad(self, vad_config: VADConfig) -> None:
        if vad_config.vad_model is None:
            logger.info("VAD is disabled.")
            self.vad_engine = None
            return

        if not self.vad_engine or (self.character_config.vad_config != vad_config):
            logger.info(f"Initializing VAD: {vad_config.vad_model}")
            self.vad_engine = VADFactory.get_vad_engine(
                vad_config.vad_model,
                **getattr(vad_config, vad_config.vad_model.lower()).model_dump(),
            )
            # saving config should be done after successful initialization
            self.character_config.vad_config = vad_config
        else:
            logger.info("VAD already initialized with the same config.")

    async def init_agent(
        self, agent_config: AgentConfig, persona_prompt: str, *, force: bool = False
    ) -> None:
        """Initialize or update the LLM engine based on agent configuration.

        ``force=True`` is used by the managed-provider API after a provider/model
        change so the default context is rebuilt even when the YAML/character
        configuration itself has not changed.
        """
        logger.info(f"Initializing Agent: {agent_config.conversation_agent_choice}")

        if (
            not force
            and self.agent_engine is not None
            and agent_config == self.character_config.agent_config
            and persona_prompt == self.character_config.persona_prompt
        ):
            logger.debug("Agent already initialized with the same config.")
            return

        system_prompt = await self.construct_system_prompt(persona_prompt)

        # Pass avatar to agent factory
        avatar = self.character_config.avatar or ""  # Get avatar from config

        try:
            # Keep the existing YAML configuration as the default. If the user has
            # explicitly selected a managed provider through the new provider system,
            # translate it into the exact legacy AgentFactory shape at runtime.
            agent_settings = agent_config.agent_settings.model_dump()
            llm_configs = agent_config.llm_configs.model_dump()
            provider_store = None
            managed_provider_id = None
            store_path = managed_store_path()
            if store_path.exists():
                provider_store = LLMProviderStore(store_path)
                try:
                    agent_settings, llm_configs, managed_provider_id = resolve_managed_single_llm(
                        agent_config, provider_store
                    )
                    if managed_provider_id:
                        logger.info(
                            f"Using managed LLM provider: {managed_provider_id}"
                        )
                finally:
                    provider_store.close()

            self.agent_engine = AgentFactory.create_agent(
                conversation_agent_choice=agent_config.conversation_agent_choice,
                agent_settings=agent_settings,
                llm_configs=llm_configs,
                system_prompt=system_prompt,
                live2d_model=self.live2d_model,
                tts_preprocessor_config=self.character_config.tts_preprocessor_config,
                character_avatar=avatar,
                system_config=self.system_config.model_dump(),
                tool_manager=self.tool_manager,
                tool_executor=self.tool_executor,
                mcp_prompt_string=self.mcp_prompt,
            )

            logger.debug(f"Agent choice: {agent_config.conversation_agent_choice}")
            logger.debug(f"System prompt: {system_prompt}")

            # Save the current configuration
            self.character_config.agent_config = agent_config
            self.system_prompt = system_prompt
            self.init_managed_llm_roles()

        except Exception as e:
            logger.error(f"Failed to initialize agent: {e}")
            raise

    def init_managed_llm_roles(self) -> dict[str, dict]:
        """Load specialist LLM instances (vision, coding, automation) from the managed store."""
        self.vision_llm = None
        self.coding_llm = None
        self.automation_llm = None
        self.role_providers = {}

        store_path = managed_store_path()
        if not store_path.exists():
            return self.role_providers

        provider_store = LLMProviderStore(store_path)
        try:
            role_llms, role_meta = load_managed_role_llms(provider_store)
        finally:
            provider_store.close()

        self.vision_llm = role_llms.get("vision")
        self.coding_llm = role_llms.get("coding")
        self.automation_llm = role_llms.get("automation")
        self.role_providers = role_meta
        if self.agent_engine and hasattr(self.agent_engine, "set_role_llms"):
            self.agent_engine.set_role_llms(
                vision_llm=self.vision_llm,
                coding_llm=self.coding_llm,
                automation_llm=self.automation_llm,
            )
        if role_meta:
            summary = ", ".join(
                f"{role}={info.get('name')} ({info.get('model')})"
                for role, info in role_meta.items()
            )
            logger.info(f"Initialized managed LLM roles: {summary}")
        return self.role_providers

    async def refresh_managed_llm_roles(self) -> bool:
        """Reload specialist role LLMs and propagate them live to all active sessions."""
        self.init_managed_llm_roles()
        for session_ctx in list(self._session_contexts):
            session_ctx.vision_llm = self.vision_llm
            session_ctx.coding_llm = self.coding_llm
            session_ctx.automation_llm = self.automation_llm
            session_ctx.role_providers = dict(self.role_providers)
            if session_ctx.agent_engine and hasattr(session_ctx.agent_engine, "set_role_llms"):
                session_ctx.agent_engine.set_role_llms(
                    vision_llm=self.vision_llm,
                    coding_llm=self.coding_llm,
                    automation_llm=self.automation_llm,
                )
        return True

    async def refresh_managed_llm_provider(self) -> bool:
        """Rebuild the default agent after a managed-provider selection change.

        Also updates active WebSocket session contexts so connected clients receive
        the newly selected LLM immediately.
        """
        if not self.character_config or not self.character_config.agent_config:
            return False
        await self.init_agent(
            self.character_config.agent_config,
            self.character_config.persona_prompt,
            force=True,
        )
        for session_ctx in list(self._session_contexts):
            session_ctx.agent_engine = self.agent_engine
            session_ctx.vision_llm = self.vision_llm
            session_ctx.coding_llm = self.coding_llm
            session_ctx.automation_llm = self.automation_llm
            session_ctx.role_providers = dict(self.role_providers)
        return True

    def init_translate(self, translator_config: TranslatorConfig) -> None:
        """Initialize or update the translation engine based on the configuration."""

        if not translator_config.translate_audio:
            logger.debug("Translation is disabled.")
            return

        if (
            not self.translate_engine
            or self.character_config.tts_preprocessor_config.translator_config
            != translator_config
        ):
            logger.info(
                f"Initializing Translator: {translator_config.translate_provider}"
            )
            self.translate_engine = TranslateFactory.get_translator(
                translator_config.translate_provider,
                getattr(
                    translator_config, translator_config.translate_provider
                ).model_dump(),
            )
            self.character_config.tts_preprocessor_config.translator_config = (
                translator_config
            )
        else:
            logger.info("Translation already initialized with the same config.")

    # ==== utils

    async def construct_system_prompt(self, persona_prompt: str) -> str:
        """
        Append character/user identity and tool prompts to persona prompt.

        Parameters:
        - persona_prompt (str): The persona prompt.

        Returns:
        - str: The system prompt with identity context and all tool prompts appended.
        """
        logger.debug(f"constructing persona_prompt: '''{persona_prompt}'''")

        char_name = (
            (self.character_config.character_name or "").strip()
            if self.character_config
            else ""
        )
        human_name = (
            (self.character_config.human_name or "").strip()
            if self.character_config
            else ""
        )
        identity_lines = []
        if char_name:
            identity_lines.append(f"- Your display name / character identity is: {char_name}")
        if human_name:
            identity_lines.append(
                f"- The user's name (how you MUST address and call the user) is: \"{human_name}\". "
                f"Always call and address the user as \"{human_name}\" naturally in conversation, and never ask what their name is."
            )
        if identity_lines:
            persona_prompt = (
                f"{persona_prompt.rstrip()}\n\n"
                f"[Character & User Identity]\n"
                + "\n".join(identity_lines)
                + "\n"
            )

        for prompt_name, prompt_file in self.system_config.tool_prompts.items():
            if (
                prompt_name == "group_conversation_prompt"
                or prompt_name == "proactive_speak_prompt"
            ):
                continue

            prompt_content = prompt_loader.load_util(prompt_file)

            if prompt_name == "live2d_expression_prompt":
                prompt_content = prompt_content.replace(
                    "[<insert_emomap_keys>]", self.live2d_model.emo_str
                )

            if prompt_name == "mcp_prompt":
                continue

            persona_prompt += prompt_content

        # Inject active user-pinned Assistant Skills / Knowledge (bounded budget)
        try:
            from .artifacts.skills import AssistantKnowledgeStore

            with AssistantKnowledgeStore("generated_files") as kstore:
                skills_block, used_chars, _ = kstore.build_active_skills_prompt()
                if skills_block:
                    persona_prompt += skills_block
                    logger.info(
                        f"Injected active Assistant Skills into system prompt ({used_chars} chars)"
                    )
        except Exception as skill_err:
            logger.debug(f"Skipping Assistant Skills injection: {skill_err}")

        logger.debug("\n === System Prompt ===")
        logger.debug(persona_prompt)

        return persona_prompt

    async def refresh_assistant_skills(self) -> bool:
        """Rebuild system prompt with updated Assistant Skills and propagate live to sessions."""
        if not self.character_config:
            return False
        new_system_prompt = await self.construct_system_prompt(
            self.character_config.persona_prompt
        )
        self.system_prompt = new_system_prompt
        if self.agent_engine and hasattr(self.agent_engine, "set_system"):
            self.agent_engine.set_system(new_system_prompt)
        for session_ctx in list(self._session_contexts):
            session_ctx.system_prompt = new_system_prompt
            if session_ctx.agent_engine and hasattr(session_ctx.agent_engine, "set_system"):
                session_ctx.agent_engine.set_system(new_system_prompt)
        return True

    async def refresh_mcp_servers(self, store_path: str | None = None) -> dict:
        """Hot-reload enabled MCP servers & tool allowlists from MCPConfigStore across active sessions."""
        import asyncio
        from .config_manager.mcp_store import DEFAULT_MCP_STORE_PATH, MCPConfigStore

        with MCPConfigStore(store_path or DEFAULT_MCP_STORE_PATH) as store:
            enabled = store.get_enabled_servers()
            allowed_tools = store.get_all_allowed_tools()

        # Clean up previous client connections safely
        old_client = self.mcp_client
        if old_client is not None:
            try:
                await old_client.aclose()
            except Exception as exc:
                logger.debug(f"Error closing previous MCPClient during reload: {exc}")

        if not enabled:
            self.mcp_server_registery = None
            self.tool_adapter = None
            self.tool_manager = None
            self.mcp_client = None
            self.mcp_prompt = ""
            for target_ctx in [self, *list(self._session_contexts)]:
                target_ctx.mcp_server_registery = None
                target_ctx.tool_manager = None
                target_ctx.mcp_client = None
                target_ctx.mcp_prompt = ""
                if target_ctx.agent_engine and hasattr(target_ctx.agent_engine, "set_mcp_tools"):
                    target_ctx.agent_engine.set_mcp_tools(
                        tool_manager=None,
                        mcp_client=None,
                        allowed_tools=[],
                        mcp_prompt_string="",
                    )
            return {"reloaded": True, "enabled_servers": 0, "active_tools": 0}

        runtime_servers = [s.to_runtime_server() for s in enabled]
        registry = ServerRegistry.from_servers(runtime_servers)
        adapter = ToolAdapter(server_registery=registry)
        active_names: list[str] = []
        raw_tools_dict: dict = {}
        openai_tools: list = []
        claude_tools: list = []
        mcp_prompt_parts: list[str] = []

        async def _probe_server(srv):
            if registry.get_server(srv.name) is None:
                return None
            try:
                prompt_part, oai_t, cld_t = await asyncio.wait_for(
                    adapter.get_tools([srv.name], allowed_tools), timeout=8.0
                )
                _, raw_t = await asyncio.wait_for(
                    adapter.get_server_and_tool_info([srv.name]), timeout=8.0
                )
                return (srv.name, prompt_part, oai_t, cld_t, raw_t)
            except Exception as exc:
                logger.warning(f"MCP hot-reload skipped unreachable server '{srv.name}': {exc}")
                return None

        results = await asyncio.gather(
            *[_probe_server(srv) for srv in runtime_servers],
            return_exceptions=False,
        )
        for item in results:
            if not item:
                continue
            srv_name, prompt_part, oai_t, cld_t, raw_t = item
            active_names.append(srv_name)
            if prompt_part:
                mcp_prompt_parts.append(prompt_part)
            openai_tools.extend(oai_t)
            claude_tools.extend(cld_t)
            raw_tools_dict.update(raw_t)

        mcp_prompt = "\n\n".join(mcp_prompt_parts)
        tool_manager = (
            ToolManager(
                formatted_tools_openai=openai_tools,
                formatted_tools_claude=claude_tools,
                initial_tools_dict=raw_tools_dict,
            )
            if active_names
            else None
        )
        mcp_client = (
            MCPClient(registry, send_text=self.send_text, client_uid=self.client_uid)
            if active_names
            else None
        )

        self.mcp_server_registery = registry
        self.tool_adapter = adapter
        self.tool_manager = tool_manager
        self.mcp_client = mcp_client
        self.mcp_prompt = mcp_prompt

        for target_ctx in [self, *list(self._session_contexts)]:
            target_ctx.mcp_server_registery = registry
            target_ctx.tool_adapter = adapter
            target_ctx.tool_manager = tool_manager
            target_ctx.mcp_client = mcp_client
            target_ctx.mcp_prompt = mcp_prompt
            if target_ctx.agent_engine and hasattr(target_ctx.agent_engine, "set_mcp_tools"):
                target_ctx.agent_engine.set_mcp_tools(
                    tool_manager=tool_manager,
                    mcp_client=mcp_client,
                    allowed_tools=allowed_tools,
                    mcp_prompt_string=mcp_prompt,
                )

        return {
            "reloaded": True,
            "enabled_servers": len(active_names),
            "active_tools": len(openai_tools),
        }

    async def handle_config_switch(
        self,
        websocket: WebSocket,
        config_file_name: str,
    ) -> None:
        """
        Handle the configuration switch request.
        Change the configuration to a new config and notify the client.

        Parameters:
        - websocket (WebSocket): The WebSocket connection.
        - config_file_name (str): The name of the configuration file.
        """
        try:
            new_character_config_data = None

            if config_file_name == "conf.yaml":
                # Load base config
                new_character_config_data = read_yaml("conf.yaml").get(
                    "character_config"
                )
            else:
                # Load alternative config and merge with base config
                characters_dir = Path(self.system_config.config_alts_dir).resolve()
                requested_path = Path(config_file_name)
                file_path = (characters_dir / requested_path).resolve()

                # Prevent path traversal and symlink escapes outside config_alts_dir.
                try:
                    file_path.relative_to(characters_dir)
                except ValueError:
                    raise ValueError("Invalid configuration file path")

                if not file_path.is_file() or file_path.suffix.lower() != ".yaml":
                    raise ValueError("Invalid configuration file")

                alt_config_data = read_yaml(str(file_path)).get("character_config") or {}

                # Start with base conf.yaml character_config so switching from a
                # previous character preset does not leak its live2d_model_name
                base_char_data = (
                    read_yaml("conf.yaml").get("character_config")
                    or self.config.character_config.model_dump()
                )
                new_character_config_data = deep_merge(
                    base_char_data, alt_config_data
                )
                # Prevent base conf.yaml's 'mao.png' from leaking onto non-mao characters
                target_model = str(new_character_config_data.get("live2d_model_name") or "")
                if (
                    not alt_config_data.get("avatar")
                    or (
                        alt_config_data.get("avatar") == "mao.png"
                        and not target_model.startswith("mao")
                    )
                ):
                    from .avatar_manager import _find_preview_image

                    candidate_dir = Path("live2d-models") / target_model
                    found_preview = _find_preview_image(candidate_dir, target_model)
                    new_character_config_data["avatar"] = found_preview or ""

            if new_character_config_data:
                new_config = {
                    "system_config": self.system_config.model_dump(),
                    "character_config": new_character_config_data,
                }
                new_config = validate_config(new_config)
                await self.load_from_config(new_config)  # Await the async load
                logger.debug(f"New config: {self}")
                logger.debug(
                    f"New character config: {self.character_config.model_dump()}"
                )

                # Send responses to client
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "set-model-and-conf",
                            "model_info": self.live2d_model.model_info,
                            "conf_name": self.character_config.conf_name,
                            "conf_uid": self.character_config.conf_uid,
                        }
                    )
                )

                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "config-switched",
                            "message": f"Switched to config: {config_file_name}",
                        }
                    )
                )

                logger.info(f"Configuration switched to {config_file_name}")
            else:
                raise ValueError(
                    f"Failed to load configuration from {config_file_name}"
                )

        except Exception as e:
            logger.error(f"Error switching configuration: {e}")
            logger.debug(self)
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "error",
                        "message": f"Error switching configuration: {str(e)}",
                    }
                )
            )
            raise e


def deep_merge(dict1, dict2):
    """
    Recursively merges dict2 into dict1, prioritizing values from dict2.
    """
    result = dict1.copy()
    for key, value in dict2.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result
