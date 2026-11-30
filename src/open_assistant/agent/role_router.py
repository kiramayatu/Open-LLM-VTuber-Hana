"""Specialist LLM delegation tools for Coding and Automation / External Agent roles.

Exposes opt-in native tools to the Main Brain LLM:
- ``delegate_coding_task``: only active when a Coding LLM provider is assigned.
- ``delegate_automation_task``: only active when an Automation / External Agent
  provider (e.g. OpenClaw, Hermes, or OpenAI-compatible automation gateway) is assigned.
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

from loguru import logger

from .stateless_llm.stateless_llm_interface import StatelessLLMInterface

ROLE_ROUTER_TOOL_NAMES = {
    "delegate_coding_task",
    "delegate_automation_task",
}

MAX_ROLE_RESPONSE_CHARS = 12000
MAX_ROLE_INPUT_CHARS = 8000

CODING_SYSTEM_PROMPT = (
    "You are a senior software engineer assisting a VTuber companion. "
    "Provide accurate, concise, well-structured code, debugging steps, or technical explanations. "
    "Focus directly on solving the requested programming task."
)

AUTOMATION_SYSTEM_PROMPT = (
    "You are an automation and task-execution agent assisting a VTuber companion. "
    "Execute or plan the requested automation instruction safely and return a concise, "
    "factual status report of what was done or observed."
)

_CODING_TOOL_OPENAI: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "delegate_coding_task",
        "description": (
            "Delegate a programming, debugging, architecture, or code-generation task "
            "to the dedicated Coding Specialist LLM and return its technical result."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Clear description of the coding or debugging task.",
                },
                "context": {
                    "type": "string",
                    "description": "Optional relevant code snippet, error log, or constraints.",
                },
            },
            "required": ["task"],
        },
    },
}

_AUTOMATION_TOOL_OPENAI: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "delegate_automation_task",
        "description": (
            "Delegate an automation workflow or external agent instruction (e.g. OpenClaw, "
            "Hermes, or automation gateway) to the configured Automation role and return the result."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "instruction": {
                    "type": "string",
                    "description": "Actionable automation instruction for the external agent.",
                },
                "context": {
                    "type": "string",
                    "description": "Optional extra context or parameters for the automation task.",
                },
            },
            "required": ["instruction"],
        },
    },
}

_CODING_TOOL_CLAUDE: Dict[str, Any] = {
    "name": "delegate_coding_task",
    "description": _CODING_TOOL_OPENAI["function"]["description"],
    "input_schema": _CODING_TOOL_OPENAI["function"]["parameters"],
}

_AUTOMATION_TOOL_CLAUDE: Dict[str, Any] = {
    "name": "delegate_automation_task",
    "description": _AUTOMATION_TOOL_OPENAI["function"]["description"],
    "input_schema": _AUTOMATION_TOOL_OPENAI["function"]["parameters"],
}


def get_role_tools_openai(
    *, has_coding: bool, has_automation: bool
) -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = []
    if has_coding:
        tools.append(_CODING_TOOL_OPENAI)
    if has_automation:
        tools.append(_AUTOMATION_TOOL_OPENAI)
    return tools


def get_role_tools_claude(
    *, has_coding: bool, has_automation: bool
) -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = []
    if has_coding:
        tools.append(_CODING_TOOL_CLAUDE)
    if has_automation:
        tools.append(_AUTOMATION_TOOL_CLAUDE)
    return tools


async def _run_specialist_llm(
    llm: StatelessLLMInterface,
    *,
    system_prompt: str,
    user_prompt: str,
    role_label: str,
    timeout_seconds: float = 45.0,
) -> tuple[bool, str]:
    """Execute a bounded completion against a specialist LLM role."""
    messages = [{"role": "user", "content": user_prompt[:MAX_ROLE_INPUT_CHARS]}]

    async def _consume() -> tuple[str, Optional[str]]:
        chunks: list[str] = []
        total_len = 0
        stream_error: Optional[str] = None
        async for event in llm.chat_completion(messages, system=system_prompt):
            if isinstance(event, dict):
                ev_type = event.get("type")
                if ev_type == "error":
                    stream_error = str(
                        event.get("message") or f"{role_label} provider returned an error."
                    )
                    break
                if ev_type == "text_delta":
                    text = event.get("text", "")
                    if text:
                        chunks.append(text)
                        total_len += len(text)
            elif isinstance(event, str):
                chunks.append(event)
                total_len += len(event)
            if total_len >= MAX_ROLE_RESPONSE_CHARS:
                break
        return "".join(chunks)[:MAX_ROLE_RESPONSE_CHARS].strip(), stream_error

    try:
        output, stream_error = await asyncio.wait_for(
            _consume(), timeout=timeout_seconds
        )
    except asyncio.TimeoutError:
        logger.warning(f"{role_label} role timed out after {timeout_seconds:.1f}s")
        return True, f"{role_label} request timed out after {int(timeout_seconds)}s."
    except Exception:
        logger.warning(f"{role_label} role request failed")
        return True, f"{role_label} provider request failed."

    if stream_error:
        return True, f"{role_label} provider returned an error."
    if not output:
        return True, f"{role_label} provider returned an empty response."
    return False, output


class RoleRouterService:
    """Executes opt-in Coding and Automation delegations via assigned role LLMs."""

    def __init__(
        self,
        *,
        coding_llm: Optional[StatelessLLMInterface] = None,
        automation_llm: Optional[StatelessLLMInterface] = None,
        timeout_seconds: float = 45.0,
    ) -> None:
        self.coding_llm = coding_llm
        self.automation_llm = automation_llm
        self.timeout_seconds = timeout_seconds

    async def run_coding_task(self, task: str, context: str = "") -> tuple[bool, str]:
        if self.coding_llm is None:
            return (
                True,
                "Coding Specialist role is not configured. Assign a Coding provider in Settings -> LLM Providers.",
            )
        clean_task = str(task or "").strip()
        if not clean_task:
            return True, "Missing required 'task' parameter for delegate_coding_task."
        clean_ctx = str(context or "").strip()
        prompt = f"Task:\n{clean_task}"
        if clean_ctx:
            prompt += f"\n\nContext:\n{clean_ctx}"
        return await _run_specialist_llm(
            self.coding_llm,
            system_prompt=CODING_SYSTEM_PROMPT,
            user_prompt=prompt,
            role_label="Coding Specialist",
            timeout_seconds=self.timeout_seconds,
        )

    async def run_automation_task(
        self, instruction: str, context: str = ""
    ) -> tuple[bool, str]:
        if self.automation_llm is None:
            return (
                True,
                "Automation / External Agent role is not configured. Assign an Automation provider in Settings -> LLM Providers.",
            )
        clean_inst = str(instruction or "").strip()
        if not clean_inst:
            return (
                True,
                "Missing required 'instruction' parameter for delegate_automation_task.",
            )
        clean_ctx = str(context or "").strip()
        prompt = f"Instruction:\n{clean_inst}"
        if clean_ctx:
            prompt += f"\n\nContext:\n{clean_ctx}"
        return await _run_specialist_llm(
            self.automation_llm,
            system_prompt=AUTOMATION_SYSTEM_PROMPT,
            user_prompt=prompt,
            role_label="Automation Agent",
            timeout_seconds=self.timeout_seconds,
        )

