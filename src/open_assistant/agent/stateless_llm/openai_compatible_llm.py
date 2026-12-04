"""Description: This file contains the implementation of the `AsyncLLM` class.
This class is responsible for handling asynchronous interaction with OpenAI API compatible
endpoints for language generation.
"""

import base64
import io
import os
from typing import AsyncIterator, List, Dict, Any
from openai import (
    AsyncStream,
    AsyncOpenAI,
    APIError,
    APIConnectionError,
    RateLimitError,
    NotGiven,
    NOT_GIVEN,
)
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall
from loguru import logger

from .stateless_llm_interface import StatelessLLMInterface
from ...mcpp.types import ToolCallObject


def _is_local_endpoint(base_url: str) -> bool:
    lower = (base_url or "").lower()
    return any(h in lower for h in ("127.0.0.1", "localhost", "[::1]", "0.0.0.0"))


def _shrink_data_url(url: str, max_edge: int) -> str:
    """Downscale an inline base64 data URL image if either dimension exceeds max_edge."""
    if not isinstance(url, str) or not url.startswith("data:image/") or ";base64," not in url:
        return url
    try:
        from PIL import Image

        _, b64_part = url.split(";base64,", 1)
        raw = base64.b64decode(b64_part)
        with Image.open(io.BytesIO(raw)) as img:
            w, h = img.size
            if max(w, h) <= max_edge and url.startswith("data:image/jpeg;"):
                return url
            if max(w, h) > max_edge:
                scale = max_edge / float(max(w, h))
                nw = max(28, int(round(w * scale)))
                nh = max(28, int(round(h * scale)))
                img = img.resize((nw, nh), Image.LANCZOS)
            rgb = img.convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=82, optimize=True)
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        return url


def _shrink_message_images(
    messages: List[Dict[str, Any]], max_edge: int
) -> List[Dict[str, Any]]:
    """Return a shallow copy of messages with inline base64 images downscaled to <= max_edge."""
    updated: List[Dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            updated.append(msg)
            continue
        new_parts = []
        changed = False
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                img_obj = part.get("image_url")
                if isinstance(img_obj, dict) and isinstance(img_obj.get("url"), str):
                    shrunk = _shrink_data_url(img_obj["url"], max_edge)
                    if shrunk != img_obj["url"]:
                        changed = True
                        new_parts.append(
                            {**part, "image_url": {**img_obj, "url": shrunk}}
                        )
                        continue
            new_parts.append(part)
        updated.append({**msg, "content": new_parts} if changed else msg)
    return updated


class AsyncLLM(StatelessLLMInterface):
    def __init__(
        self,
        model: str,
        base_url: str,
        llm_api_key: str = "z",
        organization_id: str = "z",
        project_id: str = "z",
        temperature: float = 1.0,
    ):
        """
        Initializes an instance of the `AsyncLLM` class.

        Parameters:
        - model (str): The model to be used for language generation.
        - base_url (str): The base URL for the OpenAI API.
        - organization_id (str, optional): The organization ID for the OpenAI API. Defaults to "z".
        - project_id (str, optional): The project ID for the OpenAI API. Defaults to "z".
        - llm_api_key (str, optional): The API key for the OpenAI API. Defaults to "z".
        - temperature (float, optional): What sampling temperature to use, between 0 and 2. Defaults to 1.0.
        """
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.client = AsyncOpenAI(
            base_url=base_url,
            organization=organization_id,
            project=project_id,
            api_key=llm_api_key,
        )
        self.support_tools = True

        logger.info(
            f"Initialized AsyncLLM with the parameters: {self.base_url}, {self.model}"
        )

    async def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        system: str = None,
        tools: List[Dict[str, Any]] | NotGiven = NOT_GIVEN,
        tool_choice: Any = NOT_GIVEN,
    ) -> AsyncIterator[str | List[ChoiceDeltaToolCall]]:
        """
        Generates a chat completion using the OpenAI API asynchronously.

        Parameters:
        - messages (List[Dict[str, Any]]): The list of messages to send to the API.
        - system (str, optional): System prompt to use for this completion.
        - tools (List[Dict[str, str]], optional): List of tools to use for this completion.

        Yields:
        - str: The content of each chunk from the API response.
        - List[ChoiceDeltaToolCall]: The tool calls detected in the response.

        Raises:
        - APIConnectionError: When the server cannot be reached
        - RateLimitError: When a 429 status code is received
        - APIError: For other API-related errors
        """
        stream = None
        # Tool call related state variables
        accumulated_tool_calls = {}
        in_tool_call = False

        try:
            # If system prompt is provided, add it to the messages
            messages_with_system = messages
            if system:
                messages_with_system = [
                    {"role": "system", "content": system},
                    *messages,
                ]
            if _is_local_endpoint(self.base_url):
                local_max_edge = int(os.getenv("OLV_LOCAL_VISION_MAX_EDGE", "1024"))
                messages_with_system = _shrink_message_images(
                    messages_with_system, max_edge=local_max_edge
                )
            logger.debug(f"Messages count: {len(messages_with_system)}")

            available_tools = (
                tools
                if (self.support_tools and tools and tools is not NOT_GIVEN)
                else NOT_GIVEN
            )
            effective_tool_choice = (
                tool_choice
                if (self.support_tools and available_tools is not NOT_GIVEN)
                else NOT_GIVEN
            )

            create_kwargs: Dict[str, Any] = {
                "messages": messages_with_system,
                "model": self.model,
                "stream": True,
                "temperature": self.temperature,
                "tools": available_tools,
            }
            if effective_tool_choice is not NOT_GIVEN:
                create_kwargs["tool_choice"] = effective_tool_choice

            try:
                stream: AsyncStream[
                    ChatCompletionChunk
                ] = await self.client.chat.completions.create(**create_kwargs)
            except APIError as tc_err:
                tc_err_str = str(tc_err).lower()
                if "tool_choice" in create_kwargs and "does not support tools" not in tc_err_str:
                    logger.warning(
                        f"Provider rejected tool_choice={effective_tool_choice} ({tc_err}); retrying without tool_choice."
                    )
                    create_kwargs.pop("tool_choice", None)
                    stream = await self.client.chat.completions.create(**create_kwargs)
                elif (
                    "exceed_context_size_error" in tc_err_str
                    or "exceeds the available context size" in tc_err_str
                    or "maximum context length" in tc_err_str
                ):
                    sys_msgs = [m for m in messages_with_system if m.get("role") == "system"]
                    non_sys = [m for m in messages_with_system if m.get("role") != "system"]
                    trimmed = sys_msgs + non_sys[-4:]
                    if len(trimmed) >= len(messages_with_system) and len(non_sys) > 1:
                        trimmed = sys_msgs + non_sys[-1:]
                    trimmed = _shrink_message_images(trimmed, max_edge=768)
                    logger.warning(
                        f"Prompt exceeded context window ({self.model}); downscaled images to 768px and trimmed history from {len(messages_with_system)} to {len(trimmed)} messages, retrying."
                    )
                    create_kwargs["messages"] = trimmed
                    try:
                        stream = await self.client.chat.completions.create(**create_kwargs)
                    except APIError:
                        # Final fallback: system prompt + current user message with 512px images
                        minimal = _shrink_message_images(sys_msgs + non_sys[-1:], max_edge=512)
                        create_kwargs["messages"] = minimal
                        stream = await self.client.chat.completions.create(**create_kwargs)
                else:
                    raise
            logger.debug(
                f"Tool Support: {self.support_tools}, Tool Choice: {effective_tool_choice}, Available tools: {available_tools}"
            )

            async for chunk in stream:
                # Guard against chunks with missing choices field (e.g., from OpenWebUI)
                if not chunk.choices:
                    continue

                if self.support_tools:
                    has_tool_calls = (
                        hasattr(chunk.choices[0].delta, "tool_calls")
                        and chunk.choices[0].delta.tool_calls
                    )

                    if has_tool_calls:
                        logger.debug(
                            f"Tool calls detected in chunk: {chunk.choices[0].delta.tool_calls}"
                        )
                        in_tool_call = True
                        # Process tool calls in the current chunk
                        for tool_call in chunk.choices[0].delta.tool_calls:
                            index = (
                                tool_call.index if hasattr(tool_call, "index") else 0
                            )

                            # Initialize tool call for this index if needed
                            if index not in accumulated_tool_calls:
                                accumulated_tool_calls[index] = {
                                    "index": index,
                                    "id": getattr(tool_call, "id", None),
                                    "type": getattr(tool_call, "type", None),
                                    "function": {"name": "", "arguments": ""},
                                }

                            # Update tool call information
                            if hasattr(tool_call, "id") and tool_call.id:
                                accumulated_tool_calls[index]["id"] = tool_call.id
                            if hasattr(tool_call, "type") and tool_call.type:
                                accumulated_tool_calls[index]["type"] = tool_call.type

                            # Update function information
                            if hasattr(tool_call, "function"):
                                if (
                                    hasattr(tool_call.function, "name")
                                    and tool_call.function.name
                                ):
                                    accumulated_tool_calls[index]["function"][
                                        "name"
                                    ] = tool_call.function.name
                                if (
                                    hasattr(tool_call.function, "arguments")
                                    and tool_call.function.arguments
                                ):
                                    accumulated_tool_calls[index]["function"][
                                        "arguments"
                                    ] += tool_call.function.arguments

                        continue

                    # If we were in a tool call but now we're not, yield the tool call result
                    elif in_tool_call and not has_tool_calls:
                        in_tool_call = False
                        # Convert accumulated tool calls to the required format and output
                        logger.info(f"Complete tool calls: {accumulated_tool_calls}")

                        # Use the from_dict method to create a ToolCallObject instance from a dictionary
                        complete_tool_calls = [
                            ToolCallObject.from_dict(tool_data)
                            for tool_data in accumulated_tool_calls.values()
                        ]

                        yield complete_tool_calls
                        accumulated_tool_calls = {}  # Reset for potential future tool calls

                # Process regular content chunks
                if len(chunk.choices) == 0:
                    logger.info("Empty chunk received")
                    continue
                elif chunk.choices[0].delta.content is None:
                    chunk.choices[0].delta.content = ""
                yield chunk.choices[0].delta.content

            # If stream ends while still in a tool call, make sure to yield the tool call
            if in_tool_call and accumulated_tool_calls:
                logger.info(f"Final tool call at stream end: {accumulated_tool_calls}")

                # Create a ToolCallObject instance from a dictionary using the from_dict method.
                complete_tool_calls = [
                    ToolCallObject.from_dict(tool_data)
                    for tool_data in accumulated_tool_calls.values()
                ]

                yield complete_tool_calls

        except APIConnectionError as e:
            logger.error(
                f"Error calling the chat endpoint: Connection error. Failed to connect to the LLM API. \nCheck the configurations and the reachability of the LLM backend. \nSee the logs for details. \nTroubleshooting with documentation: https://open-assistant.github.io/docs/faq#%E9%81%87%E5%88%B0-error-calling-the-chat-endpoint-%E9%94%99%E8%AF%AF%E6%80%8E%E4%B9%88%E5%8A%9E \n{e.__cause__}"
            )
            yield "Error calling the chat endpoint: Connection error. Failed to connect to the LLM API. Check the configurations and the reachability of the LLM backend. See the logs for details. Troubleshooting with documentation: [https://open-assistant.github.io/docs/faq#%E9%81%87%E5%88%B0-error-calling-the-chat-endpoint-%E9%94%99%E8%AF%AF%E6%80%8E%E4%B9%88%E5%8A%9E]"

        except RateLimitError as e:
            logger.error(
                f"Error calling the chat endpoint: Rate limit exceeded: {e.response}"
            )
            yield "Error calling the chat endpoint: Rate limit exceeded. Please try again later. See the logs for details."

        except APIError as e:
            err_str = str(e)
            if "does not support tools" in err_str:
                self.support_tools = False
                logger.warning(
                    f"{self.model} does not support tools. Disabling tool support."
                )
                yield "__API_NOT_SUPPORT_TOOLS__"
                return
            if (
                "does not support multimodal" in err_str.lower()
                or "multimodal data provided" in err_str.lower()
            ):
                logger.error(f"LLM API multimodal unsupported error: {e}")
                yield "This model does not support images/vision. Please assign a Vision provider in Assistant Studio Settings -> LLM Providers, or switch to a multimodal model."
                return
            logger.error(f"LLM API: Error occurred: {e}")
            logger.info(f"Base URL: {self.base_url}")
            logger.info(f"Model: {self.model}")
            logger.info(f"Messages count: {len(messages)}")
            logger.info(f"temperature: {self.temperature}")
            yield "Error calling the chat endpoint: Error occurred while generating response. See the logs for details."

        finally:
            # make sure the stream is properly closed
            # so when interrupted, no more tokens will being generated.
            if stream:
                logger.debug("Chat completion finished.")
                await stream.close()
                logger.debug("Stream closed.")
