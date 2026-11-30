import asyncio
import json
import os
import re
import uuid
from datetime import datetime
from typing import List, Optional, Dict
from loguru import logger

from ..agent.output_types import DisplayText, Actions
from ..live2d_model import Live2dModel
from ..tts.tts_interface import TTSInterface
from ..utils.stream_audio import prepare_audio_payload
from .types import WebSocketSend

# Separate casual chat / storytelling from structured documents, code, and reports:
# - Plain conversational prose & storytelling speak in full (up to a generous safety ceiling).
# - Structured documents (headings, bullet/numbered lists, tables, code blocks) speak the
#   brief intro + a language-matched voice cue and stream the rest silently to chat.
DEFAULT_TTS_MAX_CHARS_PER_TURN = int(os.getenv("OLV_TTS_MAX_CHARS_PER_TURN", "2400"))
DEFAULT_TTS_MAX_SENTENCES_PER_TURN = int(os.getenv("OLV_TTS_MAX_SENTENCES_PER_TURN", "0"))
DEFAULT_TTS_CAP_ON_MARKDOWN = os.getenv("OLV_TTS_CAP_ON_MARKDOWN", "true").lower() not in {
    "0",
    "false",
    "no",
    "off",
}
_STRUCTURED_DOC_RE = re.compile(
    r"(?:^|\n)\s*(?:#{1,4}\s+|-{3,}|```|\|.+\||\d+\.\s+(?:\*\*|[A-Z])|[-*•]\s+(?:\*\*|\S.{8,}))"
)
_LONG_RESPONSE_VOICE_CUE = "I've put the full details in the chat for you to read."
_LONG_RESPONSE_VOICE_CUE_JA = "詳しい内容はチャットにまとめました。"
_LONG_RESPONSE_VOICE_CUE_KO = "자세한 내용은 채팅에 정리해 두었어요."
_LONG_RESPONSE_VOICE_CUE_ZH = "详细内容我已经整理在聊天里了。"
_JA_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_KO_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
_CJK_HAN_RE = re.compile(r"[\u4e00-\u9fff]")


def _select_voice_cue(sample_text: str) -> str:
    """Return a brief voice cue matching the TTS language so Japanese/CJK TTS never gets raw English."""
    if _JA_KANA_RE.search(sample_text):
        return _LONG_RESPONSE_VOICE_CUE_JA
    if _KO_HANGUL_RE.search(sample_text):
        return _LONG_RESPONSE_VOICE_CUE_KO
    if _CJK_HAN_RE.search(sample_text):
        return _LONG_RESPONSE_VOICE_CUE_ZH
    return _LONG_RESPONSE_VOICE_CUE


class TTSTaskManager:
    """Manages TTS tasks and ensures ordered delivery to frontend while allowing parallel TTS generation"""

    def __init__(
        self,
        *,
        max_tts_chars: Optional[int] = None,
        max_tts_sentences: Optional[int] = None,
        cap_on_structured_markdown: Optional[bool] = None,
    ) -> None:
        self.task_list: List[asyncio.Task] = []
        self._lock = asyncio.Lock()
        # Queue to store ordered payloads
        self._payload_queue: asyncio.Queue[Dict] = asyncio.Queue()
        # Task to handle sending payloads in order
        self._sender_task: Optional[asyncio.Task] = None
        # Counter for maintaining order
        self._sequence_counter = 0
        self._next_sequence_to_send = 0
        # Smart long-response TTS budgeting (keeps full text in chat without rambling out loud)
        self._max_tts_chars = (
            DEFAULT_TTS_MAX_CHARS_PER_TURN if max_tts_chars is None else int(max_tts_chars)
        )
        self._max_tts_sentences = (
            DEFAULT_TTS_MAX_SENTENCES_PER_TURN
            if max_tts_sentences is None
            else int(max_tts_sentences)
        )
        self._cap_on_structured_markdown = (
            DEFAULT_TTS_CAP_ON_MARKDOWN
            if cap_on_structured_markdown is None
            else bool(cap_on_structured_markdown)
        )
        self._spoken_chars = 0
        self._spoken_sentences = 0
        self._tts_capped = False
        self._spoken_sample = ""

    @property
    def is_tts_capped(self) -> bool:
        return self._tts_capped

    def _apply_tts_budget(self, tts_text: str, display_text: DisplayText) -> str:
        """Speak chat & stories in full, but cap TTS on structured docs/lists/code."""
        clean_tts = (tts_text or "").strip()
        if not clean_tts:
            return ""
        if self._max_tts_chars <= 0 and self._max_tts_sentences <= 0 and not self._cap_on_structured_markdown:
            return clean_tts
        if self._tts_capped:
            return ""

        raw_display = getattr(display_text, "text", "") or ""
        hit_markdown_body = (
            self._cap_on_structured_markdown
            and self._spoken_sentences >= 1
            and bool(_STRUCTURED_DOC_RE.search(raw_display))
        )
        exceeds_chars = (
            self._max_tts_chars > 0
            and self._spoken_sentences >= 1
            and (self._spoken_chars + len(clean_tts)) > self._max_tts_chars
        )
        exceeds_sentences = (
            self._max_tts_sentences > 0
            and self._spoken_sentences >= self._max_tts_sentences
        )

        if hit_markdown_body or exceeds_chars or exceeds_sentences:
            self._tts_capped = True
            cue = _select_voice_cue(f"{self._spoken_sample} {clean_tts}")
            logger.info(
                f"TTS turn budget reached ({self._spoken_sentences} sentences, "
                f"{self._spoken_chars} chars, structured={hit_markdown_body}); "
                f"speaking brief cue and streaming remaining text silently."
            )
            return cue

        self._spoken_chars += len(clean_tts)
        self._spoken_sentences += 1
        if len(self._spoken_sample) < 120:
            self._spoken_sample = f"{self._spoken_sample} {clean_tts}".strip()
        return clean_tts

    async def speak(
        self,
        tts_text: str,
        display_text: DisplayText,
        actions: Optional[Actions],
        live2d_model: Live2dModel,
        tts_engine: TTSInterface,
        websocket_send: WebSocketSend,
    ) -> None:
        """
        Queue a TTS task while maintaining order of delivery.

        Args:
            tts_text: Text to synthesize
            display_text: Text to display in UI
            actions: Live2D model actions
            live2d_model: Live2D model instance
            tts_engine: TTS engine instance
            websocket_send: WebSocket send function
        """
        tts_text = self._apply_tts_budget(tts_text, display_text)
        if len(re.sub(r'[\s.,!?，。！？\'"』」）】\s]+', "", tts_text)) == 0:
            logger.debug("Empty TTS text, sending silent display payload")
            # Get current sequence number for silent payload
            current_sequence = self._sequence_counter
            self._sequence_counter += 1

            # Start sender task if not running
            if not self._sender_task or self._sender_task.done():
                self._sender_task = asyncio.create_task(
                    self._process_payload_queue(websocket_send)
                )

            await self._send_silent_payload(display_text, actions, current_sequence)
            return

        logger.debug(
            f"🏃Queuing TTS task for: '''{tts_text}''' (by {display_text.name})"
        )

        # Get current sequence number
        current_sequence = self._sequence_counter
        self._sequence_counter += 1

        # Start sender task if not running
        if not self._sender_task or self._sender_task.done():
            self._sender_task = asyncio.create_task(
                self._process_payload_queue(websocket_send)
            )

        # Create and queue the TTS task
        task = asyncio.create_task(
            self._process_tts(
                tts_text=tts_text,
                display_text=display_text,
                actions=actions,
                live2d_model=live2d_model,
                tts_engine=tts_engine,
                sequence_number=current_sequence,
            )
        )
        self.task_list.append(task)

    async def _process_payload_queue(self, websocket_send: WebSocketSend) -> None:
        """
        Process and send payloads in correct order.
        Runs continuously until all payloads are processed.
        """
        buffered_payloads: Dict[int, Dict] = {}

        while True:
            try:
                # Get payload from queue
                payload, sequence_number = await self._payload_queue.get()
                buffered_payloads[sequence_number] = payload

                # Send payloads in order
                while self._next_sequence_to_send in buffered_payloads:
                    next_payload = buffered_payloads.pop(self._next_sequence_to_send)
                    await websocket_send(json.dumps(next_payload))
                    self._next_sequence_to_send += 1

                self._payload_queue.task_done()

            except asyncio.CancelledError:
                break

    async def _send_silent_payload(
        self,
        display_text: DisplayText,
        actions: Optional[Actions],
        sequence_number: int,
    ) -> None:
        """Queue a silent audio payload"""
        audio_payload = prepare_audio_payload(
            audio_path=None,
            display_text=display_text,
            actions=actions,
        )
        await self._payload_queue.put((audio_payload, sequence_number))

    async def _process_tts(
        self,
        tts_text: str,
        display_text: DisplayText,
        actions: Optional[Actions],
        live2d_model: Live2dModel,
        tts_engine: TTSInterface,
        sequence_number: int,
    ) -> None:
        """Process TTS generation and queue the result for ordered delivery"""
        audio_file_path = None
        try:
            audio_file_path = await self._generate_audio(tts_engine, tts_text)
            payload = prepare_audio_payload(
                audio_path=audio_file_path,
                display_text=display_text,
                actions=actions,
            )
            # Queue the payload with its sequence number
            await self._payload_queue.put((payload, sequence_number))

        except Exception as e:
            logger.error(f"Error preparing audio payload: {e}")
            # Queue silent payload for error case
            payload = prepare_audio_payload(
                audio_path=None,
                display_text=display_text,
                actions=actions,
            )
            await self._payload_queue.put((payload, sequence_number))

        finally:
            if audio_file_path:
                tts_engine.remove_file(audio_file_path)
                logger.debug("Audio cache file cleaned.")

    async def _generate_audio(self, tts_engine: TTSInterface, text: str) -> str:
        """Generate audio file from text"""
        logger.debug(f"🏃Generating audio for '''{text}'''...")
        return await tts_engine.async_generate_audio(
            text=text,
            file_name_no_ext=f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:8]}",
        )

    def clear(self) -> None:
        """Clear all pending tasks and reset state"""
        self.task_list.clear()
        if self._sender_task:
            self._sender_task.cancel()
        self._sequence_counter = 0
        self._next_sequence_to_send = 0
        self._spoken_chars = 0
        self._spoken_sentences = 0
        self._tts_capped = False
        # Create a new queue to clear any pending items
        self._payload_queue = asyncio.Queue()
