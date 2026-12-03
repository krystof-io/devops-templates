# Local conversation engine for the AVTR-1 streamer.
#
# Not upstream code. Copied into src/avaturn_live_streamer/conversation_engines/
# at image build.
#
# One turn:
#   microphone audio (UserSpeechReceived, 20 ms pieces)
#     -> loudness-based end-of-speech detection
#     -> speech-to-text   (OpenAI-style /v1/audio/transcriptions, WAV)
#     -> LLM              (OpenAI-style /v1/chat/completions, streamed)
#     -> text-to-speech   (one request per sentence, raw PCM streamed back)
#     -> SegmentGenerationStarted / SegmentChunkGenerated / SegmentGenerationCompleted
#        on the event bus, exactly as the OpenAI Realtime engine publishes audio.
#
# Talking while she is speaking (barge-in) cancels the reply in progress and
# discards her queued speech. Typed input still works through POST /say:
# mode "say" speaks the text verbatim, mode "ask" sends it to the LLM as if spoken.
#
# Two modes, chosen per deployment with KIO_ENGINE:
#   "conversation"  everything above (the test page).
#   "text-in"       no speech-to-text and no LLM here: another program supplies
#                   the words. The Hermes HUD sends Hermes' reply text to
#                   WS /speak-stream as it arrives; this engine cleans it for
#                   speech (kio_speech_text), speaks it sentence by sentence and
#                   reports when speech starts and ends. The microphone still
#                   reaches the renderer as the listen track (the streamer does
#                   that itself), so the avatar reacts while the user talks.
#                   With KIO_EARS=1 it also HEARS (hands-free): the same
#                   end-of-speech detection and speech-to-text as above, but
#                   the words go to the client over WS /control instead of to
#                   an LLM, and only while the client has said "listen".
# /speak-stream works in both modes.
#
# WS /control (one per session, both directions) carries what needs speed or an
# answer. Out: {"type": "hello", "ears", "listening"}, {"type": "listening", "on"},
# {"type": "hearing", "on"} as speech starts and stops, {"type": "heard", "text"}
# with what was said, {"type": "unheard"} when it came to nothing,
# {"type": "interrupted"} when speech over her voice stopped her, {"type": "end"}
# when the session is over. In: {"listen": true|false}.
#
# Two things sit between "a sentence is ready" and the voice, in both modes:
#   emotion tags  a separate small LLM call picks a mood per sentence, and the
#                 Deployment's table turns it into direction for the TTS model
#                 (kio_speech_tags.py). Per pod KIO_TAGS, per avatar "tags.on".
#   fillers       a short line of the avatar's own while the agent works and she
#                 is silent (kio_fillers.py). Per avatar "filler.on".
#
# Everything tunable is an environment variable set in the Deployment, so the
# usual adjustments need a pod restart, not an image rebuild. There are no
# defaults in this file: see kio_required_env.py.

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import time
import uuid
import wave
from asyncio import TaskGroup
from collections import deque
from typing import Literal

import httpx
import numpy as np
from pydantic import BaseModel

from avaturn_live_streamer import constant
from avaturn_live_streamer.clocks import StreamClocks
from avaturn_live_streamer.core.logs import get_logger
from avaturn_live_streamer.event_bus import EventBus
from avaturn_live_streamer.events import (
    DiscardAvatarSpeechBuffer,
    SegmentChunkGenerated,
    SegmentGenerationCompleted,
    SegmentGenerationStarted,
    SegmentPlaybackCancelled,
    SegmentPlaybackCompleted,
    SegmentPlaybackInterrupted,
    SegmentPlaybackStarted,
    Shutdown,
    UserSpeechReceived,
)
from avaturn_live_streamer.speech.speech_buffer import SpeechBuffer

import kio_avatar_mode as _mode  # what the agent is doing, for the avatar's pose
import kio_fillers as _fillers  # when to say a filler, and which line
import kio_speech_tags as _tags  # a mood per sentence, rendered for the TTS model in use
import kio_stats as _stats  # numbers about the session, the voice and the tagger, for GET /stats
import kio_avatar_settings as _settings  # per-avatar tuning, shared with the renderer
import kio_required_env as _required  # every setting comes from Kubernetes; no defaults in the image
from kio_speech_text import SpeechText, split_sentences as _split_sentences

_LOGGER = get_logger()


# No defaults live here: every value below comes from the environment, and the
# streamer refuses to start (kio_required_env.check) if Kubernetes did not pass
# one. The readers return an empty/zero placeholder for a missing value only so
# this module can still be imported by the image build's import test.
_cfg = _required.text
_num = _required.number

# "conversation" or "text-in" (see the header). In text-in mode the LLM settings
# below are not required and read as empty/zero; nor are the speech-to-text and
# turn-taking settings unless the pod has ears.
ENGINE_MODE = _cfg("KIO_ENGINE")
CONVERSATION = ENGINE_MODE == "conversation"
# The pod listens to the microphone itself: always in conversation mode, and in
# text-in mode when KIO_EARS is "1" (hands-free; the words go to the client).
EARS = CONVERSATION or _required.flag("KIO_EARS")

# --- text-to-speech -----------------------------------------------------------
TTS_URL = _cfg("KIO_TTS_URL")
TTS_MODEL = _cfg("KIO_TTS_MODEL")
TTS_VOICE = _cfg("KIO_TTS_VOICE")
# Sample rate of the headerless 16-bit mono PCM the model streams back
# (VoxCPM2 48 kHz; Higgs and OmniVoice 24 kHz).
TTS_SAMPLE_RATE = _num("KIO_TTS_SAMPLE_RATE", int)
_MIN_CHUNK_BYTES = TTS_SAMPLE_RATE * 2 // 5  # publish in pieces of about 200 ms
# Extra fields merged into every TTS request. Higgs picks a random seed per
# request unless one is given, and this engine sends one request per sentence,
# so a fixed seed there keeps the voice steady: {"seed": 1234}.
TTS_EXTRA = _required.obj("KIO_TTS_EXTRA_JSON")
# How a per-avatar style direction is combined with the text. VoxCPM2 reads a
# leading parenthesised phrase, no space after it: "({style}){text}". Higgs would speak that
# aloud; its style is inline tags at the start, e.g. <|emotion:amusement|>, so
# it wants "{style}{text}" with the tags themselves in the style field.
TTS_STYLE_TEMPLATE = _cfg("KIO_TTS_STYLE_TEMPLATE")

# --- emotion tags (kio_speech_tags.py) -------------------------------------------
# Off for the whole pod unless KIO_TAGS is "1"; then each avatar switches it on
# in the tuning panel. The tagger is its own endpoint, model and prompt, in
# "text-in" deployments too.
TAGS = _required.flag("KIO_TAGS")
TAG_URL = _cfg("KIO_TAG_URL")
TAG_MODEL = _cfg("KIO_TAG_MODEL")
TAG_API_KEY = _cfg("KIO_TAG_API_KEY")
TAG_EXTRA = _required.obj("KIO_TAG_EXTRA_JSON")
TAG_TIMEOUT_S = _num("KIO_TAG_TIMEOUT_S")
TAG_PROMPT = _cfg("KIO_TAG_PROMPT")
# The table: mood -> direction for the TTS model in use (text, or {"say", "when"}).
# Its names ARE the moods the tagger may choose; there is no other list. Then what
# goes between an avatar's own style and that direction.
TAG_MAP = _required.obj("KIO_TAG_MAP_JSON")
TAG_JOIN = _cfg("KIO_TAG_JOIN")
# A sentence may wait for its label while earlier ones are still being heard, but
# must go to the voice this long before the sound would run out (the voice's own
# time to first sound, about 0.2 s warm, with room to spare). Not a deployment setting.
_TAG_SPARE_MARGIN_S = 0.8
# How long past the estimated end of the queued audio a reply still waits for the
# renderer to say everything has played, before it reports "end" anyway. Not a
# deployment setting.
_PLAYBACK_SLACK_S = 30.0

# Where to ask which voices exist. The audio.cpp server answers
# GET /v1/audio/voices, but llama-swap only routes a request to it when the model
# is named, so unless KIO_TTS_VOICES_URL says otherwise the address is built from
# the two values above through llama-swap's /upstream/<model>/ path.
_SPEECH_SUFFIX = "/v1/audio/speech"
TTS_VOICES_URL = _required.get("KIO_TTS_VOICES_URL") or (
    (TTS_URL[: -len(_SPEECH_SUFFIX)] + f"/upstream/{TTS_MODEL}/v1/audio/voices") if TTS_URL.endswith(_SPEECH_SUFFIX) else ""
)
_voices_cache: dict = {"at": 0.0, "result": None}


async def list_voices() -> dict[str, object]:
    """Voices the TTS server offers, for the tuning panel's dropdown. Cached for 30 s."""
    now = time.monotonic()
    if _voices_cache["result"] is not None and now - _voices_cache["at"] < 30:
        return _voices_cache["result"]
    result: dict[str, object] = {"voices": [], "default": TTS_VOICE, "model": TTS_MODEL, "source": TTS_VOICES_URL}
    if not TTS_VOICES_URL:
        result["error"] = "no voices URL configured"
    else:
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(8.0)) as http:
                r = await http.get(TTS_VOICES_URL)
                r.raise_for_status()
                names = r.json().get("voices")
            result["voices"] = sorted(str(v) for v in names if isinstance(v, str)) if isinstance(names, list) else []
        except Exception as exc:  # noqa: BLE001 - the panel falls back to a text box
            result["error"] = f"{type(exc).__name__}: {exc}"
    if not result.get("error"):
        _voices_cache.update(at=now, result=result)
    return result


# --- speech-to-text -----------------------------------------------------------
STT_URL = _cfg("KIO_STT_URL")
STT_MODEL = _cfg("KIO_STT_MODEL")
STT_SAMPLE_RATE = 16000  # what the transcription request is resampled to; not a deployment setting

# --- LLM ----------------------------------------------------------------------
LLM_URL = _cfg("KIO_LLM_URL")
LLM_MODEL = _cfg("KIO_LLM_MODEL")
LLM_API_KEY = _cfg("KIO_LLM_API_KEY")
# Merged into every chat request, e.g. {"reasoning_effort": "none"} to turn a
# model's thinking phase off (strata: first word in ~0.1-0.4 s instead of ~1.2 s).
LLM_EXTRA = _required.obj("KIO_LLM_EXTRA_JSON")
LLM_MAX_TOKENS = _num("KIO_LLM_MAX_TOKENS", int)
SYSTEM_PROMPT = _cfg("KIO_SYSTEM_PROMPT")
HISTORY_TURNS = _num("KIO_HISTORY_TURNS", int)  # user+assistant messages kept

# --- end-of-speech detection ----------------------------------------------------
# Loudness is the RMS of each 20 ms microphone piece, on a 0..1 scale.
VAD_MIN_RMS = _num("KIO_VAD_MIN_RMS")  # never trigger below this
VAD_FLOOR_FACTOR = _num("KIO_VAD_FLOOR_FACTOR")  # x the measured background level
VAD_START_MS = _num("KIO_VAD_START_MS", int)  # loud for this long = speech started
VAD_END_MS = _num("KIO_VAD_END_MS", int)  # quiet for this long = you finished
VAD_MIN_SPEECH_MS = _num("KIO_VAD_MIN_SPEECH_MS", int)  # shorter bursts are ignored
VAD_MAX_SPEECH_S = _num("KIO_VAD_MAX_SPEECH_S")
VAD_PREROLL_MS = 300  # audio kept from just before speech was detected; not a deployment setting
# While she is speaking, her voice leaks from your speakers into the microphone.
# The browser's echo cancellation removes most of it; these make an interruption
# need to be clearly louder and longer than the leak.
BARGE_IN = _required.flag("KIO_BARGE_IN")
BARGE_IN_FACTOR = _num("KIO_BARGE_IN_FACTOR")
BARGE_IN_START_MS = _num("KIO_BARGE_IN_START_MS", int)

# The four conversation settings above are also adjustable per avatar from the
# tuning panel. Their defaults there are this pod's environment values.
if EARS:
    _settings.set_default("vad_end_ms", VAD_END_MS)
    _settings.set_default("barge_in", BARGE_IN)
    _settings.set_default("barge_in_factor", BARGE_IN_FACTOR)
if CONVERSATION:
    _settings.set_default("llm_max_tokens", LLM_MAX_TOKENS)

# Avatar of the current session (one session at a time), set by the /offer route.
_session_avatar = ""


def set_session_avatar(avatar_id: str) -> None:
    global _session_avatar
    _session_avatar = avatar_id


def _set_mode(mode: str) -> None:
    """Tell the renderer what is going on, for the avatar's pose. Never worth failing over."""
    try:
        _mode.set_mode(mode)
    except Exception as exc:  # noqa: BLE001
        _LOGGER.warning("could not set the avatar mode", mode=mode, error=str(exc))


def _tuned(key: str):
    """This avatar's saved value for a conversation setting, read fresh (the file is re-read when it changes)."""
    return _settings.get(_session_avatar, key)


def _tags_on() -> bool:
    """Whether sentences are tagged right now: the pod can, has a table, and this avatar has it on."""
    return TAGS and bool(TAG_MAP) and bool(_tuned("tags.on"))


# Whisper's usual outputs for silence or noise; not worth a reply.
_STT_JUNK = re.compile(r"^[\s\[\(]*(blank_audio|silence|music|no speech|inaudible|applause)[\s\]\)]*$", re.I)


class LocalEngineOptions(BaseModel):
    type: Literal["local"] = "local"
    voice: str = TTS_VOICE


class LocalEngineConfig(BaseModel):
    type: Literal["local"] = "local"
    voice: str = TTS_VOICE


# The streamer runs one session at a time (see _SessionSlot), so one slot is enough.
_active: "LocalEngine | None" = None
# Shown on the page (GET /transcript). Survives between sessions on purpose.
_transcript: deque[dict[str, object]] = deque(maxlen=60)


def active_engine() -> "LocalEngine | None":
    return _active


def session_info() -> dict[str, object]:
    """What a client needs to know before sending speech here."""
    return {"active": _active is not None, "engine": ENGINE_MODE, "avatar": _session_avatar if _active is not None else ""}


def transcript_entries() -> list[dict[str, object]]:
    return list(_transcript)


def _note(role: str, text: str, **extra: object) -> None:
    _transcript.append({"t": round(time.time(), 2), "role": role, "text": text, **extra})


def _wav_bytes(pcm16: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16.astype("<i2").tobytes())
    return buf.getvalue()


class SpeakStream:
    """One reply's worth of text arriving from outside (WS /speak-stream).

    The route feeds text in and reads events out; the engine does the speaking.
    Events: {"type": "spoken", "text": ..., "mood": ...} as each sentence goes to
    the voice (mood "" when it was not tagged),
    {"type": "start"} when the first of it is actually heard, and
    {"type": "end"} when all of it has been played (with "stopped": true if it
    was cut short).
    """

    def __init__(self) -> None:
        self.text: asyncio.Queue[str | None] = asyncio.Queue()
        self.events: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        self.started = False
        self.ended = False
        # The message this reply answers, if the client sent it: context for the tagger.
        self.context = ""

    def feed(self, piece: str) -> None:
        if not self.ended:
            self.text.put_nowait(piece)

    def finish(self) -> None:
        """No more text is coming; speak what is left."""
        if not self.ended:
            self.text.put_nowait(None)

    def emit(self, type_: str, **extra: object) -> None:
        if self.ended:
            return
        if type_ == "end":
            self.ended = True
        self.events.put_nowait({"type": type_, **extra})


class _Said:
    """What one reply turned into as it was spoken; filled in by LocalEngine._voice."""

    def __init__(self) -> None:
        self.sentences: list[str] = []
        self.moods: list[str] = []  # one per sentence; "" = untagged
        self.first_audio_at: float | None = None  # time.monotonic() of the first sound generated
        self.tag_calls: list[dict[str, object]] = []  # MoodQueue.calls
        self.tagged = False  # tags were on for this reply

    @property
    def text(self) -> str:
        return " ".join(self.sentences)

    def tag_note(self) -> dict[str, object]:
        """Fields for the transcript and the log; empty when nothing was tagged."""
        if not self.tag_calls and not any(self.moods):
            return {}
        took = [float(c["seconds"]) for c in self.tag_calls]  # type: ignore[arg-type]
        return {"moods": list(self.moods), "tag_calls": len(took), "tag_s": round(max(took), 3) if took else None,
                "tag_failed": sum(1 for c in self.tag_calls if not c.get("ok")) or None}


class LocalEngine:
    def __init__(self, config: LocalEngineConfig) -> None:
        self._config = config
        self._typed: asyncio.Queue[tuple[str, str, bool]] = asyncio.Queue(maxsize=16)
        self._history: list[dict[str, str]] = []
        self._turn: asyncio.Task[None] | None = None
        self._playing: set[str] = set()  # segments the renderer says are being spoken
        self._generating = False  # a reply is being produced (LLM and/or TTS)
        self._http: httpx.AsyncClient | None = None
        # Text supplied from outside (WS /speak-stream).
        self._stream_ops: asyncio.Queue[tuple[str, SpeakStream]] = asyncio.Queue()
        self._stream: SpeakStream | None = None  # the reply being spoken now
        self._unplayed: set[str] = set()  # segments generated but not yet finished playing
        self._queued = 0  # sentences of a reply cut and waiting for their turn at the voice
        self._tts_busy = 0  # TTS requests in flight
        self._audio_until = 0.0  # time.monotonic() when everything generated so far will have been heard (estimate)
        # Fillers (kio_fillers.py): the one being said, and which segments are its.
        self._filler: asyncio.Task[None] | None = None
        self._filler_segments: set[str] = set()
        self._filler_moods: dict[str, str] = {}  # a line's mood, asked once per session
        # WS /control: one queue of events per connected client, and whether the
        # client asked the pod to listen (text-in with ears; conversation always does).
        self._controls: set[asyncio.Queue[dict[str, object]]] = set()
        self._listening = CONVERSATION

    # ---- called from the /say route -------------------------------------------
    def enqueue(self, text: str, *, interrupt: bool = False, mode: str = "say") -> None:
        """Raises asyncio.QueueFull if backed up."""
        self._typed.put_nowait((text, mode, interrupt))

    # ---- called from the /speak-stream route -------------------------------------
    def open_stream(self) -> SpeakStream:
        """Start a new reply. A reply still being spoken is cut off: the newest wins."""
        stream = SpeakStream()
        self._stream_ops.put_nowait(("open", stream))
        return stream

    def stop_stream(self, stream: SpeakStream) -> None:
        """Stop speaking this reply and discard what is queued."""
        self._stream_ops.put_nowait(("stop", stream))

    # ---- called from the /control route -------------------------------------------
    @property
    def has_ears(self) -> bool:
        return EARS

    @property
    def listening(self) -> bool:
        return EARS and self._listening

    def control_open(self) -> asyncio.Queue[dict[str, object]]:
        queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        self._controls.add(queue)
        return queue

    def control_close(self, queue: asyncio.Queue[dict[str, object]]) -> None:
        self._controls.discard(queue)

    def set_listening(self, on: bool) -> bool:
        """The client says whether the pod should hear and transcribe. Returns what is now true."""
        if not CONVERSATION:  # the conversation engine always listens
            self._listening = bool(on) and EARS
        self._tell("listening", on=self.listening)
        return self.listening

    def _tell(self, type_: str, **extra: object) -> None:
        for queue in self._controls:
            queue.put_nowait({"type": type_, **extra})

    # ---- speaking ---------------------------------------------------------------
    @property
    def _she_is_speaking(self) -> bool:
        return self._generating or bool(self._playing)

    @property
    def _audible(self) -> bool:
        """Her voice is sounding or about to. Unlike _she_is_speaking, not the silent waits of a reply."""
        return bool(self._playing or self._unplayed or self._tts_busy)

    @staticmethod
    def _buffer(pcm: bytes) -> SpeechBuffer:
        # The speech scheduler asserts on its native rate; convert from the TTS rate.
        return SpeechBuffer.from_bytes(pcm, TTS_SAMPLE_RATE).resample(constant.NATIVE_SPEECH_SAMPLE_RATE)

    async def _ask_tagger(self, messages: list[dict[str, str]]) -> str:
        """One call to the tagger LLM (kio_speech_tags.MoodQueue's `ask`). May raise."""
        assert self._http is not None
        headers = {"Authorization": f"Bearer {TAG_API_KEY}"} if TAG_API_KEY else {}
        resp = await self._http.post(TAG_URL, json={"model": TAG_MODEL, "messages": messages, "stream": False, **TAG_EXTRA},
                                     headers=headers, timeout=TAG_TIMEOUT_S)
        resp.raise_for_status()
        return str((resp.json()["choices"][0].get("message") or {}).get("content") or "")

    async def _speak(self, bus: EventBus, text: str, *, mood: str = "", filler: bool = False) -> float | None:
        """Stream one piece of text through TTS. Returns seconds to first audio."""
        assert self._http is not None
        segment_id = uuid.uuid4().hex
        if filler:
            self._filler_segments.add(segment_id)
        style = str(_tuned("tts_style") or "").strip()
        body = {
            "model": TTS_MODEL,
            "voice": str(_tuned("tts_voice") or "") or self._config.voice,
            # The avatar's own style and this sentence's mood, as the TTS model wants them.
            "input": _tags.render(text, mood=mood, style=style, mood_map=TAG_MAP, join=TAG_JOIN, template=TTS_STYLE_TEMPLATE),
            # No response_format: the audio.cpp server pinned in llama-swap rejects an
            # explicit "pcm". stream_format "audio" alone returns headerless 16-bit
            # mono PCM, chunked as it is generated.
            "stream_format": "audio",
            **TTS_EXTRA,
        }
        started = False
        first_audio: float | None = None
        pending = b""
        generated = 0  # bytes of audio published
        t0 = time.monotonic()
        plays_from = max(self._audio_until, t0)  # it is heard after what is already queued
        self._tts_busy += 1
        try:
            async with self._http.stream("POST", TTS_URL, json=body) as resp:
                if resp.status_code != 200:
                    detail = (await resp.aread())[:300]
                    _LOGGER.error("TTS request failed", status=resp.status_code, detail=detail)
                    return None
                async for data in resp.aiter_bytes():
                    pending += data
                    if len(pending) < _MIN_CHUNK_BYTES:
                        continue
                    usable = len(pending) - (len(pending) % 2)  # whole 16-bit samples only
                    chunk, pending = pending[:usable], pending[usable:]
                    if not started:
                        started = True
                        first_audio = time.monotonic() - t0
                        self._unplayed.add(segment_id)
                        await bus.publish(SegmentGenerationStarted(segment_id=segment_id))
                    await bus.publish(SegmentChunkGenerated(segment_id=segment_id, buffer=self._buffer(chunk)))
                    generated += len(chunk)
            usable = len(pending) - (len(pending) % 2)
            if usable:
                if not started:
                    started = True
                    first_audio = time.monotonic() - t0
                    self._unplayed.add(segment_id)
                    await bus.publish(SegmentGenerationStarted(segment_id=segment_id))
                await bus.publish(SegmentChunkGenerated(segment_id=segment_id, buffer=self._buffer(pending[:usable])))
                generated += usable
        except httpx.HTTPError as exc:
            _LOGGER.error("TTS stream error", error=str(exc))
        finally:
            self._tts_busy -= 1
            if generated:
                self._audio_until = max(plays_from, t0 + (first_audio or 0.0)) + generated / (2.0 * TTS_SAMPLE_RATE)
            if started:
                await bus.publish(SegmentGenerationCompleted(segment_id=segment_id))
        return first_audio

    async def _voice(self, bus: EventBus, source, said: _Said, *, context=lambda: "", on_sentence=None) -> None:
        """Speak the sentences `source` yields, in order, each in the mood the tagger gave it.

        Reading and speaking run side by side: sentences are cut (and sent for
        tagging) while earlier ones are still being spoken. With tags off for this
        avatar there is no tagger and no hold: she starts on the first sentence.
        `said` is filled in as it goes, so the caller has it even when cut short.
        """
        moods = (_tags.MoodQueue(self._ask_tagger, prompt=TAG_PROMPT, context=context,
                                 wait_s=float(_tuned("tags.wait_ms")) / 1000.0, mood_map=TAG_MAP) if _tags_on() else None)
        said.tagged = moods is not None
        ready: asyncio.Queue[str | Exception | None] = asyncio.Queue()

        async def _read() -> None:
            try:
                async for sentence in source:
                    self._queued += 1
                    if moods is not None:
                        moods.add(sentence)
                    ready.put_nowait(sentence)
            except Exception as exc:  # noqa: BLE001 - handed to the speaking side, which raises it
                ready.put_nowait(exc)
                return
            if moods is not None:
                moods.done()
            ready.put_nowait(None)

        reader = asyncio.create_task(_read(), name="LocalEngine.read")
        idle_since: float | None = None  # nothing left to say, waiting for more text
        try:
            while True:
                if ready.empty() and said.sentences and idle_since is None:
                    idle_since = time.monotonic()
                item = await ready.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                # Why she went quiet mid-reply, for the log: the text stopped coming (the
                # agent was thinking or running a tool), or the voice fell behind.
                if idle_since is not None and time.monotonic() - idle_since > 3.0:
                    _LOGGER.info("reply resumed after a wait for text", waited_s=round(time.monotonic() - idle_since, 1),
                                 sentences_so_far=len(said.sentences))
                idle_since = None
                index = len(said.sentences)
                mood = ""
                if moods is not None:
                    if index == 0:
                        await moods.hold()  # the whole reply tagged, or the limit, whichever is first
                    else:
                        # Earlier sentences are still being heard: this one can wait for its
                        # label until shortly before the sound would run out. Never heard.
                        spare = self._audio_until - time.monotonic() - _TAG_SPARE_MARGIN_S
                        if spare > 0:
                            await moods.label(index, spare)
                    mood = moods.take(index)
                await self._cut_filler(bus)  # her own words end a filler
                if on_sentence is not None:
                    on_sentence(item, mood)
                said.sentences.append(item)
                said.moods.append(mood)
                self._queued -= 1
                t_tts = time.monotonic()
                tts_first = await self._speak(bus, item, mood=mood)
                if time.monotonic() - t_tts > 6.0:
                    _LOGGER.warning("slow speech synthesis", took_s=round(time.monotonic() - t_tts, 1),
                                    first_audio_s=_r(tts_first), chars=len(item), sentence_no=len(said.sentences))
                if said.first_audio_at is None and tts_first is not None:
                    said.first_audio_at = t_tts + tts_first
        finally:
            reader.cancel()
            self._queued = 0
            if moods is not None:
                said.tag_calls = list(moods.calls)
                moods.close()
                for call in said.tag_calls:
                    if not call.get("ok"):
                        _LOGGER.warning("tagger call failed; sentences spoken untagged", **call)

    # ---- fillers ------------------------------------------------------------------
    @property
    def _quiet(self) -> bool:
        """Nothing of hers is sounding, being generated, or waiting for its turn."""
        return (not self._playing and not self._unplayed and not self._tts_busy and not self._queued
                and (self._filler is None or self._filler.done()))

    async def _say_filler(self, bus: EventBus, line: str) -> None:
        mood = ""
        if _tags_on():  # through the tag layer like any sentence; a line's mood is asked once
            if line not in self._filler_moods:
                queue = _tags.MoodQueue(self._ask_tagger, prompt=TAG_PROMPT, context=lambda: "",
                                        wait_s=float(_tuned("tags.wait_ms")) / 1000.0, mood_map=TAG_MAP)
                try:
                    queue.add(line)
                    queue.done()
                    await queue.hold()
                    if queue.calls and queue.calls[-1].get("ok"):
                        self._filler_moods[line] = queue.take(0)
                finally:
                    queue.close()
            mood = self._filler_moods.get(line, "")
        if self._queued or self._tts_busy or self._playing or self._unplayed:
            return  # the reply got here first
        _note("avatar", line, name=_session_avatar, filler=True, **({"moods": [mood]} if mood else {}))
        _LOGGER.info("filler", line=line, mood=mood, mode=_mode.get_mode(), detail=_mode.detail())
        _stats.filler()
        await self._speak(bus, line, mood=mood, filler=True)

    async def _cut_filler(self, bus: EventBus) -> None:
        """Stop a filler that is being said or generated. Her real words come next."""
        task, self._filler = self._filler, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.wait({task})
        if self._filler_segments & self._unplayed:
            # Only a filler can be sounding here: one is started in silence only, and
            # every sentence of a reply passes through this before it is generated.
            await bus.publish(DiscardAvatarSpeechBuffer())
            self._audio_until = 0.0
            self._playing -= self._filler_segments
            self._unplayed -= self._filler_segments
        self._filler_segments.clear()

    async def _filler_worker(self, bus: EventBus) -> None:
        bus.ready()
        timer = _fillers.FillerTimer()
        last = ""
        while True:
            await asyncio.sleep(0.25)
            mode = _mode.get_mode()
            now = time.monotonic()
            if not timer.due(now, mode=mode, quiet=self._quiet, voice=_mode.voice(), on=bool(_tuned("filler.on")),
                             after_s=float(_tuned("filler.after_s")), every_s=float(_tuned("filler.every_s"))):
                continue
            line = _fillers.pick(str(_tuned(f"filler.{mode}") or ""), last=last, tool=_mode.detail())
            if not line:
                continue
            last = line
            timer.spoke(now)
            self._filler_segments.clear()  # the previous filler's, long played
            self._filler = asyncio.create_task(self._say_filler(bus, line), name="LocalEngine.filler")

    # ---- one reply ----------------------------------------------------------------
    async def _llm_sentences(self, user_text: str):
        """Yield the reply sentence by sentence as the LLM streams it."""
        assert self._http is not None
        prompt = str(_tuned("system_prompt") or "").strip() or SYSTEM_PROMPT
        messages = [{"role": "system", "content": prompt}, *self._history[-HISTORY_TURNS:],
                    {"role": "user", "content": user_text}]
        body = {"model": LLM_MODEL, "messages": messages, "stream": True, "max_tokens": int(_tuned("llm_max_tokens")), **LLM_EXTRA}
        headers = {"Authorization": f"Bearer {LLM_API_KEY}"} if LLM_API_KEY else {}
        pending = ""
        async with self._http.stream("POST", LLM_URL, json=body, headers=headers) as resp:
            if resp.status_code != 200:
                detail = (await resp.aread())[:300]
                raise RuntimeError(f"LLM request failed: HTTP {resp.status_code} {detail!r}")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    choices = json.loads(data).get("choices") or []
                except json.JSONDecodeError:
                    continue
                for choice in choices:
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        pending += piece
                sentences, pending = _split_sentences(pending, final=False)
                for s in sentences:
                    yield s
        sentences, _ = _split_sentences(pending, final=True)
        for s in sentences:
            yield s

    async def _reply(self, bus: EventBus, user_text: str, *, t_heard: float, stt_s: float | None) -> None:
        """LLM -> TTS for one user turn. Cancelled on barge-in."""
        self._generating = True
        _set_mode("thinking")  # this engine's own loop: the LLM is working
        said = _Said()
        t0 = time.monotonic()
        first_sentence_s: float | None = None

        async def _sentences():
            nonlocal first_sentence_s
            async for sentence in self._llm_sentences(user_text):
                if first_sentence_s is None:
                    first_sentence_s = time.monotonic() - t0
                yield sentence

        def _speaking(_sentence: str, _mood: str) -> None:
            if not said.sentences:
                _set_mode("speaking")

        try:
            await self._voice(bus, _sentences(), said, context=lambda: user_text, on_sentence=_speaking)
        except asyncio.CancelledError:
            _note("system", "(interrupted)")
            raise
        except Exception as exc:  # noqa: BLE001 - keep the session alive, show the cause
            _LOGGER.error("reply failed", error=str(exc))
            _note("system", f"reply failed: {exc}")
        finally:
            self._generating = False
            _set_mode("idle")
            reply = said.text
            first_audio_s = None if said.first_audio_at is None else said.first_audio_at - t_heard
            self._history.append({"role": "user", "content": user_text})
            if reply:
                _stats.reply(first_audio_s=first_audio_s, moods=said.moods if said.tagged else None, tag_calls=said.tag_calls)
                self._history.append({"role": "assistant", "content": reply})
                _note("avatar", reply, name=_session_avatar, stt_s=stt_s, llm_first_sentence_s=_r(first_sentence_s),
                      heard_to_first_audio_s=_r(first_audio_s), **said.tag_note())
            _LOGGER.info("turn", user=user_text[:120], reply=reply[:120], stt_s=stt_s,
                         llm_first_sentence_s=_r(first_sentence_s), heard_to_first_audio_s=_r(first_audio_s),
                         **said.tag_note())

    async def _say_verbatim(self, bus: EventBus, text: str) -> None:
        self._generating = True
        said = _Said()

        async def _sentences():
            for sentence in _split_sentences(text, final=True)[0]:
                yield sentence

        try:
            await self._voice(bus, _sentences(), said)
            self._history.append({"role": "assistant", "content": text})
            _note("avatar", text, name=_session_avatar, typed=True, **said.tag_note())
        finally:
            self._generating = False

    async def _speak_stream(self, bus: EventBus, stream: SpeakStream) -> None:
        """Speak text that arrives from outside, sentence by sentence, as it arrives."""
        self._generating = True
        self._stream = stream
        said = _Said()
        t0: float | None = None

        async def _sentences():
            nonlocal t0
            prep = SpeechText()
            while True:
                piece = await stream.text.get()
                if t0 is None:
                    t0 = time.monotonic()
                for sentence in (prep.flush() if piece is None else prep.feed(piece)):
                    yield sentence
                if piece is None:
                    return

        try:
            await self._voice(bus, _sentences(), said, context=lambda: stream.context,
                              on_sentence=lambda sentence, mood: stream.emit("spoken", text=sentence, mood=mood))
            self._generating = False
            # All of it has been generated; "end" means all of it has been heard. The voice
            # generates several times faster than it speaks, so for a long reply that is
            # minutes away: wait for as long as the audio queued actually lasts (plus slack
            # for the renderer), not for a fixed time. A fixed 180 s here once reported
            # "end" with 45 sentences still to be heard; the HUD then closed the session a
            # minute later, mid-speech (seen 2026-11-23, a 113-sentence reply).
            while self._unplayed and time.monotonic() < self._audio_until + _PLAYBACK_SLACK_S:
                await asyncio.sleep(0.05)
            if self._unplayed:
                _LOGGER.warning("reply reported as ended before the renderer said all of it had played",
                                segments_left=len(self._unplayed))
            stream.emit("end")
        except asyncio.CancelledError:
            stream.emit("end", stopped=True)
            _note("system", "(interrupted)")
            raise
        except Exception as exc:  # noqa: BLE001 - keep the session alive, show the cause
            _LOGGER.error("speak-stream failed", error=str(exc))
            _note("system", f"speech failed: {exc}")
            stream.emit("end", error=str(exc))
        finally:
            self._generating = False
            if self._stream is stream:
                self._stream = None
            if said.sentences:
                text = said.text
                first_audio_s = None if said.first_audio_at is None or t0 is None else said.first_audio_at - t0
                _stats.reply(first_audio_s=first_audio_s, moods=said.moods if said.tagged else None, tag_calls=said.tag_calls)
                _note("avatar", text, name=_session_avatar, streamed=True, text_to_first_audio_s=_r(first_audio_s),
                      **said.tag_note())
                _LOGGER.info("spoke", chars=len(text), sentences=len(said.sentences),
                             text_to_first_audio_s=_r(first_audio_s), text=text[:120], **said.tag_note())

    async def _interrupt(self, bus: EventBus, reason: str, *, keep_filler: bool = False) -> None:
        turn_running = self._turn is not None and not self._turn.done()
        if keep_filler and not turn_running and self._filler is not None:
            # Only a filler is in the air. Let it run: the reply's first sentence ends
            # it (_cut_filler), which may be a moment away while the reply is tagged.
            return
        was_busy = self._she_is_speaking
        if self._filler is not None and not self._filler.done():
            self._filler.cancel()
            await asyncio.wait({self._filler})
        self._filler = None
        self._filler_segments.clear()
        if self._turn is not None and not self._turn.done():
            self._turn.cancel()
            # asyncio.wait, not `await self._turn` inside try/except CancelledError: that
            # form also swallows a cancellation of THIS worker (the session ending while it
            # waits here), after which the worker carries on, the session never finishes,
            # and every later session is refused with "Previous session did not stop in
            # time". Seen 2026-11-23 when two devices kept taking the avatar from each other.
            await asyncio.wait({self._turn})
        if was_busy:
            _LOGGER.info("interrupting avatar", reason=reason)
            await bus.publish(DiscardAvatarSpeechBuffer())
        self._audio_until = 0.0
        self._playing.clear()
        self._unplayed.clear()

    def _start_turn(self, coro) -> None:
        self._turn = asyncio.create_task(coro, name="LocalEngine.turn")

    # ---- workers --------------------------------------------------------------------
    async def _transcribe(self, pcm16: np.ndarray) -> tuple[str, float]:
        assert self._http is not None
        t0 = time.monotonic()
        resp = await self._http.post(
            STT_URL,
            data={"model": STT_MODEL, "response_format": "json"},
            files={"file": ("speech.wav", _wav_bytes(pcm16, STT_SAMPLE_RATE), "audio/wav")},
        )
        resp.raise_for_status()
        text = " ".join(str(resp.json().get("text", "")).split())
        return text, round(time.monotonic() - t0, 3)

    async def _mic_worker(self, bus: EventBus) -> None:
        """End-of-speech detection on the microphone, then speech-to-text.

        Conversation mode: the words go to the LLM and she answers. Text-in mode
        with ears: only while the client asked to listen, and the words go to the
        client over /control ("heard"); it has the brain. There, "she is speaking"
        means her voice is actually sounding: a reply's silent waits (the agent
        thinking or on a tool) are not something a user can talk over.
        """
        frame_ms = 20.0
        floor = VAD_MIN_RMS / VAD_FLOOR_FACTOR  # running estimate of background loudness
        preroll: deque[np.ndarray] = deque(maxlen=int(VAD_PREROLL_MS / frame_ms))
        speech: list[np.ndarray] = []
        in_speech = False
        loud_ms = quiet_ms = speech_ms = 0.0
        last_level_log = time.monotonic()
        peak = 0.0

        async with bus.subscribe(UserSpeechReceived) as sub:
            bus.ready()
            async for event in sub:
                # Keep the microphone's own sample rate here and resample the whole
                # utterance once for STT; resampling 20 ms pieces one by one would
                # put a seam at every boundary.
                mic_rate = event.buffer.sample_rate
                if not self._listening:
                    # Not asked to hear (push-to-talk in the client, or hands-free off):
                    # the audio is the renderer's listen track only. Forget any half-heard speech.
                    if in_speech:
                        self._tell("hearing", on=False)
                    in_speech, loud_ms, speech = False, 0.0, []
                    preroll.clear()
                    continue
                pcm = np.frombuffer(event.buffer.to_bytes(), dtype="<i2")
                if pcm.size == 0:
                    continue
                frame_ms = 1000.0 * pcm.size / mic_rate
                rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
                peak = max(peak, rms)
                threshold = max(VAD_MIN_RMS, floor * VAD_FLOOR_FACTOR)
                speaking_now = self._she_is_speaking if CONVERSATION else self._audible
                if speaking_now:
                    threshold *= float(_tuned("barge_in_factor"))
                loud = rms >= threshold

                if time.monotonic() - last_level_log > 10:
                    _LOGGER.info("mic level", peak_rms=round(peak, 4), floor=round(floor, 4),
                                 threshold=round(threshold, 4), she_is_speaking=speaking_now)
                    last_level_log, peak = time.monotonic(), 0.0

                if not in_speech:
                    preroll.append(pcm)
                    if loud:
                        loud_ms += frame_ms
                    else:
                        loud_ms = 0.0
                        if not speaking_now:  # learn the room only while she is silent
                            floor = 0.97 * floor + 0.03 * rms
                    needed = BARGE_IN_START_MS if speaking_now else VAD_START_MS
                    if loud_ms >= needed:
                        if speaking_now:
                            if not _tuned("barge_in"):
                                loud_ms = 0.0
                                continue
                            await self._interrupt(bus, "user started speaking")
                            self._tell("interrupted")
                        in_speech, quiet_ms, speech_ms = True, 0.0, loud_ms
                        if CONVERSATION:  # in text-in mode the client owns the mode
                            _set_mode("listening")
                        self._tell("hearing", on=True)
                        speech = list(preroll)
                        preroll.clear()
                    continue

                speech.append(pcm)
                speech_ms += frame_ms
                quiet_ms = 0.0 if loud else quiet_ms + frame_ms
                if quiet_ms < float(_tuned("vad_end_ms")) and speech_ms < VAD_MAX_SPEECH_S * 1000:
                    continue

                # End of utterance.
                in_speech, loud_ms = False, 0.0
                if CONVERSATION:
                    _set_mode("idle")
                audio = np.concatenate(speech)
                speech = []
                voiced_ms = speech_ms - quiet_ms
                if voiced_ms < VAD_MIN_SPEECH_MS:
                    self._tell("hearing", on=False)
                    continue
                self._tell("hearing", on=False, transcribing=True)
                t_heard = time.monotonic()
                try:
                    audio = np.frombuffer(
                        SpeechBuffer.from_bytes(audio.astype("<i2").tobytes(), mic_rate)
                        .resample(STT_SAMPLE_RATE).to_bytes(), dtype="<i2")
                    text, stt_s = await self._transcribe(audio)
                except Exception as exc:  # noqa: BLE001
                    _LOGGER.error("STT failed", error=str(exc))
                    _note("system", f"speech-to-text failed: {exc}")
                    self._tell("unheard", reason="speech-to-text failed")
                    continue
                if not text or _STT_JUNK.match(text):
                    _LOGGER.info("STT returned nothing usable", text=text, voiced_ms=round(voiced_ms))
                    self._tell("unheard", reason="nothing recognisable")
                    continue
                audio_s = round(audio.size / STT_SAMPLE_RATE, 2)
                _note("you", text, stt_s=stt_s, audio_s=audio_s)
                if not CONVERSATION:
                    # The client has the brain: hand it the words. It decides what to do
                    # with them (the Hermes HUD shows them and sends them to Hermes).
                    _LOGGER.info("heard", text=text[:120], stt_s=stt_s, audio_s=audio_s)
                    self._tell("heard", text=text, stt_s=stt_s, audio_s=audio_s)
                    continue
                self._tell("heard", text=text, stt_s=stt_s, audio_s=audio_s)
                await self._interrupt(bus, "new user turn")
                self._start_turn(self._reply(bus, text, t_heard=t_heard, stt_s=stt_s))

    async def _typed_worker(self, bus: EventBus) -> None:
        bus.ready()
        while True:
            text, mode, interrupt = await self._typed.get()
            if interrupt or mode == "ask":
                await self._interrupt(bus, "typed input")
            elif self._turn is not None and not self._turn.done():
                await asyncio.wait({self._turn})  # queue behind whatever she is saying
            if mode == "ask" and not CONVERSATION:
                _note("system", "this deployment has no LLM (text-in mode); typed questions are not available")
                continue
            if mode == "ask":
                _note("you", text, typed=True)
                self._start_turn(self._reply(bus, text, t_heard=time.monotonic(), stt_s=None))
            else:
                self._start_turn(self._say_verbatim(bus, text))

    async def _stream_worker(self, bus: EventBus) -> None:
        bus.ready()
        while True:
            op, stream = await self._stream_ops.get()
            if op == "open":
                await self._interrupt(bus, "new reply", keep_filler=True)  # the newest reply wins
                self._start_turn(self._speak_stream(bus, stream))
            elif stream is self._stream:
                await self._interrupt(bus, "reply stopped")
            else:
                stream.emit("end", stopped=True)  # never started, or already over

    async def _playback_worker(self, bus: EventBus) -> None:
        """Track which segments the renderer is currently speaking."""
        async with bus.subscribe(
            SegmentPlaybackStarted, SegmentPlaybackCompleted, SegmentPlaybackInterrupted, SegmentPlaybackCancelled
        ) as sub:
            bus.ready()
            async for event in sub:
                if isinstance(event, SegmentPlaybackStarted):
                    self._playing.add(str(event.segment_id))
                    # A filler is not the reply: its sound must not report the reply as started.
                    if (self._stream is not None and not self._stream.started
                            and str(event.segment_id) not in self._filler_segments):
                        self._stream.started = True
                        self._stream.emit("start")
                else:
                    self._playing.discard(str(event.segment_id))
                    self._unplayed.discard(str(event.segment_id))

    async def _watch_shutdown(self, bus: EventBus, others: list[asyncio.Task[None]]) -> None:
        async with bus.subscribe(Shutdown) as sub:
            bus.ready()
            await sub.get_next()
        if self._turn is not None:
            self._turn.cancel()
        if self._filler is not None:
            self._filler.cancel()
        for t in others:
            t.cancel()

    async def run(self, bus: EventBus, clocks: StreamClocks) -> None:
        global _active
        _ = clocks
        _active = self
        _LOGGER.info("local engine started", mode=ENGINE_MODE, avatar=_session_avatar, voice=self._config.voice, tts=TTS_URL,
                     ears=EARS, stt=STT_URL, llm=LLM_URL, llm_model=LLM_MODEL, barge_in=BARGE_IN, vad_end_ms=VAD_END_MS,
                     tags=TAGS, tag_model=TAG_MODEL, tag_moods=_tags.mood_names(TAG_MAP))
        _note("system", "session started")
        _stats.session_started(_session_avatar)
        timeout = httpx.Timeout(connect=5.0, read=120.0, write=30.0, pool=5.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as http:
                self._http = http
                async with TaskGroup() as tg:
                    workers = [
                        tg.create_task(self._typed_worker(bus.clone()), name="LocalEngine._typed_worker"),
                        tg.create_task(self._stream_worker(bus.clone()), name="LocalEngine._stream_worker"),
                        tg.create_task(self._playback_worker(bus.clone()), name="LocalEngine._playback_worker"),
                        tg.create_task(self._filler_worker(bus.clone()), name="LocalEngine._filler_worker"),
                    ]
                    if EARS:  # text-in without ears: no speech-to-text here at all
                        workers.append(tg.create_task(self._mic_worker(bus.clone()), name="LocalEngine._mic_worker"))
                    tg.create_task(self._watch_shutdown(bus.clone(), workers), name="LocalEngine._watch_shutdown")
                    bus.ready()
        finally:
            # A reply in progress is a task of its own; stop it too, or it would
            # keep talking to a session that has gone (ended, or taken over by a
            # new one on another device).
            if self._turn is not None and not self._turn.done():
                self._turn.cancel()
            if self._filler is not None and not self._filler.done():
                self._filler.cancel()
            self._http = None
            if self._stream is not None:
                self._stream.emit("end", stopped=True)  # the session is gone
            self._listening = False
            self._tell("end")
            while not self._stream_ops.empty():  # replies that arrived as the session was ending
                self._stream_ops.get_nowait()[1].emit("end", stopped=True)
            _set_mode("idle")  # no pose left behind for the next session
            if _active is self:
                _active = None
                _stats.session_ended()
            _note("system", "session ended")


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


async def build_local(*, stream_id: str, options: LocalEngineOptions):
    _ = stream_id
    cfg = LocalEngineConfig(voice=options.voice)
    return cfg, LocalEngine(cfg).run
