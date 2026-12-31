# FlashHead behind the streamer. Not upstream code; copied to src/ at image build.
#
# FlashHead makes 24 frames (0.96 s) at a time, where the streamer was written for a
# model that makes 5. Waiting for each long piece to finish would make every reply and
# every interruption about a second late. So a piece can be cut short:
#
#   a reply is ready while she is idle   the idle piece ends early and speech starts
#   a sentence ends and another is ready  the next one follows without a gap
#   she is interrupted                   her voice stops at once, and the piece ends early
#
# FlashHead can continue from any frame it has made, so a cut does not show. The next
# piece has to be ready when the cut comes, so it is placed KIO_RENDER_AHEAD_S from now.
#
# `Pieces` keeps track of this for the one session. The render loop calls wait() between
# pieces; the WebRTC side takes its frames through next_frame() and audible().
# `FaceClient` asks the face service (../face/face_server.py) for the frames.

from __future__ import annotations

import asyncio
import json
import math
from contextlib import asynccontextmanager
from dataclasses import dataclass
from fractions import Fraction

import httpx
import numpy as np

import flash_tuning
import kio_avatar_mode
import kio_required_env
from avaturn_live_streamer.constant import FRAME_DURATION, FRAMES_PER_RENDER_CHUNK, VIDEO_RESOLUTION
from avaturn_live_streamer.core.logs import get_logger
from avaturn_live_streamer.events import Frame, VideoFrameGenerated
from avaturn_live_streamer.renderer.interface import AbstractRendererClient, RendererRequest, RenderResponse

_LOGGER = get_logger()
_PIECE = FRAMES_PER_RENDER_CHUNK
_FRAME_BYTES = VIDEO_RESOLUTION[0] * VIDEO_RESOLUTION[1] * 3 // 2
_AHEAD = kio_required_env.number("KIO_RENDER_AHEAD_S")


@dataclass(slots=True)
class PieceFrame(Frame):
    piece: int = 0


class Pieces:
    def __init__(self) -> None:
        self.number = 0
        self.start = Fraction()
        self.quiet_from = 0  # frame of the last piece after which it is silent
        self.keep = _PIECE  # frames of the last piece that are shown
        self.kept_before = _PIECE  # the same for the piece before it
        self._cuts: dict[int, float] = {}  # piece -> time from which its frames are dropped
        self._news = asyncio.Event()
        self._interrupted = False
        self._quiet_until = -1.0

    # ---- told by the render loop

    def begin(self, start: Fraction, audio) -> None:
        self.number += 1
        self.kept_before, self.keep = self.keep, _PIECE
        self.start = start
        sound = np.flatnonzero(np.frombuffer(audio.to_bytes(), dtype=np.int16))
        self.quiet_from = math.ceil((int(sound[-1]) + 1) / audio.sample_rate / float(FRAME_DURATION) - 1e-6) if len(sound) else 0
        if len(sound):
            flash_tuning.activity()

    def speech_changed(self) -> None:
        self._news.set()

    def interrupted(self) -> None:
        self._interrupted = True
        self._quiet_until = math.inf
        self._news.set()

    async def wait(self, scheduler, clocks, next_ts: Fraction) -> Fraction:
        """Sleep until the next piece has to be made. Returns when that piece starts.

        Nothing is awaited between here and the scheduler's next step, so a piece that was
        made before an interruption always holds the old speech, never the new.
        """
        await clocks._started.wait()
        while True:
            if self._interrupted:
                self._interrupted = False
                if self.quiet_from:
                    next_ts = self._cut(scheduler, clocks, next_ts, 0, "interrupted")
                self._quiet_until = float(next_ts)
            elif self.quiet_from < _PIECE and _speech_ready(scheduler):
                next_ts = self._cut(scheduler, clocks, next_ts, self.quiet_from, "speech is ready")
            left = float(next_ts) - _AHEAD - clocks.now
            if left <= 0:
                return next_ts
            self._news.clear()
            try:
                await asyncio.wait_for(self._news.wait(), left)
            except TimeoutError:
                pass

    def _cut(self, scheduler, clocks, next_ts: Fraction, earliest: int, why: str) -> Fraction:
        """End the last piece at the first frame there is still time to replace."""
        shown = math.ceil((clocks.now + _AHEAD - float(self.start)) / float(FRAME_DURATION))
        shown = max(shown, earliest, 0)
        if shown >= self.keep:
            return next_ts
        back = (self.keep - shown) * FRAME_DURATION
        self.keep = shown
        self._cuts = {n: at for n, at in self._cuts.items() if n > self.number - 5}
        self._cuts[self.number] = float(next_ts - back)
        scheduler._next_present_timestamp -= back
        _LOGGER.info("piece cut short", piece=self.number, shown=shown, why=why)
        return next_ts - back

    # ---- used by the WebRTC side

    async def next_frame(self, sub):
        """The next event, leaving out frames that were cut."""
        while True:
            event = await sub.get_next()
            if isinstance(event, VideoFrameGenerated):
                cut = self._cuts.get(event.frame.piece)
                if cut is not None and event.frame.timestamp > cut - 0.001:
                    continue
            return event

    def audible(self, frame: Frame):
        """The frame's sound, or silence just after an interruption."""
        if frame.timestamp < self._quiet_until - 0.001:
            return type(frame.audio).silence(frame.audio.duration, frame.audio.sample_rate)
        return frame.audio


def _speech_ready(scheduler) -> bool:
    """A new sentence is waiting: enough of it for a whole piece, or all of a short one."""
    if scheduler._active_segment is not None:
        return False  # it is part of what she is saying now
    waiting = scheduler.unconsumed_duration
    return waiting >= scheduler.present_duration or (waiting > 0 and scheduler._write_active_segment is None)


session = Pieces()


def new_session() -> None:
    global session
    session = Pieces()


class FaceClient(AbstractRendererClient):
    def __init__(self, url: str | None) -> None:
        if not url:
            raise ValueError("no address for the face service")
        self._http = httpx.Client(base_url=url, timeout=httpx.Timeout(20.0, connect=2.0))

    @asynccontextmanager
    async def generate(self, request: RendererRequest):
        avatar, state = request.config.avatar_id, kio_avatar_mode.get_mode(0.0)
        query: dict[str, str | int] = {
            "avatar": avatar, "mode": state,
            "background": flash_tuning.background(avatar, request.config.background_id),
            "look": json.dumps(flash_tuning.look(avatar, state)),
        }
        if request.state is not None:
            query |= {"session": request.state.decode(), "keep": session.kept_before}
        answer = await asyncio.to_thread(self._http.post, "/render", params=query, content=request.current_chunk)
        if answer.status_code != 200:
            raise RuntimeError(f"face service: {answer.status_code} {answer.text[:300]}")
        frames = answer.content
        if len(frames) != _PIECE * _FRAME_BYTES:
            raise RuntimeError(f"face service: expected {_PIECE * _FRAME_BYTES} bytes, got {len(frames)}")

        async def each():
            for at in range(0, len(frames), _FRAME_BYTES):
                yield frames[at : at + _FRAME_BYTES]

        state = asyncio.get_running_loop().create_future()
        state.set_result(answer.headers["X-Session"].encode())
        yield RenderResponse(each(), _PIECE, state)
