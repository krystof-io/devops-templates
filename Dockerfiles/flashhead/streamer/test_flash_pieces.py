"""The real render loop and WebRTC worker against a stand-in face service that takes
0.3 s for each piece and numbers its frames. Runs in real time, about 20 s.

Checked: no frame is skipped, repeated or shown late, whatever is cut; each frame carries
the sound the face was given for it; replies start and stop soon after they are asked to.
"""
import asyncio
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

os.environ["KIO_RENDER_AHEAD_S"] = "0.42"
os.environ["KIO_READY_TIMEOUT"] = "10"
os.environ["AVTR1_LOCAL_STORAGE"] = "/tmp"
import numpy as np  # noqa: E402

import flash_pieces  # noqa: E402
from avaturn_live_streamer import constant  # noqa: E402
from avaturn_live_streamer.clocks import StreamClocks  # noqa: E402
from avaturn_live_streamer.config import RendererConfig  # noqa: E402
from avaturn_live_streamer.event_bus import EventBus  # noqa: E402
from avaturn_live_streamer.events import (  # noqa: E402
    DiscardAvatarSpeechBuffer, SegmentChunkGenerated, SegmentGenerationCompleted, SegmentGenerationStarted, Shutdown,
)
from avaturn_live_streamer.localrtc.worklet import LocalRTCWorklet  # noqa: E402
from avaturn_live_streamer.renderer.registry import RendererClientRegistry  # noqa: E402
from avaturn_live_streamer.speech.speech_buffer import SpeechBuffer  # noqa: E402
from avaturn_live_streamer.types import PixelFormat  # noqa: E402
from avaturn_live_streamer.worklets.rendering import RenderingWorklet  # noqa: E402

RATE, FRAME = constant.NATIVE_SPEECH_SAMPLE_RATE, float(constant.FRAME_DURATION)
heard: list[bool] = []  # for every frame the face has made: was there sound?


class Face(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        pcm = np.frombuffer(self.rfile.read(int(self.headers["Content-Length"])), "<i2").reshape(24, 640)
        query = parse_qs(urlsplit(self.path).query)
        time.sleep(0.3)
        del heard[len(heard) - 24 + int(query["keep"][0]) if "session" in query else 0:]
        first = len(heard)
        heard.extend(bool(np.abs(row).max() > 50) for row in pcm)
        body = b"".join(bytes([(first + i) % 251]) * (512 * 512 * 3 // 2) for i in range(24))
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Session", "one")
        self.end_headers()
        self.wfile.write(body)


class Peer:
    connection_state = "connected"

    def __init__(self):
        self.frames, self.sound = [], []

    async def wait_connected(self, timeout):
        pass

    async def wait_state_change(self):
        await asyncio.Event().wait()

    async def recv_audio_chunk(self):
        await asyncio.Event().wait()

    async def push_video_frame(self, frame):
        self.frames.append((time.monotonic(), bytes(frame.planes[0])[0]))

    async def push_audio_chunk(self, chunk):
        self.sound.append(not chunk.is_silent())


async def say(bus, name, seconds, speed=3.0, wait=True):
    """A sentence arriving from the voice faster than it is spoken."""
    await bus.publish(SegmentGenerationStarted(segment_id=name))
    tone = np.full(int(0.2 * RATE), 8000, np.int16)
    for _ in range(round(seconds / 0.2)):
        await asyncio.sleep(0.2 / speed)
        await bus.publish(SegmentChunkGenerated(segment_id=name, buffer=SpeechBuffer(tone, RATE)))
    await bus.publish(SegmentGenerationCompleted(segment_id=name))


def sound_changes(peer, since, to):
    """Seconds after `since` at which her sound next became `to`."""
    for (at, _), on in zip(peer.frames, peer.sound):
        if at >= since and on == to:
            return at - since
    raise AssertionError("never")


async def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Face)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    registry = RendererClientRegistry({"avtrn-1": flash_pieces.FaceClient(f"http://127.0.0.1:{server.server_port}")})
    config = RendererConfig(avatar_id="a", background_id="b", pixel_format=PixelFormat.YUV_I420, model="avtrn-1")
    flash_pieces.new_session()
    bus, clocks, peer = EventBus(ready_timeout=10), StreamClocks(), Peer()
    result = {}
    async with asyncio.TaskGroup() as tg:
        tg.create_task(RenderingWorklet(registry, config).run(bus.clone(), clocks))
        tg.create_task(LocalRTCWorklet(peer, PixelFormat.YUV_I420).run(bus.clone(), clocks))
        bus.ready()
        await asyncio.sleep(2.3)
        # Replies at four different moments of an idle piece.
        starts = []
        for n in range(4):
            asked = time.monotonic()
            await say(bus, f"reply{n}", 1.4)
            await asyncio.sleep(2.17)
            starts.append(sound_changes(peer, asked, True))
        result["reply_start"] = [round(x, 2) for x in starts]
        # Three sentences in a row: the gaps between them.
        before = len(peer.sound)
        for n in range(3):
            await say(bus, f"sentence{n}", 1.4)
        await asyncio.sleep(4)
        run = "".join("x" if on else "." for on in peer.sound[before:]).strip(".")
        result["gaps_between_sentences"] = [round(len(gap) * FRAME, 2) for gap in run.split("x") if gap]
        # Interrupted, with a new reply straight after.
        await say(bus, "long", 4.0)
        await asyncio.sleep(0.5)
        cut_at = time.monotonic()
        await bus.publish(DiscardAvatarSpeechBuffer())
        spoken = asyncio.create_task(say(bus, "instead", 1.4))
        await asyncio.sleep(3)
        await spoken
        result["silent_after"] = round(sound_changes(peer, cut_at, False), 2)
        result["new_reply_after"] = round(sound_changes(peer, cut_at + result["silent_after"], True), 2)
        tail = [on for (at, _), on in zip(peer.frames, peer.sound) if at > cut_at + result["silent_after"]]
        result["new_reply_seconds"] = round(sum(tail) * FRAME, 2)
        await bus.publish(Shutdown())
    numbers = [n for _, n in peer.frames]
    jumps = [i for i in range(1, len(numbers)) if numbers[i] != (numbers[i - 1] + 1) % 251]
    gaps = np.diff([at for at, _ in peer.frames])
    # Sound the face was given but the listener did not get: only after an interruption.
    wrong = [i for i, on in enumerate(peer.sound) if on and not heard[i]]
    muted = sum(1 for i, on in enumerate(peer.sound) if heard[i] and not on)
    result |= {"frames": len(numbers), "jumps": len(jumps), "longest_gap_s": round(float(gaps.max()), 3),
               "sound_without_lips": len(wrong), "lips_without_sound_s": round(muted * FRAME, 2)}
    print(json.dumps(result))
    assert not jumps and not wrong
    assert max(starts) < 1.1, "a reply started late"
    assert not result["gaps_between_sentences"] or max(result["gaps_between_sentences"]) <= 0.12
    assert result["silent_after"] < 0.15 and result["new_reply_after"] < 1.2
    assert abs(result["new_reply_seconds"] - 1.4) < 0.1
    assert result["lips_without_sound_s"] < 0.6


asyncio.run(asyncio.wait_for(main(), 60))
print("flash_pieces: all tests passed")
sys.stdout.flush()
