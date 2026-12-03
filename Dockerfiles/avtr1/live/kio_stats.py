# What the live pod can say about itself in numbers, for GET /stats (the Hermes
# HUD shows them in its Vitals; anything else may read them too).
#
# Not upstream code. Copied to /opt/avtr-1/src/ at image build; only the streamer
# imports it. Standard library only:  python3 live/test_stats.py
#
# One collector for the process (the streamer runs one session at a time):
#
#   session   is one running, with which avatar, for how long
#   picture   frames actually handed to the WebRTC encoder: frames per second over
#             the last WINDOW_S seconds, and STALLS. The streamer sends 25 frames a
#             second, 40 ms apart; a stall is a gap of more than STALL_FRAMES frame
#             times (200 ms) between two frames, which is a hitch you can see.
#             Counted per session, with the longest gap.
#   voice     the last reply: seconds from its first text to the first sound; and
#             how many replies and fillers since the pod started
#   tags      the last reply's tagging: sentences, how many went out untagged,
#             calls made, the slowest call, calls that failed
#   build     when the image was built (a file the Dockerfile writes)
#
# The window and the stall threshold are how the measurement is defined, not
# deployment settings. Everything is kept in memory and is gone on a restart.

from __future__ import annotations

import time
from collections import deque

FRAME_S = 1.0 / 25.0  # upstream's VIDEO_FPS
WINDOW_S = 5.0
STALL_FRAMES = 5.0
BUILD_FILE = "/opt/avtr-1/kio-build.txt"

_frames: deque[float] = deque(maxlen=int(WINDOW_S / FRAME_S) + 8)
_picture = {"frames": 0, "stalls": 0, "longest_gap": 0.0, "last": None}
_session: dict = {"active": False, "avatar": "", "since": None}
_voice: dict = {"first_audio_s": None, "replies": 0, "fillers": 0, "at": None}
_tags: dict | None = None
_build: dict | None = None


def frame(now: float | None = None) -> None:
    """One video frame is being sent."""
    now = time.monotonic() if now is None else now
    last = _picture["last"]
    if last is not None:
        gap = now - last
        if gap > STALL_FRAMES * FRAME_S:
            _picture["stalls"] += 1
        _picture["longest_gap"] = max(_picture["longest_gap"], gap)
    _picture["last"] = now
    _picture["frames"] += 1
    _frames.append(now)


def session_started(avatar: str, now: float | None = None) -> None:
    _session.update(active=True, avatar=avatar, since=time.monotonic() if now is None else now)
    _frames.clear()
    _picture.update(frames=0, stalls=0, longest_gap=0.0, last=None)


def session_ended() -> None:
    _session.update(active=False, since=None)
    _frames.clear()
    _picture["last"] = None


def reply(*, first_audio_s: float | None, moods: list[str] | None, tag_calls: list[dict] | None) -> None:
    """A reply was spoken. `moods` is one entry per sentence ("" = untagged), or None when tags were off."""
    global _tags
    _voice.update(first_audio_s=None if first_audio_s is None else round(first_audio_s, 3), at=round(time.time(), 1))
    _voice["replies"] += 1
    if moods is None:
        _tags = {"on": False}
        return
    took = [float(c.get("seconds") or 0.0) for c in tag_calls or []]
    _tags = {
        "on": True,
        "sentences": len(moods),
        "untagged": sum(1 for m in moods if not m),
        "calls": len(took),
        "slowest_s": round(max(took), 3) if took else None,
        "failed": sum(1 for c in tag_calls or [] if not c.get("ok")),
    }


def filler() -> None:
    _voice["fillers"] += 1


def _built() -> dict:
    global _build
    if _build is None:
        try:
            with open(BUILD_FILE, encoding="utf-8") as f:
                _build = {"built": f.read().strip()[:40]}
        except OSError:
            _build = {"built": None}
    return _build


def snapshot(*, mode: str = "", engine: str = "", now: float | None = None) -> dict:
    now = time.monotonic() if now is None else now
    active = bool(_session["active"])
    recent = [t for t in _frames if now - t < WINDOW_S]
    # A session younger than the window is measured over its own age, so it does
    # not read as slow for its first five seconds.
    age = now - _session["since"] if active and _session["since"] is not None else 0.0
    span = min(WINDOW_S, age) if active else 0.0
    return {
        "session": {"active": active, "avatar": _session["avatar"] if active else "",
                    "seconds": round(age, 1) if active else None, "mode": mode, "engine": engine},
        "picture": {"fps": round(len(recent) / span, 1) if span >= 1.0 else None, "frames": _picture["frames"],
                    "stalls": _picture["stalls"], "longest_gap_ms": round(_picture["longest_gap"] * 1000)},
        "voice": dict(_voice),
        "tags": dict(_tags) if _tags is not None else None,
        "build": _built(),
    }
