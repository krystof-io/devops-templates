# What the agent behind the avatar is doing right now ("mode"), so the avatar can
# show it: a glance up and aside while it thinks, and so on.
#
# Not upstream code. Copied to /opt/avtr-1/src/ at image build, on the import path
# of both pixi environments. Standard library only.
#
# THE CONTRACT, in one place:
#
#   Who sends it   A client that knows the agent's state: the Hermes HUD posts
#                  {"mode": "<name>"} to /mode (as /avatar/mode on its own host)
#                  whenever the state changes while the avatar is live. The test
#                  page's own conversation engine sets it too.
#   Optional       Two more fields may come with the mode, for fillers
#                  (kio_fillers.py). "voice": true says replies are being spoken
#                  on the client's device right now; without it she says no
#                  fillers. "detail" is a few words about the mode, today the
#                  name of the tool being run. Both are replaced by every POST:
#                  a POST without them means false and "".
#   The names      MODES below. They are exactly the Hermes HUD's display states
#                  (hermes-hud src/data/types.ts, DISPLAY_STATES), so the HUD sends
#                  its state unchanged. Any other name is refused.
#   What it does   Nothing by itself. Each mode may have a POSE: small offsets to
#                  the gaze and the head, blended in over a moment on top of the
#                  avatar's own motion (kio_motion_tuning.apply_pose), optionally
#                  with a slow reading sweep of the eyes, lowered or widened
#                  eyelids, extra blinks, a slow nod, and more or less of her
#                  own head movement. Only the
#                  modes in POSE_MODES have one; the rest are accepted and mean
#                  "no pose". The numbers are per-avatar tuning
#                  (kio_avatar_settings: pose.<mode>.<control>), with the defaults
#                  there.
#   Lifetime       One session at a time, so one mode. It goes back to "idle"
#                  when a session starts and when it ends.
#
# The streamer writes the mode to a small file in shared memory and the renderer
# (a separate process in the same pod) reads it for every 200 ms chunk. "voice"
# and "detail" matter only to the engine, which lives in the streamer, so they
# are kept in that process's memory and not in the file.

from __future__ import annotations

import os
import tempfile
import time

# The Hermes HUD's display states, in its order.
MODES = ("idle", "listening", "thinking", "tool", "speaking", "waiting", "compacting", "error", "offline", "sleeping")
# The modes that can have a pose. Their controls are POSE_CONTROLS, each a setting pose.<mode>.<control>.
POSE_MODES = ("thinking", "tool", "listening", "waiting", "compacting")
# (control, label, lowest, highest, step, what it does)
POSE_CONTROLS = (
    ("gaze_x", "gaze left/right", -20.0, 20.0, 0.5, "Eyes to her left (negative) or right (positive)."),
    ("gaze_y", "gaze down/up", -20.0, 20.0, 0.5, "Eyes down (negative) or up (positive). Down reads as sleepy; up works well."),
    ("head_pitch", "head down/up (degrees)", -15.0, 15.0, 0.5, "Chin down (positive) or up (negative)."),
    ("head_yaw", "head turn (degrees)", -15.0, 15.0, 0.5, "Head turned to one side."),
    ("head_roll", "head tilt (degrees)", -15.0, 15.0, 0.5, "Head tilted towards a shoulder."),
    ("sweep", "eye sweep (reading)", 0.0, 12.0, 0.5,
     "Her eyes travel slowly across and flick back, as if reading, this far either side of the gaze above. 0 = still."),
    ("sweep_s", "sweep time (seconds)", 1.0, 10.0, 0.25, "How long one pass across and back takes."),
    # Added 2026-12-02. Each starts neutral for every mode (0, or 1 for head movement),
    # so a pose looks exactly as before until one of them is tuned.
    ("eyelids", "eyelids wide/closed", -8.0, 20.0, 0.5,
     "Lids lowered (positive) or eyes wider (negative). About 16 to 20 closes them; how far depends on the portrait. 0 = unchanged."),
    ("blink_s", "extra blink every (seconds)", 0.0, 20.0, 0.5,
     "Adds a blink of her own about this often, on top of the ones she makes anyway. 0 = none added."),
    ("nod", "nod (degrees)", 0.0, 8.0, 0.25, "A slow nod, this far either side of the head down/up above. 0 = still."),
    ("nod_s", "nod time (seconds)", 1.0, 10.0, 0.25, "How long one nod down and back up takes."),
    ("head_move", "head movement", 0.0, 2.0, 0.05,
     "Scales her own head movement while in this pose: below 1 holds her stiller, above 1 livelier. 1 = unchanged. "
     "Multiplies the avatar's Head movement gain."),
)
# Starting poses, used for every avatar until one is tuned. "thinking" is the look
# tried on the GPU on 2026-11-23 (eyes up and aside, head tilted and turned a
# little). "tool" is a sideways glance; looking down read as half-asleep there.
# "compacting" (the agent is condensing its context, which takes a while) is a
# first guess, not yet seen on the GPU: eyes up and to the other side from
# "thinking", head tilted that way, and a slow, wide sweep, as if going back over
# what was said.
POSE_DEFAULTS = {
    "thinking": {"gaze_x": 12.0, "gaze_y": 12.0, "head_pitch": -4.0, "head_yaw": 5.0, "head_roll": 5.0,
                 "sweep": 4.0, "sweep_s": 3.5},
    "tool": {"gaze_x": -12.0, "gaze_y": 3.0, "head_pitch": 0.0, "head_yaw": -5.0, "head_roll": 0.0,
             "sweep": 6.0, "sweep_s": 2.5},
    "compacting": {"gaze_x": -8.0, "gaze_y": 10.0, "head_pitch": -3.0, "head_yaw": -3.0, "head_roll": -4.0,
                   "sweep": 8.0, "sweep_s": 6.0},
}
# What a control is when a mode has no starting value for it.
CONTROL_FALLBACKS = {"sweep_s": 3.0, "nod_s": 3.0, "head_move": 1.0}

_DIR = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
_FILE = os.environ.get("KIO_AVATAR_MODE_FILE") or os.path.join(_DIR, "kio_avatar_mode")
_cache = {"mtime": None, "checked": 0.0, "mode": "idle"}


_client = {"voice": False, "detail": ""}
_DETAIL_CHARS = 80


def set_mode(mode: str, *, voice: bool | None = None, detail: str | None = None) -> str:
    """Record the mode. Raises ValueError for a name that is not in MODES.

    `voice` and `detail` are what the client sent with it; None leaves them as
    they are (the engine's own mode changes do not know either).
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; one of: {', '.join(MODES)}")
    if voice is not None:
        _client["voice"] = bool(voice)
    if detail is not None:
        _client["detail"] = " ".join(str(detail).split())[:_DETAIL_CHARS]
    tmp = f"{_FILE}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(mode)
    os.replace(tmp, _FILE)
    _cache["checked"] = 0.0
    return mode


def get_mode(max_age: float = 0.1) -> str:
    """The current mode; "idle" if none was ever set. Re-reads the file when it changes."""
    now = time.monotonic()
    if now - _cache["checked"] < max_age:
        return _cache["mode"]
    _cache["checked"] = now
    try:
        mtime = os.stat(_FILE).st_mtime_ns
    except OSError:
        _cache["mtime"], _cache["mode"] = None, "idle"
        return "idle"
    if mtime != _cache["mtime"]:
        try:
            with open(_FILE, encoding="utf-8") as f:
                mode = f.read().strip()
        except OSError:
            mode = "idle"
        _cache["mtime"], _cache["mode"] = mtime, mode if mode in MODES else "idle"
    return _cache["mode"]


def voice() -> bool:
    """Whether the client last said replies are being spoken on its device (streamer process only)."""
    return bool(_client["voice"])


def detail() -> str:
    """What the client last sent as the mode's detail, e.g. a tool's name (streamer process only)."""
    return str(_client["detail"])
