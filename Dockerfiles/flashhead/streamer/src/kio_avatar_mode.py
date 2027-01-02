# What the agent behind the avatar is doing right now ("mode"), so the avatar can
# show it: a glance up and aside while it thinks, and so on.
#
# Standard library only.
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
#   What it does   It picks her picture, if she has one of that name, and her pose:
#                  how she leans, sways and breathes (flash_tuning.look). Only the
#                  modes in POSE_MODES have a pose. The numbers are per-avatar tuning
#                  (pose.<mode>.<control>); their starting values are in tune.yaml.
#   Lifetime       One session at a time, so one mode. It goes back to "idle"
#                  when a session starts and when it ends.
#
# The mode is kept in a small file in shared memory; "voice" and "detail" in this
# process's memory.

from __future__ import annotations

import os
import tempfile
import time

# The Hermes HUD's display states, in its order.
MODES = ("idle", "listening", "thinking", "tool", "speaking", "waiting", "compacting", "error", "offline", "sleeping")
# The modes that can have a pose: flash_tuning.py has their controls.
POSE_MODES = ("thinking", "tool", "compacting", "waiting")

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
