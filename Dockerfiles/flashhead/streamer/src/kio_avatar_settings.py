# Per-avatar tuning settings: what exists, the allowed range of each, and the
# file they are saved in.
#
# One JSON file holds everything:  $KIO_DATA_DIR/avatar_settings.json
#
#     {
#       "selene": {"face.sway": 4.0, "filler.on": true},
#       "iris":   {"tts_voice": "iris"}
#     }
#
# Only values that differ from the defaults are stored. The file is read again when it
# changes, so an edit takes effect within a moment, mid-conversation, with no restart.
# Anything else that wants these values can GET /avatar-settings on the streamer, which
# returns them together with this schema.
#
# The face's settings are in flash_tuning.py. Standard library only.

from __future__ import annotations

import json
import os
import tempfile
import time

import flash_tuning

# (key, label, group, kind, default, min, max, step, help)
_NUM = "number"
_BOOL = "bool"
_TEXT = "text"
_LONG = "longtext"

_FIELDS: list[tuple] = [
    # --- picture: how big she is in what is sent (kio_video_shape.py, streamer side) ----
    ("frame.zoom", "Size in the frame", "Picture", _NUM, 1.0, 0.5, 3.0, 0.05,
     "How big she is in the picture. Above 1: closer (a tighter crop on her face). Below 1: further back "
     "(she is drawn smaller against the background, shoulders kept on the bottom edge). 1 = as her portrait is framed. Applies live."),
    # --- conversation (used by the local conversation engine) ------------------------
    ("vad_end_ms", "Pause before she answers (ms)", "Conversation", _NUM, 700, 200, 2500, 50,
     "How long you must be quiet before your turn is considered finished."),
    ("barge_in", "You can interrupt her", "Conversation", _BOOL, True, None, None, None,
     "Speaking while she talks cancels her reply. Turn off if her own voice from your speakers cuts her off."),
    ("barge_in_factor", "Interruption threshold", "Conversation", _NUM, 2.5, 1.0, 6.0, 0.1,
     "How much louder than normal speech detection an interruption must be."),
    ("tts_voice", "Voice", "Conversation", _TEXT, "", None, None, None,
     "Name of a voice in /models/tts-voices. Empty = the pod's default voice."),
    ("tts_style", "Voice style direction", "Conversation", _TEXT, "", None, None, None,
     "Style direction added to each sentence. VoxCPM2: free text, e.g. 'warm, amused'. Higgs: inline tags, e.g. <|emotion:amusement|>. Empty = the server's default."),
    # --- emotion tags: a mood per sentence, chosen by a separate LLM call (kio_speech_tags.py) ----
    ("tags.on", "Emotion tags", "Emotion tags", _BOOL, False, None, None, None,
     "A small LLM call picks a mood for each sentence and the voice is directed accordingly. "
     "Needs KIO_TAGS=1 and a mood table for the TTS model in the Deployment; without those this does nothing."),
    ("tags.wait_ms", "Hold the start for tagging (ms)", "Emotion tags", _NUM, 3000, 0, 8000, 100,
     "She holds the start of a reply until all of it has arrived and is tagged, at most this long; "
     "after that she starts and later sentences are tagged in batches. 0 = never hold the start."),
    # --- fillers: a short line while the agent works and she is silent (kio_fillers.py) -------
    ("filler.on", "Fillers", "Fillers", _BOOL, False, None, None, None,
     "She says a short line from the lists below when the agent has been thinking or running a tool for a while. "
     "Only when the client says replies are being spoken."),
    ("filler.after_s", "First filler after (s)", "Fillers", _NUM, 5.0, 1.0, 30.0, 0.5,
     "How long the agent must have been working, and she silent, before a filler."),
    ("filler.every_s", "Then at most every (s)", "Fillers", _NUM, 20.0, 3.0, 120.0, 1.0,
     "The shortest time between two fillers."),
    ("filler.thinking", "Lines while thinking", "Fillers", _LONG, "", None, None, None,
     "One line per row. Empty = no fillers while thinking."),
    ("filler.tool", "Lines while on a tool", "Fillers", _LONG, "", None, None, None,
     "One line per row. {tool} is replaced by the tool's name (a line with it is skipped when the name is not known). "
     "Empty = no fillers while a tool runs."),
]

_FIELDS = flash_tuning.fields(_FIELDS)
SCHEMA: list[dict] = [
    {"key": k, "label": label, "group": group, "kind": kind, "default": default,
     "min": lo, "max": hi, "step": step, "help": help_}
    for (k, label, group, kind, default, lo, hi, step, help_) in _FIELDS
]
_BY_KEY = {f["key"]: f for f in SCHEMA}
DEFAULTS: dict[str, object] = {f["key"]: f["default"] for f in SCHEMA}

def set_default(key: str, value: object) -> None:
    """Let a process replace a default with its own (the engine does this from its environment)."""
    field = _BY_KEY[key]
    field["default"] = value
    DEFAULTS[key] = value


_TEXT_LIMITS = {"tts_voice": 60, "tts_style": 200, "filler.thinking": 1500, "filler.tool": 1500}


def settings_path() -> str:
    # KIO_AVATAR_SETTINGS_FILE lets a test (or another deployment) use a different file.
    explicit = os.environ.get("KIO_AVATAR_SETTINGS_FILE")
    if explicit:
        return explicit
    storage = os.environ.get("KIO_DATA_DIR")
    if not storage:
        raise RuntimeError("KIO_DATA_DIR is not set; the image has no default for it (see kio_required_env.py)")
    return os.path.join(storage, "avatar_settings.json")


def _clean(key: str, value: object) -> object | None:
    """Validate one value against the schema. None = not acceptable, drop it."""
    field = _BY_KEY.get(key)
    if field is None:
        return None
    kind = field["kind"]
    if kind == _NUM:
        if isinstance(value, bool):
            return None
        try:
            v = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        if v != v:  # NaN
            return None
        v = min(max(v, float(field["min"])), float(field["max"]))
        return int(round(v)) if isinstance(field["default"], int) and not isinstance(field["default"], bool) else round(v, 4)
    if kind == _BOOL:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return None
    if not isinstance(value, str):
        return None
    v = value.strip()[: _TEXT_LIMITS.get(key, 200)]
    if key == "tts_voice" and v and not all(c.isalnum() or c in "-_" for c in v):
        return None
    return v


def clean_overrides(values: dict) -> dict[str, object]:
    """Keep only known keys with valid values that differ from the default."""
    out: dict[str, object] = {}
    for key, value in (values or {}).items():
        key = str(key)
        v = _clean(key, value)
        if v is not None and v != DEFAULTS[key]:
            out[key] = v
    return out


_cache: dict = {"mtime": None, "checked": 0.0, "data": {}}


def load_all(max_age: float = 0.25) -> dict[str, dict[str, object]]:
    """All avatars' overrides. Re-reads the file when it changes, at most every `max_age` seconds."""
    now = time.monotonic()
    if now - _cache["checked"] < max_age:
        return _cache["data"]
    _cache["checked"] = now
    try:
        mtime = os.stat(settings_path()).st_mtime_ns
    except OSError:
        _cache["mtime"], _cache["data"] = None, {}
        return _cache["data"]
    if mtime != _cache["mtime"]:
        try:
            with open(settings_path(), encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, ValueError):
            raw = {}
        data: dict[str, dict[str, object]] = {}
        if isinstance(raw, dict):
            for avatar, values in raw.items():
                if isinstance(values, dict):
                    data[str(avatar)] = clean_overrides(values)
        _cache["mtime"], _cache["data"] = mtime, data
    return _cache["data"]


def overrides(avatar_id: str) -> dict[str, object]:
    return load_all().get(avatar_id, {})


def effective(avatar_id: str) -> dict[str, object]:
    """Defaults with this avatar's overrides applied."""
    return {**DEFAULTS, **overrides(avatar_id)}


def get(avatar_id: str, key: str) -> object:
    return overrides(avatar_id).get(key, DEFAULTS[key])


def save(avatar_id: str, values: dict) -> dict[str, object]:
    """Replace one avatar's overrides. Other avatars are untouched. Atomic."""
    path = settings_path()
    data = {k: dict(v) for k, v in load_all(max_age=0.0).items()}
    cleaned = clean_overrides(values)
    if cleaned:
        data[avatar_id] = cleaned
    else:
        data.pop(avatar_id, None)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".avatar_settings.", suffix=".tmp", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    _cache["checked"] = 0.0  # force a re-read on next use in this process
    return cleaned
