# Every runtime setting of the live pod, and the rule that none of them has a
# default inside the image: each must be passed in by Kubernetes, or the pod
# refuses to start and says which ones are missing.
#
# Standard library only.
#
# "Set" means present in the environment and non-empty, except for the few in
# ALLOW_EMPTY where empty is a real choice (KIO_VIDEO_CODEC="" follows the browser).
# Three groups are asked for only when they apply: the engine's own LLM
# (KIO_ENGINE="conversation"), its ears - speech-to-text and turn-taking -
# (KIO_ENGINE="conversation", or "text-in" with KIO_EARS="1"), and the emotion
# tagger's settings (KIO_TAGS="1").
# check() is called once at start-up.

from __future__ import annotations

import json
import os

import kio_speech_tags as _tags  # standard library only, like this module

_STR, _INT, _FLOAT, _FLAG, _JSON = "text", "integer", "number", '"0" or "1"', "JSON object"

# name -> (kind, what it is)
REQUIRED: dict[str, tuple[str, str]] = {
    # what this deployment is
    "KIO_ENGINE": (_STR, '"conversation" (own speech-to-text and LLM) or "text-in" (another program supplies the words)'),
    "KIO_EARS": (_FLAG, '"1" = this pod hears: it detects speech on the microphone and transcribes it. '
                        'A "conversation" pod always does (must be "1"); for "text-in" it is the hands-free choice'),
    # process wiring
    "STREAMER_HOST": (_STR, "address the page/signalling server binds to"),
    "STREAMER_PORT": (_INT, "port the page/signalling server listens on"),
    "RENDERERS__RENDERERS__FLASHHEAD__MODE": (_STR, '"single": one face service'),
    "RENDERERS__RENDERERS__FLASHHEAD__LB_OR_INSTANCE_URL": (_STR, "address of the face service"),
    "KIO_RENDER_AHEAD_S": (_FLOAT, "how long before it is shown each piece is asked for"),
    # storage and Hugging Face posture
    "KIO_DATA_DIR": (_STR, "directory holding avatars/ and avatar_settings.json"),
    # WebRTC. There are no STUN/TURN settings: the streamer is patched to use none.
    "KIO_WEBRTC_PUBLIC_IP": (_STR, "LoadBalancer address advertised to browsers for media"),
    "KIO_WEBRTC_UDP_PORTS": (_STR, 'UDP port range for media, e.g. "40000-40009"; must match the Service'),
    "KIO_VIDEO_CODEC": (_STR, '"VP8", "H264" or "" to follow the browser\'s order'),
    "KIO_READY_TIMEOUT": (_FLOAT, "seconds a new session may take to connect, and to wait for the browser's first packet"),
    "KIO_IDLE_TIMEOUT": (_INT, "seconds without anyone connected before a session is ended"),
    "KIO_QUIET_TIMEOUT": (_FLOAT, "seconds in which nothing happens before a session is ended; 0 = never"),
    "KIO_MAX_SESSION": (_INT, "longest time a session may last, in seconds"),
    "KIO_FACE_BREATH_DEPTH": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_FACE_BREATH_SECONDS": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_FACE_SWAY": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_FACE_SWAY_SPEED": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_FACE_SPEECH": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_FACE_SIDE": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_FACE_BACKGROUND_BLUR": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_FACE_BACKGROUND_BRIGHTNESS": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_FACE_BRIGHTNESS": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_FACE_WARMTH": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_FACE_SATURATION": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_FACE_EDGE": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_FACE_DETAIL": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_STRENGTH": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_THINKING_TILT": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_THINKING_CLOSER": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_THINKING_SWAY": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_THINKING_BREATH_DEPTH": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_THINKING_BREATH_SECONDS": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_TOOL_TILT": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_TOOL_CLOSER": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_TOOL_SWAY": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_TOOL_BREATH_DEPTH": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_TOOL_BREATH_SECONDS": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_COMPACTING_TILT": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_COMPACTING_CLOSER": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_COMPACTING_SWAY": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_COMPACTING_BREATH_DEPTH": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_COMPACTING_BREATH_SECONDS": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_WAITING_TILT": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_WAITING_CLOSER": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_WAITING_SWAY": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_WAITING_BREATH_DEPTH": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_POSE_WAITING_BREATH_SECONDS": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),
    "KIO_FILLER_ON": (_FLAG, "starting value of a Fillers setting: tune.yaml"),
    "KIO_FILLER_AFTER_S": (_FLOAT, "starting value of a Fillers setting: tune.yaml"),
    "KIO_FILLER_EVERY_S": (_FLOAT, "starting value of a Fillers setting: tune.yaml"),
    "KIO_FILLER_THINKING": (_STR, "starting value of a Fillers setting: tune.yaml"),
    "KIO_FILLER_TOOL": (_STR, "starting value of a Fillers setting: tune.yaml"),
    "KIO_SESSION_TAKEOVER": (_FLAG, '"1" = a new session ends the running one'),
    # text-to-speech
    "KIO_TTS_URL": (_STR, "OpenAI-style /v1/audio/speech endpoint"),
    "KIO_TTS_MODEL": (_STR, "TTS model name"),
    "KIO_TTS_VOICE": (_STR, "voice used when an avatar has none saved"),
    "KIO_TTS_SAMPLE_RATE": (_INT, "sample rate of the raw audio the model streams (VoxCPM2 48000, Higgs/OmniVoice 24000)"),
    "KIO_TTS_EXTRA_JSON": (_JSON, 'extra fields for every TTS request, "{}" for none'),
    "KIO_TTS_STYLE_TEMPLATE": (_STR, "how a style direction is joined to the text, using {style} and {text}"),
    # emotion tags (kio_speech_tags.py). The KIO_TAG_* ones are needed only when KIO_TAGS is "1".
    "KIO_TAGS": (_FLAG, '"1" = this pod can tag sentences with a mood (each avatar still switches it on); "0" = never'),
    "KIO_TAG_URL": (_STR, "OpenAI-style /v1/chat/completions endpoint of the tagger LLM"),
    "KIO_TAG_MODEL": (_STR, "tagger model name"),
    "KIO_TAG_API_KEY": (_STR, 'bearer token for the tagger; "" if it needs none'),
    "KIO_TAG_EXTRA_JSON": (_JSON, 'extra fields for every tagger request, "{}" for none'),
    "KIO_TAG_TIMEOUT_S": (_FLOAT, "seconds one tagger call may take before its sentences go untagged"),
    "KIO_TAG_PROMPT": (_STR, "system prompt for the tagger; {moods} is replaced by the mood names of KIO_TAG_MAP_JSON, "
                              'each with its "when" note in parentheses where it has one'),
    "KIO_TAG_MAP_JSON": (_JSON, 'the moods and how each is rendered: mood name -> direction for the TTS model in use, as text or as '
                                 '{"say": direction, "when": guidance for the tagger}. Its names are the only list of moods '
                                 '("neutral" is always one); "{}" means tags have no effect'),
    "KIO_TAG_JOIN": (_STR, 'text between an avatar\'s own style and the mood\'s direction ("" for Higgs tags, ", " for VoxCPM2)'),
    # speech-to-text
    "KIO_STT_URL": (_STR, "OpenAI-style /v1/audio/transcriptions endpoint"),
    "KIO_STT_MODEL": (_STR, "speech-to-text model name"),
    # LLM
    "KIO_LLM_URL": (_STR, "OpenAI-style /v1/chat/completions endpoint"),
    "KIO_LLM_MODEL": (_STR, "LLM model name"),
    "KIO_LLM_API_KEY": (_STR, 'bearer token for the LLM; "" if it needs none'),
    "KIO_LLM_EXTRA_JSON": (_JSON, 'extra fields for every chat request, "{}" for none'),
    "KIO_LLM_MAX_TOKENS": (_INT, "reply length limit"),
    "KIO_SYSTEM_PROMPT": (_STR, "persona prompt used when an avatar has none saved"),
    "KIO_HISTORY_TURNS": (_INT, "number of past messages sent with each request"),
    # end-of-speech detection
    "KIO_VAD_MIN_RMS": (_FLOAT, "loudness below which nothing counts as speech"),
    "KIO_VAD_FLOOR_FACTOR": (_FLOAT, "speech threshold as a multiple of the background level"),
    "KIO_VAD_START_MS": (_INT, "loud for this long = speech started"),
    "KIO_VAD_END_MS": (_INT, "quiet for this long = the turn is over"),
    "KIO_VAD_MIN_SPEECH_MS": (_INT, "shorter bursts are ignored"),
    "KIO_VAD_MAX_SPEECH_S": (_FLOAT, "longest single utterance"),
    "KIO_BARGE_IN": (_FLAG, '"1" = speaking over the avatar interrupts it'),
    "KIO_BARGE_IN_FACTOR": (_FLOAT, "how much louder an interruption must be"),
    "KIO_BARGE_IN_START_MS": (_INT, "how long an interruption must last"),
}

ENGINES = ("conversation", "text-in")
# Needed only when KIO_ENGINE is "conversation": the engine's own LLM.
CONVERSATION_ONLY = {n for n in REQUIRED if n.startswith("KIO_LLM_")} | {"KIO_SYSTEM_PROMPT", "KIO_HISTORY_TURNS"}
# Needed when the pod hears: a "conversation" pod, or a "text-in" pod with
# KIO_EARS="1" (hands-free: it transcribes what is said and hands the words to
# the client, which has the brain). Speech-to-text and turn-taking.
EARS_ONLY = {n for n in REQUIRED if n.startswith(("KIO_STT_", "KIO_VAD_", "KIO_BARGE_IN"))}

# Needed only when KIO_TAGS is "1". Deliberately not named KIO_LLM_*: a "text-in"
# deployment has no LLM of its own but may still tag.
TAGS_ONLY = {n for n in REQUIRED if n.startswith("KIO_TAG_")}

# Settings where an empty value is a deliberate choice. Everything else must be non-empty.
ALLOW_EMPTY = {"KIO_FILLER_THINKING", "KIO_FILLER_TOOL", "KIO_VIDEO_CODEC", "KIO_LLM_API_KEY", "KIO_WEBRTC_PUBLIC_IP", "KIO_TAG_API_KEY", "KIO_TAG_JOIN"}

# Read if present; each has a behaviour, not a value, when absent.
OPTIONAL: dict[str, str] = {
    "KIO_TTS_VOICES_URL": "voice-list endpoint; when absent it is derived from KIO_TTS_URL and KIO_TTS_MODEL",
    "KIO_AVATAR_SETTINGS_FILE": "settings file path; when absent it is KIO_DATA_DIR/avatar_settings.json",
}


class MissingSettings(SystemExit):
    pass


def get(name: str) -> str | None:
    """The raw value, or None if Kubernetes did not pass it. Never a default."""
    if name not in REQUIRED and name not in OPTIONAL:
        raise KeyError(f"{name} is not a declared setting (add it to kio_required_env.py)")
    return os.environ.get(name)


def text(name: str) -> str:
    return get(name) or ""


def number(name: str, cast=float):
    """Parsed value; 0 when unset or unparsable. check() has already refused to start in that case."""
    try:
        return cast(get(name))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return cast(0)


def flag(name: str) -> bool:
    return get(name) == "1"


def obj(name: str) -> dict:
    try:
        value = json.loads(get(name) or "")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def problems() -> list[str]:
    out: list[str] = []
    engine = os.environ.get("KIO_ENGINE")
    if engine is not None and engine not in ENGINES:
        out.append(f"  KIO_ENGINE: {engine!r} is not one of {', '.join(ENGINES)}")
    if engine == "conversation" and os.environ.get("KIO_EARS") == "0":
        out.append('  KIO_EARS: "0" with KIO_ENGINE="conversation"; that engine always hears, so say "1"')
    for name, (kind, what) in REQUIRED.items():
        if engine == "text-in" and name in CONVERSATION_ONLY:
            continue
        if engine == "text-in" and name in EARS_ONLY and os.environ.get("KIO_EARS") != "1":
            continue
        if name in TAGS_ONLY and os.environ.get("KIO_TAGS") != "1":
            continue
        raw = os.environ.get(name)
        if raw is None:
            out.append(f"  {name}: not set  ({what})")
            continue
        if raw == "" and name not in ALLOW_EMPTY:
            out.append(f"  {name}: set but empty  ({what})")
            continue
        try:
            if kind == _INT:
                int(raw)
            elif kind == _FLOAT:
                float(raw)
            elif kind == _FLAG and raw not in ("0", "1"):
                raise ValueError
            elif kind == _JSON and not isinstance(json.loads(raw), dict):
                raise ValueError
        except ValueError:
            out.append(f"  {name}: {raw!r} is not a valid {kind}  ({what})")
            continue
        if name == "KIO_TAG_MAP_JSON":
            out.extend(f"  {name}: {bad}" for bad in _tags.map_problems(json.loads(raw)))
    return out


def check(who: str) -> None:
    """Refuse to start unless every setting was passed in and parses."""
    bad = problems()
    if bad:
        raise MissingSettings(
            f"{who}: refusing to start. This image has no built-in defaults; every setting must be "
            f"passed in by Kubernetes (manual/flashhead: deployment.yaml, voice.yaml and tune.yaml).\n"
            f"{len(bad)} problem(s):\n" + "\n".join(bad)
        )
