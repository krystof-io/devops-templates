# The Tune panel's settings for FlashHead, and the end of a session in which nothing
# happens. Standard library only.
#
# The settings are added to kio_avatar_settings, which stores them for each avatar. Their
# starting values come from Kubernetes (tune.yaml). flash_pieces.FaceClient sends them to
# the face service with every piece, so a change shows about a second later.

from __future__ import annotations

import asyncio
import time

# Setting, label, group, Kubernetes name, lowest, highest, step, help.
_NEEDS = " Needs CUTOUT=1."
_FACE = [
    ("breath_depth", "Breathing: depth", "Movement", "KIO_FACE_BREATH_DEPTH", 0, 12, 0.5,
     "How far her shoulders rise with each breath, in percent of her face's height. 0 = none."),
    ("breath_seconds", "Breathing: seconds per breath", "Movement", "KIO_FACE_BREATH_SECONDS", 3, 10, 0.25,
     "One breath, in and out. Higher is slower."),
    ("sway", "Head sway: how far", "Movement", "KIO_FACE_SWAY", 0, 6, 0.25,
     "How far her head slowly tilts to each side, in degrees. 0 = none."),
    ("sway_speed", "Head sway: speed", "Movement", "KIO_FACE_SWAY_SPEED", 0.25, 3, 0.05,
     "1 = as designed, 2 = twice as fast."),
    ("speech", "Speech strength", "Movement", "KIO_FACE_SPEECH", 0.6, 1.6, 0.05,
     "How strongly her voice moves her mouth and face. Below about 0.7 she hardly opens her mouth."),
    ("side", "Left / right", "Picture", "KIO_FACE_SIDE", -0.4, 0.4, 0.01,
     "Moves her sideways, by this share of the picture; the background stays. Where her own picture cuts her off, "
     "the cut can come into view." + _NEEDS),
    ("background_blur", "Blur", "Background", "KIO_FACE_BACKGROUND_BLUR", 0, 20, 0.5,
     "How blurred the background is, in pixels." + _NEEDS),
    ("background_brightness", "Brightness", "Background", "KIO_FACE_BACKGROUND_BRIGHTNESS", 0.2, 2, 0.05,
     "1 = as the picture is." + _NEEDS),
    ("brightness", "Her brightness", "Blending in", "KIO_FACE_BRIGHTNESS", 0.4, 1.6, 0.02,
     "Her alone, to match the light of the background. 1 = as her picture is." + _NEEDS),
    ("warmth", "Her warmth", "Blending in", "KIO_FACE_WARMTH", -1, 1, 0.05,
     "Below 0 is bluer, above 0 is more orange." + _NEEDS),
    ("saturation", "Her colour", "Blending in", "KIO_FACE_SATURATION", 0, 2, 0.05,
     "0 = black and white, 1 = as her picture is." + _NEEDS),
    ("edge", "Trim her outline", "Blending in", "KIO_FACE_EDGE", 0, 4, 0.25,
     "Pixels taken off her outline. Raise it if a rim of the old background shows; it also thins loose hair." + _NEEDS),
    ("detail", "Keep fine detail", "Blending in", "KIO_FACE_DETAIL", 0, 1, 0.05,
     "Puts back lace, loose hair and the like where they fade into the background, going by the transparency of her "
     "own picture. 0 = off. Does nothing for a picture without transparency." + _NEEDS),
]
KEYS = {f"face.{name}": env for name, _, _, env, *_ in _FACE}

# What she does while Hermes is in one of these states, on top of the settings above.
# Control, label, Kubernetes name, lowest, highest, step, help.
STATES = ("thinking", "tool", "compacting", "waiting")
_POSE = [
    ("tilt", "lean her head", "TILT", -12, 12, 0.5, "Her head leans to one side, in degrees. Below 0 is the other side."),
    ("closer", "closer", "CLOSER", 1, 1.25, 0.01, "She leans in: 1.1 = 10 % larger. 1 = as usual." + _NEEDS),
    ("sway", "head sway \u00d7", "SWAY", 0, 3, 0.05, "Times her usual head sway. Below 1 she holds still, above 1 she is livelier."),
    ("breath_depth", "breathing depth \u00d7", "BREATH_DEPTH", 0, 4, 0.1, "Times her usual depth of breath."),
    ("breath_seconds", "seconds per breath \u00d7", "BREATH_SECONDS", 0.5, 3, 0.05, "Times her usual length of a breath. Above 1 is slower."),
]
POSE_KEYS = {"pose.strength": "KIO_POSE_STRENGTH"} | {
    f"pose.{state}.{name}": f"KIO_POSE_{state.upper()}_{env}" for state in STATES for name, _, env, *_ in _POSE}
# The short lines she says while Hermes works. Kubernetes name, kind.
FILLER_KEYS = {
    "filler.on": ("KIO_FILLER_ON", "flag"), "filler.after_s": ("KIO_FILLER_AFTER_S", "number"),
    "filler.every_s": ("KIO_FILLER_EVERY_S", "number"),
    "filler.thinking": ("KIO_FILLER_THINKING", "text"), "filler.tool": ("KIO_FILLER_TOOL", "text")}
_MOST = {"sway": 10, "breath_depth": 20, "breath_seconds": 20}  # what the face service accepts (LOOK in face_server.py)
_LEAST = {"breath_seconds": 2}
_GROUPS = ("Movement", "Poses", "Picture", "Background", "Blending in", "Conversation", "Emotion tags", "Fillers")


def fields(others: list[tuple]) -> list[tuple]:
    """The other settings (kio_avatar_settings.py) and the face's, in the panel's order."""
    ours = [(f"face.{name}", label, group, "number", 0.0, lo, hi, step, text)
            for name, label, group, _, lo, hi, step, text in _FACE]
    ours.append(("face.background", "Background", "Background", "text", "", None, None, None,
                 "Empty = the one the page or the HUD asks for. \"portrait\" = the one in her own picture." + _NEEDS))
    ours.append(("pose.strength", "All poses: strength", "Poses", "number", 0.0, 0, 2, 0.05,
                 "Scales every pose at once. 0 = none: she looks the same whatever Hermes does."))
    ours += [(f"pose.{state}.{name}", f"{state.capitalize()}: {label}", "Poses", "number", 0.0, lo, hi, step, text)
             for state in STATES for name, label, _, lo, hi, step, text in _POSE]
    # The choice of background goes above its blur and brightness.
    return sorted(others + ours, key=lambda f: (_GROUPS.index(f[2]), f[0] != "face.background"))


def use_deployment_values() -> None:
    import kio_avatar_settings as settings
    import kio_required_env as env

    for key, name in (KEYS | POSE_KEYS).items():
        settings.set_default(key, env.number(name))
    for key, (name, kind) in FILLER_KEYS.items():
        # The lines without spaces around them, as the panel saves them.
        settings.set_default(key, env.text(name).strip() if kind == "text" else getattr(env, kind)(name))


def look(avatar: str, state: str) -> dict[str, float]:
    """Her settings, and the pose for what Hermes is doing."""
    import kio_avatar_settings as settings

    now = settings.effective(avatar)
    # Above 1, "Size in the frame" is a closer crop, which kio_video_shape makes.
    out = {**{key.removeprefix("face."): float(now[key]) for key in KEYS}, "size": min(1.0, float(now["frame.zoom"])),
           "tilt": 0.0, "closer": 1.0}
    if state in STATES:
        strength = float(now["pose.strength"])
        pose = {name: float(now[f"pose.{state}.{name}"]) for name, *_ in _POSE}
        out["tilt"] = min(15.0, max(-15.0, strength * pose["tilt"]))
        out["closer"] = min(1.3, 1 + strength * (pose["closer"] - 1))
        for name in _MOST:
            times = max(0.0, 1 + strength * (pose[name] - 1))
            out[name] = min(_MOST[name], max(_LEAST.get(name, 0), out[name] * times))
    return out


def background(avatar: str, asked: str) -> str:
    import kio_avatar_settings as settings

    return str(settings.get(avatar, "face.background") or asked)


# ---- the end of a quiet session

_last = 0.0


def activity() -> None:
    """She speaks, someone speaks to her, or someone changes something."""
    global _last
    _last = time.monotonic()


class QuietTimeout:
    """Ends the session after KIO_QUIET_TIMEOUT seconds without activity."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    async def run(self, bus, clocks) -> None:
        import kio_avatar_mode as mode
        from avaturn_live_streamer.core.logs import get_logger
        from avaturn_live_streamer.events import Shutdown

        activity()
        async with bus.subscribe(Shutdown) as sub:
            bus.ready()
            over = asyncio.ensure_future(sub.get_next())
            shown = mode.get_mode()
            try:
                while not over.done():
                    await asyncio.wait({over}, timeout=min(1.0, self.seconds / 4) if self.seconds else None)
                    now = mode.get_mode()
                    if now != shown or now in ("thinking", "tool", "compacting"):
                        activity()  # Hermes is at work
                        shown = now
                    if self.seconds and not over.done() and time.monotonic() - _last > self.seconds:
                        get_logger().info("nothing happened; ending the session", seconds=self.seconds)
                        await bus.publish(Shutdown(reason="user_absent_timeout"))
                        return
            finally:
                over.cancel()
