# The Tune panel's settings for FlashHead, and the end of a session in which nothing
# happens. Not upstream code; copied to src/ at image build. Standard library only.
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
]
KEYS = {f"face.{name}": env for name, _, _, env, *_ in _FACE}
_GROUPS = ("Movement", "Picture", "Background", "Blending in", "Conversation", "Emotion tags", "Fillers")
_THEIRS = ("Picture", "Conversation", "Emotion tags", "Fillers")  # what is kept of AVTR-1's
# Hermes writes the replies, so these would do nothing.
_HIDDEN = ("llm_max_tokens", "system_prompt")


def fields(theirs: list[tuple]) -> list[tuple]:
    """AVTR-1's settings without the ones only its face has, and FlashHead's."""
    ours = [(f"face.{name}", label, group, "number", 0.0, lo, hi, step, text)
            for name, label, group, _, lo, hi, step, text in _FACE]
    ours.append(("face.background", "Background", "Background", "text", "", None, None, None,
                 "Empty = the one the page or the HUD asks for. \"portrait\" = the one in her own picture." + _NEEDS))
    both = [f for f in theirs if f[2] in _THEIRS and f[0] not in _HIDDEN] + ours
    # The choice of background goes above its blur and brightness.
    return sorted(both, key=lambda f: (_GROUPS.index(f[2]), f[0] != "face.background"))


def use_deployment_values() -> None:
    import kio_avatar_settings as settings
    import kio_required_env as env

    for key, name in KEYS.items():
        settings.set_default(key, env.number(name))


def look(avatar: str) -> dict[str, float]:
    import kio_avatar_settings as settings

    now = settings.effective(avatar)
    # Above 1, "Size in the frame" is a closer crop, which kio_video_shape makes.
    return {**{key.removeprefix("face."): float(now[key]) for key in KEYS}, "size": min(1.0, float(now["frame.zoom"]))}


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
