"""The Tune panel's settings reach the face as they should; quiet sessions end, others do not."""
import asyncio
import os
import tempfile
import time

import flash_tuning

os.environ.update({name: str(n + 1) for n, name in enumerate(flash_tuning.KEYS.values())})
os.environ.update({name: "1" for name in flash_tuning.POSE_KEYS.values()} | {"KIO_POSE_THINKING_TILT": "6", "KIO_POSE_THINKING_SWAY": "0.5"})
os.environ.update({"KIO_FILLER_ON": "0", "KIO_FILLER_AFTER_S": "5", "KIO_FILLER_EVERY_S": "20",
                   "KIO_FILLER_THINKING": "One moment.\nLet me think.\n", "KIO_FILLER_TOOL": ""})
os.environ["KIO_AVATAR_SETTINGS_FILE"] = os.path.join(tempfile.mkdtemp(), "settings.json")
os.environ["KIO_DATA_DIR"] = tempfile.mkdtemp()
import kio_avatar_mode as mode  # noqa: E402
import kio_avatar_settings as settings  # noqa: E402
from avaturn_live_streamer.event_bus import EventBus  # noqa: E402
from avaturn_live_streamer.events import Shutdown  # noqa: E402

flash_tuning.use_deployment_values()
groups = list(dict.fromkeys(f["group"] for f in settings.SCHEMA))
assert groups == list(flash_tuning._GROUPS), groups
assert not {"llm_max_tokens", "system_prompt", "gain.head", "noise_alpha", "noise_trunc_z"} & set(settings.DEFAULTS)
assert set(mode.POSE_MODES) == set(flash_tuning.STATES) <= set(mode.MODES)
# Lines for an avatar with none of her own; her own win, and so does an emptied box.
fillers = ["filler.on", "filler.after_s", "filler.every_s", "filler.thinking", "filler.tool"]
assert [settings.get("iris", key) for key in fillers] == [False, 5, 20, "One moment.\nLet me think.", ""]
settings.save("iris", {"filler.on": True, "filler.thinking": "Stand by.", "filler.every_s": 30})
assert [settings.get("iris", key) for key in fillers] == [True, 5, 30, "Stand by.", ""]
settings.save("iris", {"filler.thinking": ""})
assert settings.get("iris", "filler.thinking") == "" and settings.get("iris", "filler.on") is False
look = flash_tuning.look("selene", "idle")
assert (look["tilt"], look["closer"]) == (0, 1), look
assert look["breath_depth"] == 1 and look["breath_seconds"] == 2 and look["size"] == 1, look
settings.save("selene", {"face.sway": 2.5, "frame.zoom": 0.7, "face.background": "library", "face.edge": 99, "face.detail": 0.5})
look = flash_tuning.look("selene", "idle")
assert (look["sway"], look["size"], look["edge"], look["detail"]) == (2.5, 0.7, 4, 0.5), look
assert flash_tuning.look("selene", "thinking") == look | {"tilt": 6, "sway": 1.25}
assert flash_tuning.look("selene", "speaking") == look
settings.save("selene", {"face.sway": 6, "pose.strength": 2, "pose.thinking.tilt": -12, "pose.thinking.sway": 3,
                         "pose.thinking.closer": 1.25, "pose.thinking.breath_seconds": 0.5})
look = flash_tuning.look("selene", "thinking")  # never more than the face service accepts
assert (look["tilt"], look["sway"], look["closer"], look["breath_seconds"]) == (-15, 10, 1.3, 2), look
settings.save("selene", {"pose.strength": 0, "pose.thinking.tilt": 9})
assert flash_tuning.look("selene", "thinking") == flash_tuning.look("selene", "idle")
settings.save("selene", {"face.background": "library"})
assert flash_tuning.background("selene", "x") == "library" and flash_tuning.background("iris", "x") == "x"
settings.save("selene", {"frame.zoom": 1.5})
assert flash_tuning.look("selene", "idle")["size"] == 1


async def session(seconds, during=None, longest=3.0):
    """How long a session with this timeout lasts, at most `longest`."""
    bus, started = EventBus(ready_timeout=5), time.monotonic()
    task = asyncio.create_task(flash_tuning.QuietTimeout(seconds).run(bus.clone(), None))
    async with bus.subscribe(Shutdown) as sub:
        bus.ready()
        end = asyncio.create_task(sub.get_next())
        while not end.done() and time.monotonic() - started < longest:
            if during:
                during()
            await asyncio.sleep(0.1)
        took, ended = time.monotonic() - started, end.done()
        if not ended:
            await bus.publish(Shutdown())
    await asyncio.wait_for(task, 2)
    return took if ended else None


async def main():
    mode.set_mode("idle", voice=False, detail="")
    quiet = await session(1)
    assert quiet and 0.9 < quiet < 1.7, quiet
    assert await session(1, flash_tuning.activity) is None
    assert await session(0) is None
    mode.set_mode("thinking", voice=False, detail="")
    assert await session(1) is None
    mode.set_mode("idle", voice=False, detail="")
    print("flash_tuning ok")


asyncio.run(main())
