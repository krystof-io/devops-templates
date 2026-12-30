"""The Tune panel's settings reach the face as they should; quiet sessions end, others do not."""
import asyncio
import os
import tempfile
import time

import flash_tuning

os.environ.update({name: str(n + 1) for n, name in enumerate(flash_tuning.KEYS.values())})
os.environ["KIO_AVATAR_SETTINGS_FILE"] = os.path.join(tempfile.mkdtemp(), "settings.json")
os.environ["AVTR1_LOCAL_STORAGE"] = tempfile.mkdtemp()
import kio_avatar_mode as mode  # noqa: E402
import kio_avatar_settings as settings  # noqa: E402
from avaturn_live_streamer.event_bus import EventBus  # noqa: E402
from avaturn_live_streamer.events import Shutdown  # noqa: E402

flash_tuning.use_deployment_values()
groups = list(dict.fromkeys(f["group"] for f in settings.SCHEMA))
assert groups == list(flash_tuning._GROUPS), groups
assert not {"llm_max_tokens", "system_prompt", "gain.head", "noise_alpha", "noise_trunc_z"} & set(settings.DEFAULTS)
look = flash_tuning.look("selene")
assert look["breath_depth"] == 1 and look["breath_seconds"] == 2 and look["size"] == 1, look
settings.save("selene", {"face.sway": 2.5, "frame.zoom": 0.7, "face.background": "library", "face.edge": 99})
look = flash_tuning.look("selene")
assert (look["sway"], look["size"], look["edge"]) == (2.5, 0.7, 4), look
assert flash_tuning.background("selene", "x") == "library" and flash_tuning.background("iris", "x") == "x"
settings.save("selene", {"frame.zoom": 1.5})
assert flash_tuning.look("selene")["size"] == 1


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
