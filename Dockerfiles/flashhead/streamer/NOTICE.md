Required Notice: Copyright (c) 2026 Goodsize Inc. The Streamer is patent-pending. The patent license granted under the PolyForm Noncommercial License 1.0.0 is limited to noncommercial use of the Streamer in the form distributed by Goodsize Inc. and does not permit independent reimplementation or practice of the claimed inventions outside that distributed code. Commercial use requires a separate written license from Goodsize Inc. See the Patent Notice and Reservation of Rights for details.

`src/avaturn_live_streamer/` is the Avaturn Streamer, from
https://github.com/avaturn-live/avtr-1 at commit `eb1e5a89ed7bec3debe712b090efd676b3a420bd`,
**changed by us**. It may be used and shared for noncommercial purposes only: `LICENSE-STREAMER.md`
and `PATENTS.md`, which must go along with every copy.

What we changed, in short:

- `conversation_engines/local_engine.py` is ours; the engines that used OpenAI and Cartesia are gone.
- `local_stream_cli.py`, `local_stream_ui.html`: the Hermes HUD's routes, speaking typed text, the
  Tune panel, backgrounds for each avatar, no outside addresses.
- `renderer/`, `worklets/rendering.py`, `localrtc/`, `constant.py`: FlashHead's 512x512 picture in
  pieces of 24 frames, which can be cut short; no STUN or TURN servers.

`src/kio_*.py`, `src/flash_*.py`, the tests and `patch_aioice.py` are our own.
