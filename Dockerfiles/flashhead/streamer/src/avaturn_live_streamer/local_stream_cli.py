# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""The web server: the page, the Hermes HUD's routes, and one session at a time.

A browser connects over WebRTC; the session runs the conversation engine
(conversation_engines/local_engine.py), asks the face service for the picture
(flash_pieces.py) and sends both.

Start: python -m avaturn_live_streamer.local_stream_cli --host ... --port ...
"""

import asyncio
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal

import httpx
import typer
import uvicorn
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from avaturn_live_streamer.core.logs import get_logger, setup_logging
from avaturn_live_streamer.settings import get_config
from avaturn_live_streamer.types import BackgroundId, RendererAvatarId
from avaturn_live_streamer.clocks import StreamClocks
from avaturn_live_streamer.config import RendererConfig
from avaturn_live_streamer.conversation_engines.builders import (
    BuiltEngine,
    EngineOptions,
    build_engine,
)
from avaturn_live_streamer.event_bus import EventBus
from avaturn_live_streamer.events import Shutdown
from avaturn_live_streamer.localrtc import (
    LocalRTC,
    LocalRTCWorklet,
    has_turn,
    resolve_ice_servers,
    serialize_ice_servers,
)


def _filter_sdp_to_relay_only(sdp: str) -> str:
    """Strip ``typ host`` and ``typ srflx`` candidate lines from an SDP answer.

    aiortc's ``RTCConfiguration`` in this version doesn't accept
    ``iceTransportPolicy``, so it always gathers all candidate types. When the
    server is on AWS behind an SG that blocks inbound UDP, the host/srflx
    candidates (private/docker IPs and the public IP) are useless to the
    browser; worse, Cloudflare TURN refuses ``CreatePermission`` for the RFC1918
    addresses and Firefox handles that by tearing down the whole TURN
    allocation -- killing the relay-relay pair too. By dropping the unusable
    candidates from the SDP we keep only the relay candidate, which the browser
    can reach via Cloudflare.
    """
    out: list[str] = []
    for line in sdp.splitlines():
        if line.startswith("a=candidate:") and (" typ host" in line or " typ srflx" in line):
            continue
        out.append(line)
    # Preserve trailing newline behavior of the original.
    return "\r\n".join(out) + ("\r\n" if sdp.endswith(("\n", "\r\n")) else "")
from avaturn_live_streamer.renderer import create_renderer_client_registry
from avaturn_live_streamer.runner import run_stream
from avaturn_live_streamer.types import PixelFormat
from avaturn_live_streamer.worklets.delayed_event import run_delayed_event_worklet
from avaturn_live_streamer.worklets.rendering import RenderingWorklet
from avaturn_live_streamer.worklets.timeout import TimeoutWorklet

_LOGGER = get_logger()

_UI_HTML_PATH = Path(__file__).parent / "local_stream_ui.html"

# ---- our additions ----------
import os as _kio_os

import flash_pieces
import flash_tuning
import kio_required_env as _kio_required  # no defaults in the image; see that module
from fastapi import WebSocket as _KioWebSocket
from fastapi import WebSocketDisconnect as _KioWsDisconnect
from fastapi.responses import Response as _KioResponse

_KIO_VENDOR_DIR = Path("/opt/streamer/vendor")
_KIO_VENDOR_FILES = {"preact.module.js", "hooks.module.js", "htm.module.js"}
# LAN-reachable address of the UDP LoadBalancer Service in front of this pod.
_KIO_PUBLIC_IP = _kio_required.text("KIO_WEBRTC_PUBLIC_IP").strip()


def _kio_rewrite_sdp(sdp: str) -> str:
    """Advertise the LoadBalancer address instead of the pod address.

    The pod's own address is not routable from the LAN. The Service forwards
    the same UDP port numbers, so only the address in each host candidate (and
    the c= lines) needs replacing. No-op when KIO_WEBRTC_PUBLIC_IP is unset.
    """
    if not _KIO_PUBLIC_IP:
        return sdp
    out: list[str] = []
    for line in sdp.splitlines():
        if line.startswith("a=candidate:") and " typ host" in line:
            parts = line.split(" ")
            if len(parts) > 5:
                parts[4] = _KIO_PUBLIC_IP
                line = " ".join(parts)
        elif line.startswith("c=IN IP4 ") and not line.startswith("c=IN IP4 0.0.0.0"):
            line = "c=IN IP4 " + _KIO_PUBLIC_IP
        out.append(line)
    return "\r\n".join(out) + "\r\n"


# Video codec to prefer when the browser offers several ("VP8", "H264" or ""
# for aiortc's default, which follows the browser's order). Desktop Chrome
# lists VP8 first; Safari lists H264 first. VP8 is the path proven here.
_KIO_VIDEO_CODEC = _kio_required.text("KIO_VIDEO_CODEC").strip()


def _kio_prefer_video_codec(sdp: str) -> str:
    """Move the preferred codec to the front of the offer's video line.

    aiortc answers in the browser's order and sends with the first codec, and it
    fixes that order while applying the offer, so the only place to express a
    preference is the offer text itself. Payload types are only reordered, never
    removed, so a browser that lacks the preferred codec is unaffected.
    """
    if not _KIO_VIDEO_CODEC:
        return sdp
    wanted = _KIO_VIDEO_CODEC.upper()
    lines = sdp.split("\r\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.startswith("m=video "):
            out.append(line)
            i += 1
            continue
        j = i + 1
        while j < len(lines) and not lines[j].startswith("m="):
            j += 1
        section = lines[i + 1 : j]
        names: dict[str, str] = {}
        apt: dict[str, str] = {}
        for l in section:
            if l.startswith("a=rtpmap:"):
                pt, _, rest = l[len("a=rtpmap:") :].partition(" ")
                names[pt] = rest.split("/")[0].upper()
            elif l.startswith("a=fmtp:") and "apt=" in l:
                pt, _, rest = l[len("a=fmtp:") :].partition(" ")
                apt[pt] = rest.split("apt=")[1].split(";")[0].strip()
        head = line.split(" ")
        pts = head[3:]
        first = [pt for pt in pts if names.get(pt) == wanted]
        first_set = set(first)
        first += [pt for pt in pts if names.get(pt) == "RTX" and apt.get(pt) in first_set]
        if first:
            order = first + [pt for pt in pts if pt not in set(first)]
            line = " ".join(head[:3] + order)
            # aiortc takes the codec order from the a=rtpmap lines, not from the
            # m= line, so move each payload type's attribute lines as well.
            per_pt: dict[str, list[str]] = {}
            others: list[str] = []
            slot = None
            for l in section:
                key = None
                for prefix in ("a=rtpmap:", "a=fmtp:", "a=rtcp-fb:"):
                    if l.startswith(prefix):
                        key = l[len(prefix) :].split(" ")[0]
                        break
                if key is not None and key in set(pts):
                    per_pt.setdefault(key, []).append(l)
                    if slot is None:
                        slot = len(others)
                else:
                    others.append(l)
            if slot is not None:
                moved = [l for pt in order for l in per_pt.get(pt, [])]
                section = others[:slot] + moved + others[slot:]
        out.append(line)
        out.extend(section)
        i = j
    return "\r\n".join(out)


# Do not let the server start the WebRTC handshake towards the browser.
#
# aiortc begins sending connectivity checks to the browser's addresses as soon
# as it has the offer, before the browser has sent anything. Behind a Kubernetes
# LoadBalancer that is harmful: the node records the exchange as one the POD
# started, so every later packet to that browser - replies included - leaves
# under the node's own address instead of the LoadBalancer address. A firewall
# that (rightly) forbids the cluster from opening connections into private
# networks then drops all of it, and the session never connects. Seen
# 2026-11-22 from a phone on WireGuard: OPNsense passed phone -> 172.16.1.180
# and blocked 172.16.1.124 -> phone.
#
# With the browser's candidates removed from the offer the server has nothing to
# call, waits (aioice patch below, up to 20 s) for the browser's first packet,
# and from then on only ever replies - which leaves as the LoadBalancer address.
# This is the only mode; there is no setting for it.
def _kio_strip_candidates(sdp: str) -> str:
    sep = chr(13) + chr(10)
    return sep.join(
        line
        for line in sdp.split(sep)
        if not line.startswith("a=candidate:") and line != "a=end-of-candidates"
    )


class _KioClientLog(BaseModel):
    ua: str = ""
    events: list[dict] = []


async def _kio_set_video_shape(avatar_id: str, body) -> None:
    """Apply the shape/zoom/height a client asked for in its offer (see kio_video_shape.py)."""
    import kio_video_shape
    from avaturn_live_streamer.constant import VIDEO_RESOLUTION

    # Asked for every session: the avatar's own "Size in the frame" may crop the
    # picture even when the client asked for nothing, and the crop is centred on the face.
    face = None
    try:
        import httpx

        async with httpx.AsyncClient(timeout=3.0) as http:
            r = await http.get(f"{_renderer_base_url()}/avatar-geometry")
            face = (r.json().get("avatars") or {}).get(avatar_id)
    except Exception as exc:  # noqa: BLE001 - centre the crop instead
        _LOGGER.warning("could not read avatar geometry; cropping around the centre", error=str(exc))
    frame_h, frame_w = VIDEO_RESOLUTION
    plan = kio_video_shape.set_session(
        shape=body.shape, zoom=body.zoom, height=body.height, face=face, frame_w=frame_w, frame_h=frame_h,
        avatar=avatar_id, view_scale=body.view_scale, shift_x=body.shift_x, shift_y=body.shift_y,
    )
    _LOGGER.info("video shape", shape=body.shape, zoom=body.zoom, height=body.height, face=face, plan=plan,
                 avatar_zoom=kio_video_shape._avatar_zoom(avatar_id), view=dict(kio_video_shape._view))


class _KioSayBody(BaseModel):
    text: str
    interrupt: bool = False
    # "say": speak the text verbatim.  "ask": treat it as something the user said
    # and let the LLM answer.
    mode: Literal["say", "ask"] = "say"


class _LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"


class _OfferBody(BaseModel):
    engine: EngineOptions
    sdp: str
    type: Literal["offer"]
    avatar_id: str
    background_id: str
    shape: Literal["wide", "square", "portrait"] | None = None
    zoom: float | Literal["face"] | None = None
    height: int | None = None
    view_scale: float | None = None
    shift_x: float | None = None
    shift_y: float | None = None


_RENDERER_MODEL = "flashhead"


def _renderer_base_url() -> str | None:
    cfg = get_config()
    rc = cfg.renderers.renderers.get(_RENDERER_MODEL)
    if rc is None or not rc.lb_or_instance_url:
        return None
    # For `single` mode this is the renderer instance itself; for `load-balanced`
    # mode it's the LB. Both serve /avatars from the renderer registry.
    return rc.lb_or_instance_url.rstrip("/")


class _SessionSlot:
    """One concurrent session at a time. Slot is released when the session task ends."""

    def __init__(self) -> None:
        self._task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()

    async def claim(self) -> None:
        async with self._lock:
            if self._task is not None and not self._task.done():
                if not _kio_required.flag("KIO_SESSION_TAKEOVER"):
                    raise HTTPException(status_code=409, detail="Another session is active")
                _LOGGER.info("new session requested; ending the one in progress")
                previous = self._task
                previous.cancel()
                await asyncio.wait({previous}, timeout=10.0)
                if not previous.done():
                    raise HTTPException(status_code=409, detail="Previous session did not stop in time")
            self._task = None

    def attach(self, task: asyncio.Task[None]) -> None:
        self._task = task
        task.add_done_callback(self._on_done)

    def _on_done(self, task: asyncio.Task[None]) -> None:
        if task is self._task:
            self._task = None
        if task.cancelled():
            _LOGGER.info("local-stream session cancelled; slot free")
            return
        if (exc := task.exception()) is not None:
            _LOGGER.error("local-stream session failed; slot free", error=str(exc), exc_info=exc)
            return
        _LOGGER.info("local-stream session ended; slot free")


async def _run_session(
    *,
    built_engine: BuiltEngine,
    peer: LocalRTC,
    avatar: str,
    background: str,
    idle_timeout: int,
    max_duration: int,
) -> None:
    cfg = get_config()
    renderer_registry = create_renderer_client_registry(cfg.renderers)
    # Build the renderer config directly — the session/avatar DB is not vendored
    # for the localrtc-only slice; `avatar` here is the renderer-side avatar id.
    renderer_config = RendererConfig(
        avatar_id=RendererAvatarId(avatar),
        background_id=BackgroundId(background),
        pixel_format=PixelFormat.YUV_I420,
        model="flashhead",
    )
    _engine_config, engine_run = built_engine
    pixel_format = renderer_config.pixel_format

    flash_pieces.new_session()
    rendering = RenderingWorklet(renderer_registry, renderer_config)
    peer_worklet = LocalRTCWorklet(peer, pixel_format)
    timeout_worklet = TimeoutWorklet(idle_timeout, max_duration)

    needs_stop = asyncio.Event()

    async def _emit_stop(bus: EventBus, _clock: StreamClocks):
        _ = _clock

        async def _set_stop():
            async with bus.subscribe(Shutdown) as sub:
                bus.ready()
                await sub.get_next()
                needs_stop.set()

        asyncio.create_task(_set_stop())
        await needs_stop.wait()
        await bus.publish(Shutdown())

    try:
        await run_stream(
            rendering.run,
            peer_worklet.run,
            run_delayed_event_worklet,
            engine_run,
            timeout_worklet.run,
            flash_tuning.QuietTimeout(_kio_required.number("KIO_QUIET_TIMEOUT")).run,
            _emit_stop,
        )
    finally:
        await peer.close()


def _make_app(
    *,
    idle_timeout: int,
    max_duration: int,
) -> FastAPI:
    app = FastAPI()
    slot = _SessionSlot()

    @app.get("/vendor/{name}")
    async def kio_vendor(name: str) -> _KioResponse:
        if name not in _KIO_VENDOR_FILES:
            raise HTTPException(status_code=404, detail="not found")
        return _KioResponse(
            content=(_KIO_VENDOR_DIR / name).read_bytes(),
            media_type="text/javascript",
            headers={"cache-control": "public, max-age=3600"},
        )

    @app.post("/say")
    async def kio_say(body: _KioSayBody) -> dict[str, object]:
        """Make the avatar speak the given text (local engine only)."""
        from avaturn_live_streamer.conversation_engines.local_engine import active_engine

        text = body.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="text is empty")
        if len(text) > 2000:
            raise HTTPException(status_code=400, detail="text too long (max 2000 characters)")
        engine = active_engine()
        if engine is None:
            raise HTTPException(status_code=409, detail="no active local-engine session")
        try:
            engine.enqueue(text, interrupt=body.interrupt, mode=body.mode)
            flash_tuning.activity()
        except asyncio.QueueFull:
            raise HTTPException(status_code=429, detail="speech queue is full") from None
        return {"queued": True, "chars": len(text), "mode": body.mode}

    @app.post("/clientlog")
    async def kio_clientlog(body: _KioClientLog) -> dict[str, bool]:
        """Browser-side diagnostics (what the page actually received and played).

        A phone has no console to read, so the page reports here and it lands in
        the pod log: `kubectl logs -n flashhead deploy/flashhead -c streamer | grep "client report"`.
        """
        for ev in body.events[:20]:
            _LOGGER.info("client report", ua=body.ua[:160], **{"c_" + str(k)[:40]: v for k, v in list(ev.items())[:24]})
        return {"ok": True}

    @app.get("/avatar-settings")
    async def kio_settings_all() -> dict[str, object]:
        """Every avatar's saved tuning, with the schema that describes each setting.

        This is the export for anything else that wants the tuned values (for
        example the Hermes HUD): `avatars` holds only what differs from
        `defaults`; `schema` gives label, range and meaning of each key.
        """
        import kio_avatar_settings as ks

        return {"file": ks.settings_path(), "defaults": ks.DEFAULTS, "avatars": ks.load_all(max_age=0.0), "schema": ks.SCHEMA}

    @app.get("/avatar-settings/{avatar_id}")
    async def kio_settings_get(avatar_id: str) -> dict[str, object]:
        import kio_avatar_settings as ks

        ks.load_all(max_age=0.0)
        return {"avatar": avatar_id, "overrides": ks.overrides(avatar_id), "values": ks.effective(avatar_id)}

    @app.put("/avatar-settings/{avatar_id}")
    async def kio_settings_put(avatar_id: str, body: dict[str, object]) -> dict[str, object]:
        """Replace one avatar's saved tuning. Takes effect within a moment, mid-session."""
        import kio_avatar_settings as ks

        if not avatar_id or len(avatar_id) > 80 or not all(c.isalnum() or c in "-_" for c in avatar_id):
            raise HTTPException(status_code=400, detail="bad avatar id")
        values = body.get("values")
        if not isinstance(values, dict):
            raise HTTPException(status_code=400, detail="body must be an object with a 'values' object")
        try:
            saved = ks.save(avatar_id, values)
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"could not write settings: {exc}") from exc
        flash_tuning.activity()
        _LOGGER.info("avatar settings saved", avatar=avatar_id, overrides=saved)
        return {"avatar": avatar_id, "overrides": saved, "values": ks.effective(avatar_id)}

    @app.get("/voices")
    async def kio_voices() -> dict[str, object]:
        """Voices the TTS server offers (asked live, cached briefly), for the tuning panel."""
        from avaturn_live_streamer.conversation_engines.local_engine import list_voices

        return await list_voices()

    @app.post("/mode")
    async def kio_mode(body: dict[str, object]) -> dict[str, object]:
        """What the agent behind the avatar is doing, so she can show it (see kio_avatar_mode.py).

        Body {"mode": "<name>"}; the names are the Hermes HUD's display states. The
        renderer blends the avatar's pose for that mode in over a moment. Two
        optional fields are for fillers (kio_fillers.py): "voice": true when replies
        are being spoken on the client's device, and "detail", the tool's name.
        Each POST replaces both; left out, they are false and "".
        """
        import kio_avatar_mode

        detail = body.get("detail")
        try:
            mode = kio_avatar_mode.set_mode(
                str(body.get("mode", "")), voice=body.get("voice") is True, detail=detail if isinstance(detail, str) else ""
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"mode": mode, "has_pose": mode in kio_avatar_mode.POSE_MODES, "voice": kio_avatar_mode.voice(),
                "detail": kio_avatar_mode.detail()}

    @app.get("/mode")
    async def kio_mode_get() -> dict[str, object]:
        """The current mode and the contract: every mode name, and which have a pose."""
        import kio_avatar_mode

        return {
            "mode": kio_avatar_mode.get_mode(0.0),
            "voice": kio_avatar_mode.voice(),
            "detail": kio_avatar_mode.detail(),
            "modes": list(kio_avatar_mode.MODES),
            "pose_modes": list(kio_avatar_mode.POSE_MODES),
        }

    @app.get("/session")
    async def kio_session() -> dict[str, object]:
        """Whether a session is running, with which avatar, and which engine mode this pod runs."""
        from avaturn_live_streamer.conversation_engines.local_engine import session_info

        return session_info()

    @app.get("/stats")
    async def kio_stats_route() -> dict[str, object]:
        """Numbers about this pod: the session, the picture's frame rate, the voice and the tagger.

        For the Hermes HUD's Vitals (as /avatar/stats on its host); see kio_stats.py for what
        each figure means. Read-only, cheap, and safe to poll every few seconds.
        """
        import kio_avatar_mode
        import kio_stats
        from avaturn_live_streamer.conversation_engines.local_engine import ENGINE_MODE

        return kio_stats.snapshot(mode=kio_avatar_mode.get_mode(0.0), engine=ENGINE_MODE)

    @app.get("/portrait/{avatar_id}")
    async def kio_portrait(avatar_id: str, mode: str = "") -> _KioResponse:
        """The avatar's picture, for a client to show as a still while there is no session.

        ?mode=<name> (kio_avatar_mode.MODES) asks for the picture of that state, such as
        sleeping.png; an avatar that has none gives its neutral one.
        """
        import kio_avatar_mode

        if not avatar_id or len(avatar_id) > 80 or not all(c.isalnum() or c in "-_" for c in avatar_id):
            raise HTTPException(status_code=400, detail="bad avatar id")
        if mode and mode not in kio_avatar_mode.MODES:
            raise HTTPException(status_code=400, detail="unknown mode")
        folder = Path(_kio_required.text("KIO_DATA_DIR")) / "avatars" / avatar_id
        picture = next((p for p in (folder / f"{mode}.png", folder / "neutral.png") if p.is_file()), None)
        if picture is None:
            raise HTTPException(status_code=404, detail="no such avatar")
        return _KioResponse(
            content=picture.read_bytes(), media_type="image/png", headers={"cache-control": "public, max-age=300"}
        )

    @app.websocket("/speak-stream")
    async def kio_speak_stream(ws: _KioWebSocket) -> None:
        """Speak text that another program supplies, as it arrives.

        The protocol follows the Hermes agent's own /api/audio/speak-stream, so a
        client can use either. Client sends {"text": "..."} pieces (raw markdown
        is fine: it is cleaned for speech here), then {"done": true}; or
        {"stop": true} to cut the speech off. An optional first frame
        {"context": "..."} gives the message this reply answers; it is never
        spoken, only shown to the emotion tagger (kio_speech_tags.py). Server sends
        {"type": "spoken", "text": ..., "mood": ...} per sentence, {"type": "start"} when the
        first of it is heard, {"type": "end"} when all of it has been played, and
        {"type": "fallback"} at once if there is no avatar session to speak
        through, so the client can use its other voice. Sound and picture go over
        the session's WebRTC connection, not this socket.
        """
        from avaturn_live_streamer.conversation_engines.local_engine import active_engine

        await ws.accept()
        engine = active_engine()
        if engine is None:
            await ws.send_json({"type": "fallback", "reason": "no avatar session is active"})
            await ws.close()
            return
        stream = engine.open_stream()

        async def _events() -> None:
            while True:
                event = await stream.events.get()
                await ws.send_json(event)
                if event.get("type") == "end":
                    return

        pump = asyncio.create_task(_events())
        finished = False
        try:
            while not pump.done():
                recv = asyncio.create_task(ws.receive_json())
                done, _pending = await asyncio.wait({recv, pump}, return_when=asyncio.FIRST_COMPLETED)
                if recv not in done:
                    recv.cancel()
                    break
                msg = recv.result()
                if not isinstance(msg, dict):
                    continue
                if msg.get("stop"):
                    engine.stop_stream(stream)
                elif msg.get("done"):
                    finished = True
                    stream.finish()
                elif isinstance(msg.get("context"), str):
                    stream.context = msg["context"][:4000]
                elif isinstance(msg.get("text"), str) and not finished:
                    stream.feed(msg["text"][:8000])
        except _KioWsDisconnect:
            engine.stop_stream(stream)  # the client went away: do not keep talking to nobody
        except Exception as exc:  # noqa: BLE001 - a malformed message ends this reply, not the session
            _LOGGER.warning("speak-stream closed on an error", error=str(exc))
            engine.stop_stream(stream)
        finally:
            pump.cancel()
            try:
                await ws.close()
            except Exception:  # noqa: BLE001 - already closed
                pass

    @app.websocket("/control")
    async def kio_control(ws: _KioWebSocket) -> None:
        """The session's control channel: what needs speed or an answer, in both directions.

        One per live session (the Hermes HUD opens it as it goes live). Server sends
        {"type": "hello", "ears": bool, "listening": bool} at once, then
        {"type": "listening", "on": bool} whenever that changes,
        {"type": "hearing", "on": bool} as speech starts and stops,
        {"type": "heard", "text": ...} with what was said, {"type": "unheard"} when it
        came to nothing, {"type": "interrupted"} when speech over her voice stopped
        her, and {"type": "end"} when the session is over; or {"type": "fallback"} at
        once if there is no session. Client sends {"listen": true|false}: whether the
        pod should hear and transcribe (hands-free). A pod without ears (KIO_EARS=0)
        says so in hello and never listens. Listening stops when this socket closes.
        Client may also send {"view": {"scale": .., "x": .., "y": ..}}: its own size and
        position of the picture (kio_video_shape.adjust), followed on the next frame.
        """
        from avaturn_live_streamer.conversation_engines.local_engine import active_engine

        await ws.accept()
        engine = active_engine()
        if engine is None:
            await ws.send_json({"type": "fallback", "reason": "no avatar session is active"})
            await ws.close()
            return
        events = engine.control_open()
        await ws.send_json({"type": "hello", "ears": engine.has_ears, "listening": engine.listening})

        async def _events() -> None:
            while True:
                event = await events.get()
                await ws.send_json(event)
                if event.get("type") == "end":
                    return

        pump = asyncio.create_task(_events())
        try:
            while not pump.done():
                recv = asyncio.create_task(ws.receive_json())
                done, _pending = await asyncio.wait({recv, pump}, return_when=asyncio.FIRST_COMPLETED)
                if recv not in done:
                    recv.cancel()
                    break
                msg = recv.result()
                if isinstance(msg, dict) and isinstance(msg.get("listen"), bool):
                    engine.set_listening(msg["listen"])
                if isinstance(msg, dict) and isinstance(msg.get("view"), dict):
                    _v = msg["view"]
                    __import__("kio_video_shape").adjust(_v.get("scale"), _v.get("x"), _v.get("y"))
        except _KioWsDisconnect:
            pass
        except Exception as exc:  # noqa: BLE001 - a malformed message ends this socket, not the session
            _LOGGER.warning("control closed on an error", error=str(exc))
        finally:
            pump.cancel()
            engine.control_close(events)
            if active_engine() is engine:
                engine.set_listening(False)  # whoever asked the pod to listen has gone
            try:
                await ws.close()
            except Exception:  # noqa: BLE001 - already closed
                pass

    @app.get("/transcript")
    async def kio_transcript() -> dict[str, object]:
        """What was heard and said recently, with per-turn timings (local engine)."""
        from avaturn_live_streamer.conversation_engines.local_engine import (
            active_engine,
            transcript_entries,
        )

        return {"active": active_engine() is not None, "entries": transcript_entries()}

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return _UI_HTML_PATH.read_text()

    @app.get("/avatars")
    async def avatars_route() -> dict[str, object]:
        """Proxy of the renderer's ``/avatars`` endpoint.

        The renderer auto-discovers loaded avatars and backgrounds at startup;
        we surface both lists to the browser so the user can pick known-good
        ids. The browser UI is solely responsible for what's selected per
        session.
        """
        base = _renderer_base_url()
        result: dict[str, object] = {"avatars": [], "backgrounds": []}
        if not base:
            result["error"] = "renderer URL not configured"
            return result
        try:
            async with httpx.AsyncClient(timeout=5.0) as http:
                r = await http.get(f"{base}/avatars")
                r.raise_for_status()
                data = r.json()
        except Exception as exc:
            _LOGGER.warning("renderer /avatars proxy failed", error=str(exc))
            result["error"] = f"renderer /avatars failed: {exc}"
            return result
        if isinstance(data, dict):
            avatars_list = data.get("avatars")
            if isinstance(avatars_list, list):
                result["avatars"] = [str(a) for a in avatars_list]
            backgrounds_list = data.get("backgrounds")
            if isinstance(backgrounds_list, list):
                result["backgrounds"] = [str(b) for b in backgrounds_list]
        return result

    @app.get("/ice-servers")
    async def ice_servers_route() -> dict[str, object]:
        servers = await resolve_ice_servers()
        # Keep iceTransportPolicy as "all" even when TURN is configured. The
        # probe established that the working pair is server-TURN-relay <->
        # browser-srflx (the browser's home public IP via STUN, reached because
        # the home router is cone NAT). Forcing relay drops srflx from the
        # browser's offer and -- combined with whatever Cloudflare TURN does
        # for relay-to-relay -- aioice never actually starts ICE checks. Letting
        # the browser advertise host + srflx + relay lets ICE pick the path
        # that's known to work.
        return {
            "iceServers": serialize_ice_servers(servers),
            "iceTransportPolicy": "all",
        }

    @app.post("/probe-offer")
    async def probe_offer(body: dict[str, str]) -> dict[str, str]:
        """ICE-only probe: negotiate a PC with policy=all and close it shortly.

        Used by the browser's connectivity check to discover whether the
        selected candidate pair is direct (host/srflx) or relayed (relay), i.e.
        whether the server is actually reachable on UDP from the browser.
        Does NOT touch the session slot or start any pipeline.
        """
        sdp = body.get("sdp")
        type_ = body.get("type")
        if not sdp or type_ != "offer":
            raise HTTPException(status_code=400, detail="missing sdp/type=offer")
        servers = await resolve_ice_servers()
        pc = RTCPeerConnection(
            configuration=RTCConfiguration(iceServers=servers),  # policy=all (default)
        )
        await pc.setRemoteDescription(
            RTCSessionDescription(sdp=_kio_strip_candidates(sdp), type=type_)
        )
        answer = await pc.createAnswer()
        assert answer is not None
        await pc.setLocalDescription(answer)

        async def _close_later() -> None:
            await asyncio.sleep(15.0)
            try:
                await pc.close()
            except Exception:
                pass

        asyncio.create_task(_close_later())
        local = pc.localDescription
        sdp_out = local.sdp
        if has_turn(servers):
            sdp_out = _filter_sdp_to_relay_only(sdp_out)
        return {"sdp": _kio_rewrite_sdp(sdp_out), "type": local.type}

    @app.post("/offer")
    async def offer(body: _OfferBody) -> dict[str, str]:
        await slot.claim()

        # Build the conversation engine up front (mints any tokens) so credential
        # / network errors surface as HTTP 4xx/5xx here instead of disappearing
        # into the fire-and-forget session task.
        try:
            from avaturn_live_streamer.conversation_engines.local_engine import set_session_avatar

            set_session_avatar(body.avatar_id.strip())
            built_engine = await build_engine(body.engine, stream_id="local")
        except HTTPException:
            raise
        except Exception as exc:
            _LOGGER.warning("engine build failed", error=str(exc))
            raise HTTPException(status_code=400, detail=f"engine build failed: {exc}") from exc

        ice_servers = await resolve_ice_servers()
        pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=ice_servers))
        peer = LocalRTC(pc)

        # Diagnostic: log the candidate types the browser actually sent us. If
        # the offer doesn't include relay candidates, the wait-for-gathering
        # change on the JS side didn't take effect.
        remote_candidate_lines = [
            line for line in body.sdp.splitlines() if line.startswith("a=candidate:")
        ]
        _LOGGER.info(
            "/offer remote candidates",
            count=len(remote_candidate_lines),
            candidates=remote_candidate_lines,
        )

        await pc.setRemoteDescription(
            RTCSessionDescription(
                sdp=_kio_strip_candidates(_kio_prefer_video_codec(body.sdp)), type=body.type
            )
        )
        answer = await pc.createAnswer()
        assert answer is not None
        await pc.setLocalDescription(answer)

        # Diagnostic: log the candidates the server gathered. If our SDP filter
        # is overly aggressive (or aiortc didn't gather any relay), we'll see it.
        local_candidate_lines = [
            line for line in pc.localDescription.sdp.splitlines() if line.startswith("a=candidate:")
        ]
        _LOGGER.info(
            "/offer local candidates",
            count=len(local_candidate_lines),
            candidates=local_candidate_lines,
        )

        chosen_avatar = body.avatar_id.strip()
        if not chosen_avatar:
            raise HTTPException(status_code=400, detail="avatar_id is required")
        chosen_background = body.background_id.strip()
        if not chosen_background:
            raise HTTPException(status_code=400, detail="background_id is required")
        await _kio_set_video_shape(chosen_avatar, body)
        __import__("kio_avatar_mode").set_mode("idle", voice=False, detail="")  # a new session starts with no pose
        task = asyncio.create_task(
            _run_session(
                built_engine=built_engine,
                peer=peer,
                avatar=chosen_avatar,
                background=chosen_background,
                idle_timeout=idle_timeout,
                max_duration=max_duration,
            )
        )
        slot.attach(task)

        local = pc.localDescription
        sdp_out = local.sdp
        if has_turn(ice_servers):
            sdp_out = _filter_sdp_to_relay_only(sdp_out)
        return {"sdp": _kio_rewrite_sdp(sdp_out), "type": local.type}

    return app


def run_local_stream(
    host: Annotated[
        str, typer.Option(help="Bind address (use 0.0.0.0 for remote/Docker)")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Local server port")] = 8081,
    idle_timeout: Annotated[int, typer.Option(help="Idle timeout (s)")] = _kio_required.number(
        "KIO_IDLE_TIMEOUT", int
    ),
    max_duration: Annotated[int, typer.Option(help="Max session duration (s)")] = _kio_required.number("KIO_MAX_SESSION", int),
    log_level: Annotated[_LogLevel, typer.Option()] = _LogLevel.INFO,
) -> None:
    """Start a local WebRTC streaming session server (aiortc-backed).

    Opens a localhost UI; pick an engine in the browser and click Start.
    Requires aiortc/av (dev dependencies). Does not use Daily.
    """
    _kio_required.check("streamer")  # every setting must come from Kubernetes
    flash_tuning.use_deployment_values()
    cfg = get_config()
    cfg.logging.level = log_level.value
    setup_logging(cfg.logging)

    # httpx logs every renderer request at INFO; demote to WARNING.
    import logging as _logging

    _logging.getLogger("httpx").setLevel(_logging.WARNING)
    _logging.getLogger("httpcore").setLevel(_logging.WARNING)

    if not _UI_HTML_PATH.exists():
        raise RuntimeError(f"UI HTML missing at {_UI_HTML_PATH}")

    app = _make_app(
        idle_timeout=idle_timeout,
        max_duration=max_duration,
    )
    _LOGGER.info("local-stream server starting", host=host, port=port)
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    print(f"Open http://{display_host}:{port}/ in your browser (or the host's reachable address).")

    uvicorn.run(app, host=host, port=port, log_level=log_level.value.lower())


if __name__ == "__main__":
    typer.run(run_local_stream)
