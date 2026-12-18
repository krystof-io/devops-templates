# Per-session video shape and size, applied in the streamer just before a frame
# is handed to the WebRTC encoder.
#
# Not upstream code. Copied to /opt/avtr-1/src/ at image build; only the streamer
# imports it (it needs numpy and PyAV, both already in that environment).
#
# The renderer always produces the full 1280x720 picture. A client that shows the
# avatar in a square or a narrow column would throw most of that away, so it can
# ask in its /offer for:
#
#   shape   "wide" (16:9, the whole picture), "square" (1:1) or "portrait" (3:4)
#   zoom    1.0 = the crop is as tall as the picture; 1.5 = two-thirds as tall,
#           closer on the face; "face" = just tall enough for the head and neck,
#           whatever size the head is in this portrait (so every avatar fills the
#           frame alike)
#   height  height in pixels of what is sent (the crop is scaled down to it;
#           never scaled up)
#
# The crop is centred on the face, using where the renderer found it when the
# portrait was registered (GET /avatar-geometry on the renderer). This saves
# network, decoding on the client and encoding work here. It does not save GPU
# time: the model renders the full picture either way.
#
# PER AVATAR, on top of that: the tuning setting "frame.zoom" (kio_avatar_settings,
# "Size in the frame"), when above 1, multiplies whatever zoom the client asked
# for, so an avatar can sit closer than the others in every client. (Below 1 is
# not done here: the crop cannot be taller than the picture, so the renderer draws
# her smaller against the background instead, kio_motion_tuning.frame_scale, and
# the crop stays what the client asked for.) It is read for
# every frame and followed live. The size of what is SENT never changes with it:
# that is fixed when the session starts, from what the client asked for, and the
# crop is scaled to it (up, if it has to be), so the encoder and the client never
# see the resolution change mid-session. The zoom stays between 1 and 4.
#
# When she is drawn smaller, the place her face is moves with her (the same scaling
# about the bottom centre), so a crop centred on the face, and the "face" zoom, stay
# on her head: a client that frames the head sees the same head, with the room the
# smaller drawing made available to zoom out into.
#
# THE CLIENT'S OWN ADJUSTMENT, on top of both (the Hermes HUD's Size and position
# sliders): "view_scale" multiplies the zoom (below 1 shows more around her, as far
# as the picture goes), and "shift_x" / "shift_y" move the crop by that part of its
# own width / height (right and down are positive), kept inside the picture. Sent
# in /offer, and again at any time over the session's /control socket, where it is
# followed at once; the size sent does not change with it either.
#
# One session at a time (see _SessionSlot), so one module-level setting is enough.
# Absent fields mean "send the picture as upstream does": wide, zoom 1, full height.

from __future__ import annotations

import av
import numpy as np

import kio_avatar_settings  # the avatar's own "frame.zoom"; standard library only
import kio_stats  # counts the frames sent, for GET /stats

SHAPES = {"wide": None, "square": 1.0, "portrait": 0.75}  # width / height; None = the picture's own

FACE_MARGIN = 1.15

_session: dict | None = None  # {"x": int, "y": int, "w": int, "h": int, "out_w": int, "out_h": int}
_requested: dict = {}
# What the session asked for, kept so the crop can follow the avatar's "frame.zoom"
# while the session runs, and the factor the crop in _session was made with.
_asked: dict | None = None
_made_with: tuple | None = None
# The client's own adjustment (see above); the neutral one changes nothing.
_NEUTRAL_VIEW = {"scale": 1.0, "x": 0.0, "y": 0.0}
_view: dict = dict(_NEUTRAL_VIEW)
# The smallest she is drawn (kio_motion_tuning.frame_scale has the same floor).
_MIN_DRAWN = 0.5


def _even(v: float) -> int:
    return max(2, int(round(v / 2.0)) * 2)


def plan(frame_w: int, frame_h: int, *, shape: str, zoom: float | str, height: int, face: dict | None,
         scale: float = 1.0, shift: tuple[float, float] = (0.0, 0.0), out: tuple[int, int] | None = None) -> dict:
    """Work out the crop rectangle and output size. Pure, so it can be tested without video.

    `scale` is a factor on the zoom (the avatar's own times the client's), `shift`
    moves the crop by that part of its width and height. `out`, when given, is the
    size to send whatever the crop turns out to be (see the notes above).
    """
    if zoom == "face":
        # The animated square plus a margin, so hair and shoulders are not cut tight.
        zoom = 1.0 / min(1.0, (face["y1"] - face["y0"]) * FACE_MARGIN) if face else 1.0
    zoom = min(max(float(zoom), 1.0), 4.0)
    zoom = min(max(zoom * float(scale), 1.0), 4.0)
    aspect = SHAPES[shape] or (frame_w / frame_h)
    h = frame_h / zoom
    w = min(h * aspect, frame_w)
    h = min(h, w / aspect) if SHAPES[shape] else h
    # Face centre, as fractions of the picture; the middle if the renderer could not say.
    cx = (face["x0"] + face["x1"]) / 2 if face else 0.5
    cy = (face["y0"] + face["y1"]) / 2 if face else 0.5
    w, h = _even(w), _even(h)
    x = min(max(cx * frame_w - w / 2 + shift[0] * w, 0), frame_w - w)
    y = min(max(cy * frame_h - h / 2 + shift[1] * h, 0), frame_h - h)
    x, y = int(x) // 2 * 2, int(y) // 2 * 2
    out_h = _even(min(max(int(height), 120), h)) if height else h
    out_w = _even(w * out_h / h)
    if out:
        out_w, out_h = out
    return {"x": x, "y": y, "w": w, "h": h, "out_w": out_w, "out_h": out_h}


def _avatar_zoom(avatar: str | None) -> float:
    """The avatar's "frame.zoom" as saved; 1 when there is no avatar or the setting cannot be read."""
    if not avatar:
        return 1.0
    try:
        return float(kio_avatar_settings.get(avatar, "frame.zoom"))
    except Exception:  # noqa: BLE001 - a size preference must never stop the picture
        return 1.0


def drawn_face(face: dict | None, drawn: float) -> dict | None:
    """Where her face is once she is drawn at `drawn` (1 or less) of her size, about the bottom centre."""
    if not face or drawn >= 0.999:
        return face
    return {"x0": 0.5 + drawn * (face["x0"] - 0.5), "x1": 0.5 + drawn * (face["x1"] - 0.5),
            "y0": 1.0 - drawn * (1.0 - face["y0"]), "y1": 1.0 - drawn * (1.0 - face["y1"])}


def _state() -> tuple:
    return (_avatar_zoom(_asked["avatar"]), _view["scale"], _view["x"], _view["y"])


def _replan() -> dict | None:
    """Make the crop for things as they are now. None when the picture goes out exactly as the renderer made it."""
    global _session, _made_with
    a = _asked
    state = _state()
    own = state[0]
    # Above 1 the avatar's own factor is a tighter crop; below 1 the renderer draws her
    # smaller (kio_motion_tuning.frame_scale) and the crop only follows where her face went.
    p = plan(a["frame_w"], a["frame_h"], shape=a["shape"], zoom=a["zoom"], height=a["height"],
             face=drawn_face(a["face"], min(1.0, max(own, _MIN_DRAWN))),
             scale=max(1.0, own) * _view["scale"], shift=(_view["x"], _view["y"]), out=a["out"])
    unchanged = (p["w"], p["h"], p["out_w"], p["out_h"]) == (a["frame_w"], a["frame_h"], a["frame_w"], a["frame_h"])
    _session, _made_with = (None if unchanged else p), state
    return _session


def _clean_view(scale: object, x: object, y: object) -> dict:
    def number(v: object, default: float, low: float, high: float) -> float:
        try:
            f = float(v)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return default
        return min(max(f, low), high) if f == f else default  # NaN: the default

    return {"scale": number(scale, 1.0, 0.25, 4.0), "x": number(x, 0.0, -1.0, 1.0), "y": number(y, 0.0, -1.0, 1.0)}


def adjust(scale: object = None, x: object = None, y: object = None) -> dict | None:
    """The client moved its own Size or position (WS /control). Followed on the next frame."""
    global _view
    _view = _clean_view(scale, x, y)
    return _replan() if _asked is not None else None


def set_session(*, shape: str | None, zoom: float | str | None, height: int | None, face: dict | None, frame_w: int, frame_h: int,
                avatar: str | None = None, view_scale: object = None, shift_x: object = None, shift_y: object = None) -> dict | None:
    """Called by /offer. Returns the plan, or None when the picture is sent unchanged.

    `avatar` is whose session it is: its "frame.zoom" is applied now and followed
    by build() while the session runs. Without it there is no per-avatar factor.
    `view_scale`, `shift_x`, `shift_y` are the client's own adjustment (see above);
    a session that does not send them starts with none.
    """
    global _requested, _asked, _view
    _requested = {"shape": shape, "zoom": zoom, "height": height}
    _asked = {"shape": shape or "wide", "zoom": zoom or 1.0, "height": height or 0, "face": face,
              "frame_w": frame_w, "frame_h": frame_h, "avatar": avatar}
    _view = _clean_view(view_scale, shift_x, shift_y)
    # What is sent is sized by the shape, zoom and height the client asked for alone, and stays that size.
    base = plan(frame_w, frame_h, shape=_asked["shape"], zoom=_asked["zoom"], height=_asked["height"], face=face)
    _asked["out"] = (base["out_w"], base["out_h"])
    return _replan()


def build(arr: np.ndarray) -> av.VideoFrame:
    """I420 picture (rows = height * 3 / 2, as the renderer sends it) -> the frame to encode."""
    kio_stats.frame()
    if _asked is not None and _asked["avatar"] and _state() != _made_with:
        _replan()  # "Size in the frame" was moved in the Tune panel
    p = _session
    if p is None:
        return av.VideoFrame.from_ndarray(arr, format="yuv420p")
    full_w = arr.shape[1]
    full_h = arr.shape[0] * 2 // 3
    x, y, w, h = p["x"], p["y"], p["w"], p["h"]
    luma = arr[:full_h]
    # The two colour planes follow the luma in the buffer, each at half the width and half the height.
    chroma = arr[full_h:].reshape(2, full_h // 2, full_w // 2)
    out = np.empty((h * 3 // 2, w), dtype=np.uint8)
    out[:h] = luma[y:y + h, x:x + w]
    out[h:] = chroma[:, y // 2:(y + h) // 2, x // 2:(x + w) // 2].reshape(h // 2, w)
    frame = av.VideoFrame.from_ndarray(out, format="yuv420p")
    if (p["out_w"], p["out_h"]) != (w, h):
        frame = frame.reformat(width=p["out_w"], height=p["out_h"], format="yuv420p")
    return frame
