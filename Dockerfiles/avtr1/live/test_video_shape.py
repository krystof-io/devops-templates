#!/usr/bin/env python3
"""Tests for kio_video_shape. Needs numpy and PyAV (the streamer environment):
    .pixi/envs/streamer/bin/python src/test_video_shape.py
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
os.environ["KIO_AVATAR_SETTINGS_FILE"] = os.path.join(tempfile.mkdtemp(), "avatar_settings.json")
import kio_avatar_settings as settings  # noqa: E402
import kio_video_shape as vs  # noqa: E402

W, H = 1280, 720
ARNOLD = {"x0": 0.285, "y0": 0.119, "x1": 0.681, "y1": 0.823}  # measured on the GPU, 2026-11-22
SELENE = {"x0": 0.267, "y0": 0.0, "x1": 0.749, "y1": 0.851}


def picture() -> np.ndarray:
    """An I420 picture whose brightness encodes the position, so a crop can be checked."""
    arr = np.zeros((H * 3 // 2, W), dtype=np.uint8)
    arr[:H] = (np.arange(W) // 8).astype(np.uint8)[None, :]  # luma: column / 8
    arr[:H] += (np.arange(H) // 180 * 40).astype(np.uint8)[:, None] % 97  # plus a step every 180 rows
    chroma = arr[H:].reshape(2, H // 2, W // 2)
    chroma[0] = (np.arange(W // 2) // 4).astype(np.uint8)[None, :]
    chroma[1] = (np.arange(H // 2) // 2).astype(np.uint8)[:, None]
    return arr


def main() -> None:
    # Nothing asked for: the picture goes out untouched.
    assert vs.set_session(shape=None, zoom=None, height=None, face=ARNOLD, frame_w=W, frame_h=H) is None
    f = vs.build(picture())
    assert (f.width, f.height) == (W, H)
    assert vs.set_session(shape="wide", zoom=1.0, height=720, face=None, frame_w=W, frame_h=H) is None

    # Square, full height, centred on the face and kept inside the picture.
    p = vs.plan(W, H, shape="square", zoom=1.0, height=0, face=ARNOLD)
    assert (p["w"], p["h"], p["y"]) == (720, 720, 0), p
    assert abs((p["x"] + 360) - 0.483 * W) <= 2, p
    p = vs.plan(W, H, shape="square", zoom=1.0, height=0, face={"x0": 0.0, "y0": 0.0, "x1": 0.1, "y1": 0.2})
    assert p["x"] == 0 and p["y"] == 0, p  # a face at the edge does not push the crop outside

    # "face": the smaller head gets the tighter crop, so both fill the frame alike.
    a = vs.plan(W, H, shape="square", zoom="face", height=540, face=ARNOLD)
    s = vs.plan(W, H, shape="square", zoom="face", height=540, face=SELENE)
    assert a["h"] < s["h"] <= H and a["w"] == a["h"], (a, s)
    assert (a["out_w"], a["out_h"]) == (540, 540) and (s["out_w"], s["out_h"]) == (540, 540), (a, s)
    assert vs.plan(W, H, shape="square", zoom="face", height=0, face=None)["h"] == H  # unknown face: no zoom

    # Portrait is 3:4; height never scales up; every number is even.
    p = vs.plan(W, H, shape="portrait", zoom=1.0, height=2000, face=SELENE)
    assert (p["w"], p["h"], p["out_w"], p["out_h"]) == (540, 720, 540, 720), p
    for shape in vs.SHAPES:
        for zoom in (1.0, 1.3, 2.7, "face"):
            for height in (0, 121, 360, 541):
                p = vs.plan(W, H, shape=shape, zoom=zoom, height=height, face=ARNOLD)
                assert all(v % 2 == 0 for v in p.values()), p
                assert 0 <= p["x"] and p["x"] + p["w"] <= W and 0 <= p["y"] and p["y"] + p["h"] <= H, p

    # The crop really is that rectangle of the picture, in all three planes.
    src = picture()
    plan = vs.set_session(shape="square", zoom=1.5, height=None, face=ARNOLD, frame_w=W, frame_h=H)
    out = vs.build(src).to_ndarray(format="yuv420p")
    x, y, w, h = plan["x"], plan["y"], plan["w"], plan["h"]
    assert out.shape == (h * 3 // 2, w), out.shape
    assert np.array_equal(out[:h], src[:H][y:y + h, x:x + w])
    want = src[H:].reshape(2, H // 2, W // 2)[:, y // 2:(y + h) // 2, x // 2:(x + w) // 2]
    assert np.array_equal(out[h:].reshape(2, h // 2, w // 2), want)

    # Scaling down gives the size asked for.
    vs.set_session(shape="square", zoom="face", height=360, face=ARNOLD, frame_w=W, frame_h=H)
    f = vs.build(src)
    assert (f.width, f.height) == (360, 360), (f.width, f.height)

    # ---- the avatar's own "Size in the frame" (frame.zoom) ----
    assert settings.DEFAULTS["frame.zoom"] == 1.0
    # An avatar that has not been tuned is exactly as before, with or without a request.
    assert vs.set_session(shape=None, zoom=None, height=None, face=ARNOLD, frame_w=W, frame_h=H, avatar="plain") is None
    a0 = vs.plan(W, H, shape="square", zoom="face", height=540, face=ARNOLD)
    assert vs.set_session(shape="square", zoom="face", height=540, face=ARNOLD, frame_w=W, frame_h=H, avatar="plain") == a0
    # The factor multiplies the client's zoom; what is sent keeps the size the client asked for.
    settings.save("arnold", {"frame.zoom": 1.25})
    p = vs.set_session(shape="square", zoom="face", height=540, face=ARNOLD, frame_w=W, frame_h=H, avatar="arnold")
    assert abs(p["h"] - a0["h"] / 1.25) <= 2 and p["w"] == p["h"] and (p["out_w"], p["out_h"]) == (540, 540), (p, a0)
    assert abs((p["x"] + p["w"] / 2) - (a0["x"] + a0["w"] / 2)) <= 2  # still centred on the face
    f = vs.build(src)
    assert (f.width, f.height) == (540, 540)
    # Moved while the session runs: the crop follows on the next frame, the size sent does not change.
    settings.save("arnold", {"frame.zoom": 1.6})
    f = vs.build(src)
    assert abs(vs._session["h"] - a0["h"] / 1.6) <= 2 and (f.width, f.height) == (540, 540), vs._session
    # Below 1 the renderer draws her smaller, about the bottom centre. Her face moves with her,
    # so the "face" crop stays on her head: tighter, lower, and the same size is sent.
    settings.save("arnold", {"frame.zoom": 0.6})
    f = vs.build(src)
    small = vs.drawn_face(ARNOLD, 0.6)
    assert abs((small["y1"] - small["y0"]) - 0.6 * (ARNOLD["y1"] - ARNOLD["y0"])) < 1e-9 and small["y1"] > ARNOLD["y1"]
    p = vs._session
    assert abs(p["h"] - a0["h"] * 0.6) <= 2 and (f.width, f.height) == (540, 540), (p, a0)
    assert abs((p["y"] + p["h"] / 2) - (small["y0"] + small["y1"]) / 2 * H) <= 2  # centred on where her face now is
    assert vs.drawn_face(ARNOLD, 1.0) == ARNOLD and vs.drawn_face(None, 0.6) is None

    # ---- the client's own adjustment (the HUD's Size and position), in /offer and live ----
    # Size below 1 shows more around her: with her drawn at 0.6, 0.6 again is the crop an untuned avatar gets.
    p = vs.adjust(scale=0.6)
    assert abs(p["h"] - a0["h"]) <= 2 and (p["out_w"], p["out_h"]) == (540, 540), (p, a0)
    f = vs.build(src)
    assert (f.width, f.height) == (540, 540)
    settings.save("arnold", {})
    vs.build(src)
    # Position: by a part of the crop's own size, and never outside the picture.
    vs.adjust()
    assert vs._session == a0
    p = vs.adjust(x=0.1, y=-0.05)
    assert abs((p["x"] - a0["x"]) - 0.1 * a0["w"]) <= 2 and abs((a0["y"] - p["y"]) - 0.05 * a0["h"]) <= 2, (p, a0)
    assert (p["w"], p["h"]) == (a0["w"], a0["h"])
    p = vs.adjust(x=1.0, y=1.0)
    assert p["x"] + p["w"] == W and p["y"] + p["h"] == H
    p = vs.adjust(scale=2.0)  # closer; what is sent stays the size the client asked for
    assert abs(p["h"] - a0["h"] / 2) <= 2 and (p["out_w"], p["out_h"]) == (540, 540)
    assert vs.adjust(scale="x", x=None, y=float("nan")) == a0  # nonsense is the neutral adjustment
    # Sent with the offer, it is in effect from the first frame; a session that sends none starts with none.
    p = vs.set_session(shape="square", zoom="face", height=540, face=ARNOLD, frame_w=W, frame_h=H, avatar="arnold",
                       view_scale=1.5, shift_x=0.0, shift_y=0.1)
    assert abs(p["h"] - a0["h"] / 1.5) <= 2 and p["y"] > a0["y"] and (p["out_w"], p["out_h"]) == (540, 540)
    assert vs.set_session(shape="square", zoom="face", height=540, face=ARNOLD, frame_w=W, frame_h=H, avatar="arnold") == a0
    vs.build(src)
    assert vs._session == a0
    # A client that asked for nothing (the test page): above 1 zooms in on the face at the full size, below 1 does nothing.
    settings.save("arnold", {"frame.zoom": 2.0})
    p = vs.set_session(shape=None, zoom=None, height=None, face=ARNOLD, frame_w=W, frame_h=H, avatar="arnold")
    assert (p["w"], p["h"], p["out_w"], p["out_h"]) == (640, 360, W, H), p
    assert abs((p["x"] + 320) - 0.483 * W) <= 2 and abs((p["y"] + 180) - 0.471 * H) <= 2, p
    f = vs.build(src)
    assert (f.width, f.height) == (W, H)
    settings.save("arnold", {"frame.zoom": 0.6})
    f = vs.build(src)
    assert vs._session is None and (f.width, f.height) == (W, H)
    settings.save("arnold", {"frame.zoom": 3.0})  # with a client zoom of 2 that would be 6: held at 4
    p = vs.set_session(shape="wide", zoom=2.0, height=None, face=ARNOLD, frame_w=W, frame_h=H, avatar="arnold")
    assert p["h"] == H // 4 and (p["out_w"], p["out_h"]) == (640, 360), p
    settings.save("arnold", {})

    vs.set_session(shape=None, zoom=None, height=None, face=None, frame_w=W, frame_h=H)
    print("kio_video_shape: all tests passed")


if __name__ == "__main__":
    main()
