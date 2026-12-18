#!/usr/bin/env python3
"""Tests for the poses in kio_motion_tuning. Needs torch and roma, so it runs in the image's
renderer environment (at build):  .pixi/envs/renderer/bin/python src/test_pose.py"""
import math
import os
import sys
import tempfile
import types
from pathlib import Path

_tmp = tempfile.mkdtemp()
os.environ["KIO_AVATAR_SETTINGS_FILE"] = os.path.join(_tmp, "avatar_settings.json")
os.environ["KIO_AVATAR_MODE_FILE"] = os.path.join(_tmp, "mode")
sys.path.insert(0, str(Path(__file__).parent))

import roma  # noqa: E402
import torch  # noqa: E402

import kio_avatar_mode as mode  # noqa: E402
import kio_avatar_settings as settings  # noqa: E402
import kio_motion_tuning as t  # noqa: E402

N_COORDS = len(t._COORDS)
LID_L, LID_R, LOW_L, LOW_R = t._col(11, 1), t._col(15, 1), t._col(13, 1), t._col(16, 1)
SRC_R = roma.rotvec_to_rotmat(torch.tensor([[0.02, -0.03, 0.01]]))  # the portrait's own head pose
OWN = torch.tensor([0.05, 0.08, -0.02])  # her own (generated) head movement away from it, as a rotation vector
_ids = iter(range(10_000))


def fresh(**values):
    """A new avatar with these pose settings saved (keys with __ for the dots)."""
    avatar = types.SimpleNamespace(id=f"a{next(_ids)}", kp_info=types.SimpleNamespace(R=SRC_R, exp=torch.zeros(1, 21, 3)))
    if values:
        settings.save(avatar.id, {k.replace("__", "."): v for k, v in values.items()})
    return avatar


def run(avatar, seconds, m):
    """`seconds` of 200 ms chunks in mode `m`: (exp change per frame, head rotation per frame, the untouched rotation)."""
    mode.set_mode(m)
    base_r = SRC_R @ roma.rotvec_to_rotmat(OWN[None])
    exps, rots = [], []
    for _ in range(round(seconds * 5)):
        motions = types.SimpleNamespace(exp=torch.zeros(5, N_COORDS), R=base_r.repeat(5, 1, 1).clone())
        t.apply_pose(motions, avatar)
        exps.append(motions.exp)
        rots.append(motions.R)
    return torch.cat(exps), torch.cat(rots), base_r


def untouched(exp, rot, base_r):
    return bool((exp == 0).all()) and bool(torch.allclose(rot, base_r.expand_as(rot), atol=1e-7))


def own_angle(rot):
    """Her own head movement in each frame: the angle away from the portrait's pose."""
    return roma.rotmat_to_rotvec(SRC_R.transpose(-1, -2) @ rot).norm(dim=-1)


def frame_scale_test() -> None:
    """ "Size in the frame" below 1: she and her matte shrink about the bottom centre; 1 and above are left alone."""
    h, w = 72, 128
    rgb = torch.zeros(2, 3, h, w)
    rgb[:, 0] = 0.8  # she is red, everywhere her matte is
    alpha = torch.zeros(2, 1, h, w)
    alpha[:, :, 12:, 24:104] = 1.0  # a body from row 12 to the bottom edge, 80 wide, centred
    bg = torch.full((1, 3, h, w), 0.25)

    def shown(zoom):
        avatar = fresh(**({"frame__zoom": zoom} if zoom is not None else {}))
        small, matte = t.frame_scale(rgb, alpha, avatar)
        return small, matte, torch.lerp(bg, small, matte)

    for zoom in (None, 1.0, 1.8):  # untuned, 1, and above 1 (the streamer's crop): untouched, the same tensors
        small, matte, _ = shown(zoom)
        assert small is rgb and matte is alpha
    small, matte, out = shown(0.5)
    assert small.shape == rgb.shape and matte.shape == alpha.shape
    cols = (matte[0, 0, -1] > 0.5).nonzero().flatten()
    rows = (matte[0, 0, :, w // 2] > 0.5).nonzero().flatten()
    assert (int(cols[0]), int(cols[-1])) == (44, 83), cols  # half as wide, still centred
    assert (int(rows[0]), int(rows[-1])) == (42, h - 1), rows  # half as tall, still on the bottom edge
    assert torch.allclose(out[0, :, 5, 5], torch.tensor([0.25, 0.25, 0.25]))  # background where she no longer is
    assert torch.allclose(out[0, :, 60, 64], torch.tensor([0.8, 0.0, 0.0]), atol=1e-4)  # her, undarkened
    assert abs(float(matte.sum()) / float(alpha.sum()) - 0.25) < 0.02  # a quarter of the area
    _, m_low, _ = shown(0.1)  # held at the smallest allowed
    assert torch.allclose(m_low, matte)


def main() -> None:
    controls = [c[0] for c in mode.POSE_CONTROLS]
    # Every control added on 2026-12-02 starts neutral for every mode: a pose is as it was until tuned.
    for m in mode.POSE_MODES:
        for c, neutral in (("eyelids", 0.0), ("blink_s", 0.0), ("nod", 0.0), ("head_move", 1.0)):
            assert c in controls and settings.DEFAULTS[f"pose.{m}.{c}"] == neutral, (m, c)

    # No pose: a mode without one, a mode with nothing tuned, and strength 0, all leave the motion alone.
    assert untouched(*run(fresh(), 2, "idle")) and untouched(*run(fresh(), 2, "speaking"))
    assert untouched(*run(fresh(), 2, "listening"))
    assert untouched(*run(fresh(pose__strength=0.0, pose__listening__eyelids=10.0, pose__listening__blink_s=1.0), 3, "thinking"))

    # The thinking look as it always was: eyes up and aside, lids following the gaze, head turned.
    exp, rot, base_r = run(fresh(pose__thinking__sweep=0.0), 3, "thinking")
    assert abs(float(exp[-1, t._col(11, 0)]) - 12 * 0.0007) < 1e-5 and abs(float(exp[-1, LID_L]) - (-0.006)) < 1e-5
    assert not torch.allclose(rot[-1], base_r[0], atol=1e-4)

    # Eyelids: lowered by the amount asked, with the lower lids' small counter-movement, and nothing else moves.
    exp, rot, base_r = run(fresh(pose__listening__eyelids=10.0), 3, "listening")
    assert abs(float(exp[-1, LID_L]) - 0.010) < 1e-5 and abs(float(exp[-1, LID_R]) - 0.010) < 1e-5
    assert abs(float(exp[-1, LOW_L]) + 0.003) < 1e-5 and abs(float(exp[-1, LOW_R]) + 0.003) < 1e-5
    others = [i for i in range(N_COORDS) if i not in (LID_L, LID_R, LOW_L, LOW_R)]
    assert bool((exp[:, others] == 0).all()) and torch.allclose(rot, base_r.expand_as(rot), atol=1e-7)
    assert float(exp[0, LID_L]) < 0.004 < float(exp[-1, LID_L])  # eased in, not switched
    exp, _, _ = run(fresh(pose__listening__eyelids=-6.0), 3, "listening")
    assert abs(float(exp[-1, LID_L]) + 0.006) < 1e-5  # wider

    # Extra blinks: about one per interval, each closing the lids fully for a moment; none when 0.
    t._rng.seed(7)
    exp, _, _ = run(fresh(pose__listening__blink_s=2.0), 20, "listening")
    lids = exp[:, LID_L]
    peaks = int(((lids[1:-1] > lids[:-2]) & (lids[1:-1] >= lids[2:]) & (lids[1:-1] > 0.017)).sum())
    assert 7 <= peaks <= 13, peaks
    assert abs(float(lids.max()) - 0.018) < 1e-6 and float((lids > 0).float().mean()) < 0.2  # open most of the time
    # ... and they stop when the pose ends, after finishing one that is under way.
    exp, _, _ = run(fresh(pose__listening__blink_s=1.0), 3, "idle")
    assert bool((exp == 0).all())

    # Nod: the head goes down and up around the pose's pitch, by the amount asked.
    exp, rot, base_r = run(fresh(pose__waiting__nod=4.0, pose__waiting__nod_s=2.0), 8, "waiting")
    extra = roma.rotmat_to_rotvec(rot @ base_r[0].transpose(-1, -2))  # the rotation the pose put in front
    pitch = torch.rad2deg(extra[50:, 0])
    assert 3.8 < float(pitch.max()) <= 4.01 and -4.01 <= float(pitch.min()) < -3.8 and abs(float(pitch.mean())) < 0.2
    assert float(extra[50:, 1:].abs().max()) < 1e-4 and bool((exp == 0).all())

    # Head movement: 0 holds her at the portrait's own pose, 2 doubles her movement, 1 leaves it.
    _, rot, base_r = run(fresh(pose__listening__head_move=0.0), 3, "listening")
    assert float(own_angle(rot)[-1]) < 1e-4
    _, rot, _ = run(fresh(pose__listening__head_move=2.0), 3, "listening")
    assert abs(float(own_angle(rot)[-1]) - 2 * float(OWN.norm())) < 1e-4
    assert abs(float(own_angle(base_r)[0]) - float(OWN.norm())) < 1e-5

    # Leaving a pose eases everything back out.
    avatar = fresh(pose__listening__eyelids=10.0, pose__listening__head_move=0.0, pose__listening__nod=3.0)
    run(avatar, 3, "listening")
    exp, rot, base_r = run(avatar, 3, "idle")
    assert abs(float(exp[-1, LID_L])) < 1e-5 and torch.allclose(rot[-1], base_r[0], atol=1e-5)
    assert math.isclose(float(exp[0, LID_L]), 0.010 * 0.7, rel_tol=0.05)  # first frame: already on its way back
    frame_scale_test()
    print("kio_motion_tuning poses and frame scale: all tests passed")


if __name__ == "__main__":
    main()
