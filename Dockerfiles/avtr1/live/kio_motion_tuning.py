# Renderer side of the per-avatar tuning settings (see kio_avatar_settings.py).
#
# Not upstream code. Copied to /opt/avtr-1/src/ at image build and called from
# two one-line patches: one in avtr1_renderer/pipeline.py, one in
# avtr1_renderer/avtr1_motion_generator.py. Needs torch and roma, so only the
# renderer environment may import it.
#
# Three kinds of adjustment, all per avatar, all read fresh for every 200 ms chunk:
#
#   1. Upstream's own motion settings (noise range/smoothness, three guidance
#      strengths), which the streamer otherwise always sends at their defaults.
#   2. Per-region guidance. The motion model's 512-wide latent is split into four
#      slices that feed head rotation, brow, eyes and mouth separately (read from
#      model.last_layer.split_sizes = [36, 109, 219, 148]). Upstream fills each
#      guidance vector with one number; here each slice gets its own multiplier.
#   3. Gains on the generated motion: head rotation, and the brow / eyes / mouth
#      expression groups, each scaled about the portrait's own value.
#   4. Poses: a glance and a head movement for what the agent is doing (thinking,
#      running a tool, listening, waiting, compacting), blended in on top, with
#      optional eyelids, extra blinks, a nod and a head-movement scale. See
#      kio_avatar_mode.py.
#   5. Size in the frame, below 1: she is drawn smaller against the background
#      (frame_scale, called from components/putback.py).

from __future__ import annotations

import dataclasses
import math
import random

import roma
import torch
import torch.nn.functional as F

import kio_avatar_mode as mode
import kio_avatar_settings as settings
from avtr1_renderer.constants import LIPSYNC_COORDS

# Latent slices of the four output heads, in model order.
_SPLIT_SIZES = (36, 109, 219, 148)
_REGION_SLICES: dict[str, slice] = {}
_start = 0
for _region, _size in zip(settings.REGIONS, _SPLIT_SIZES):
    _REGION_SLICES[_region] = slice(_start, _start + _size)
    _start += _size
_LATENT_DIM = _start  # 512

# Columns of MotionFrame.exp (which follows LIPSYNC_COORDS order) for each group.
_COORDS = list(LIPSYNC_COORDS)
_EXP_COLS = {
    "brow": [i for i, c in enumerate(_COORDS) if c < 33],          # keypoints 1, 2, 6
    "eyes": [i for i, c in enumerate(_COORDS) if 33 <= c <= 50],   # keypoints 11-16
    "mouth": [i for i, c in enumerate(_COORDS) if c >= 51],        # keypoints 17-20
}
_EYELID_COLS = [_COORDS.index(c) for c in (34, 46)]  # keypoints 11 and 15, y (found by measurement)

_OPTION_KEYS = ("noise_trunc_z", "noise_alpha", "cfg_self_audio", "cfg_other_audio", "cfg_kp")


def override_options(options, avatar):
    """RenderOptions with this avatar's saved motion settings applied."""
    saved = settings.overrides(avatar.id)
    changes = {k: float(saved[k]) for k in _OPTION_KEYS if k in saved}
    return dataclasses.replace(options, **changes) if changes else options


def guidance_vector(key: str, value: float, avatar, latent_dim: int, device) -> torch.Tensor:
    """Guidance weights for one condition: `value` everywhere, times each region's multiplier."""
    w = torch.full((latent_dim,), float(value), device=device, dtype=torch.float32)
    if latent_dim != _LATENT_DIM:
        return w  # a different model than the one these slices were read from
    saved = settings.overrides(avatar.id)
    for region, sl in _REGION_SLICES.items():
        m = saved.get(f"{key}.{region}")
        if m is not None and m != 1.0:
            w[sl] *= float(m)
    return w


def apply_gains(motions, avatar) -> None:
    """Called once per chunk from pipeline.py: the per-avatar gains, then the pose for the current mode."""
    _apply_gains(motions, avatar)
    apply_pose(motions, avatar)


def _apply_gains(motions, avatar) -> None:
    """Scale the generated motion in place, about the portrait's own pose and expression."""
    saved = settings.overrides(avatar.id)
    if not any(k.startswith("gain.") for k in saved):
        return
    kp = avatar.kp_info

    head = float(saved.get("gain.head", 1.0))
    if head != 1.0:
        # Rotation relative to the portrait's pose, scaled in axis-angle form.
        r_src = kp.R.to(motions.R.device, motions.R.dtype)  # (1, 3, 3)
        rel = r_src.transpose(-1, -2) @ motions.R  # (N, 3, 3)
        motions.R[:] = r_src @ roma.rotvec_to_rotmat(roma.rotmat_to_rotvec(rel) * head)

    # The model's expression values are in the head's own frame (exp @ R^T), so
    # that is the frame the portrait's resting values must be taken in.
    src_all = (kp.exp @ kp.R.transpose(-1, -2)).reshape(-1)[_COORDS].to(motions.exp.device, motions.exp.dtype)
    gain = torch.ones(len(_COORDS), device=motions.exp.device, dtype=motions.exp.dtype)
    for region, cols in _EXP_COLS.items():
        g = float(saved.get(f"gain.{region}", 1.0))
        if g != 1.0:
            gain[cols] *= g
    lids = float(saved.get("gain.eyelids", 1.0))
    if lids != 1.0:
        gain[_EYELID_COLS] *= lids
    if bool((gain != 1.0).any()):
        motions.exp[:] = src_all + gain * (motions.exp - src_all)


# ---- poses: what she does while the agent thinks, runs a tool, listens or waits -----
#
# kio_avatar_mode holds the contract (the mode names and the pose controls). Here a
# pose becomes offsets on the generated motion: the gaze through four of the eye
# keypoints, the head through a small extra rotation. The gaze numbers are the
# LivePortrait project's own "eyeball direction" retargeting (this renderer is of
# that family); tried on this model on 2026-11-23, where gaze up, gaze aside and the
# head offsets read clearly, gaze down read as half-closed, and its brow control did
# next to nothing (so there is none here).
#
# EYELIDS. Expression coordinates 34 and 46 (keypoints 11 and 15, y) are the upper
# lids, found by measurement (manual/avtr1/README.md, Gotchas): more positive is
# more closed, and a blink travels about 0.016 on the bundled portraits. One
# "eyelids" unit is 0.001 there, with LivePortrait's small counter-movement of the
# lower lids (keypoints 13 and 16). Not yet seen on the GPU.
#
# The renderer is stateless per chunk, but easing into a pose needs memory, so the
# pose in effect is kept here between chunks. One session at a time, so one pose.

# The values that are eased from one pose to the next, each 0 when there is no pose.
# "sweep" is how far the eyes travel in the reading motion and "nod" how far the
# head nods; their speeds (sweep_s, nod_s) and the blink interval (blink_s) are
# read as they are, not eased. "head_move" is eased as its distance from 1.
_POSE_KEYS = ("gaze_x", "gaze_y", "head_pitch", "head_yaw", "head_roll", "sweep", "eyelids", "nod", "head_move")
_NEUTRAL = {"head_move": 1.0}
_GX, _GY, _PITCH, _YAW, _ROLL, _SWEEP, _LIDS, _NOD, _MOVE = range(len(_POSE_KEYS))
_FRAME_MS = 40.0  # 25 frames a second
_pose_now = [0.0] * len(_POSE_KEYS)
_pose_avatar = ""
_sweep_phase = 0.0  # 0..1 through one pass across and back
_sweep_s = 3.0
_nod_phase = 0.0  # 0..1 through one nod down and back up
_nod_s = 3.0
# An added blink: how closed the lids are on each of its frames (about a quarter of a
# second), in parts of _BLINK_UNITS, which is enough to close them on the bundled
# portraits and on the generated ones (README, Gotchas: travel 0.016 to 0.019).
_BLINK_SHAPE = (0.45, 0.9, 1.0, 0.8, 0.4, 0.1)
_BLINK_UNITS = 18.0
_blink_wait: int | None = None  # frames until the next added blink; None = none scheduled
_blink_frame = -1  # index into _BLINK_SHAPE while one is under way, else -1
_rng = random.Random()


def _col(keypoint: int, axis: int) -> int:
    return _COORDS.index(keypoint * 3 + axis)


def reading_wave(phase: float) -> float:
    """-1..1 for a phase of 0..1: a slow, even pass across (four fifths of the time), then a quick return.

    That is how eyes move over lines of text; a plain back-and-forth at one speed
    looks like watching tennis.
    """
    phase %= 1.0
    if phase < 0.8:
        return -math.cos(math.pi * phase / 0.8)
    return math.cos(math.pi * (phase - 0.8) / 0.2)


def pose_target(avatar_id: str, current_mode: str) -> list[float]:
    """The pose this avatar should move towards in this mode: its tuned values times its strength.

    Every value is its distance from "no pose", so all zeros means none.
    """
    if current_mode not in mode.POSE_MODES:
        return [0.0] * len(_POSE_KEYS)
    strength = float(settings.get(avatar_id, "pose.strength"))
    return [strength * (float(settings.get(avatar_id, f"pose.{current_mode}.{k}")) - _NEUTRAL.get(k, 0.0)) for k in _POSE_KEYS]


def _blink_step(every_s: float) -> float:
    """Advance the added blinks by one frame; how closed they make the lids on it (0..1)."""
    global _blink_wait, _blink_frame
    if _blink_frame >= 0:  # one under way always finishes, even if the pose has ended
        closed = _BLINK_SHAPE[_blink_frame]
        _blink_frame = _blink_frame + 1 if _blink_frame + 1 < len(_BLINK_SHAPE) else -1
        return closed
    if every_s <= 0:
        _blink_wait = None
        return 0.0
    if _blink_wait is None:  # not on the beat: people do not blink like a metronome
        _blink_wait = max(1, round(max(every_s, 1.0) * _rng.uniform(0.75, 1.25) * 1000.0 / _FRAME_MS))
    _blink_wait -= 1
    if _blink_wait <= 0:
        _blink_wait, _blink_frame = None, 0
    return 0.0


def apply_pose(motions, avatar) -> None:
    """Blend the current mode's pose into the generated motion, in place, frame by frame."""
    global _pose_avatar, _sweep_phase, _sweep_s, _nod_phase, _nod_s, _blink_wait, _blink_frame
    if avatar.id != _pose_avatar:  # another avatar: start from no pose rather than the last one's
        _pose_avatar = avatar.id
        _pose_now[:] = [0.0] * len(_POSE_KEYS)
        _blink_wait, _blink_frame = None, -1
    current_mode = mode.get_mode()
    target = pose_target(avatar.id, current_mode)
    posing = current_mode in mode.POSE_MODES and float(settings.get(avatar.id, "pose.strength")) > 0
    blink_s = float(settings.get(avatar.id, f"pose.{current_mode}.blink_s")) if posing else 0.0
    if not any(target) and not any(abs(v) > 1e-3 for v in _pose_now) and blink_s <= 0 and _blink_frame < 0:
        # the next pose starts its sweep from one side and its nod from level, not mid-way
        _sweep_phase, _nod_phase, _blink_wait = 0.0, 0.0, None
        return
    if current_mode in mode.POSE_MODES:
        _sweep_s = max(float(settings.get(avatar.id, f"pose.{current_mode}.sweep_s")), 0.5)
        _nod_s = max(float(settings.get(avatar.id, f"pose.{current_mode}.nod_s")), 0.5)
    blend_ms = max(float(settings.get(avatar.id, "pose.blend_ms")), _FRAME_MS)
    step = min(1.0, _FRAME_MS / blend_ms * 3.0)  # an exponential approach, about done in blend_ms
    n = motions.exp.shape[0]
    frames = []
    for _ in range(n):
        for i, t in enumerate(target):
            _pose_now[i] += (t - _pose_now[i]) * step
        _sweep_phase = (_sweep_phase + _FRAME_MS / 1000.0 / _sweep_s) % 1.0
        _nod_phase = (_nod_phase + _FRAME_MS / 1000.0 / _nod_s) % 1.0
        frames.append([
            _pose_now[_GX] + _pose_now[_SWEEP] * reading_wave(_sweep_phase),  # the sweep rides on the gaze
            _pose_now[_GY],
            _pose_now[_PITCH] + _pose_now[_NOD] * math.sin(2.0 * math.pi * _nod_phase),  # the nod rides on the pitch
            _pose_now[_YAW],
            _pose_now[_ROLL],
            _pose_now[_LIDS] + _BLINK_UNITS * _blink_step(blink_s),
            1.0 + _pose_now[_MOVE],
        ])
    p = torch.tensor(frames, device=motions.exp.device, dtype=motions.exp.dtype)  # (n, 7)
    gx, gy = p[:, 0], p[:, 1]
    # Gaze: LivePortrait's eyeball-direction mapping onto keypoints 11, 13, 15 and 16.
    right = torch.where(gx > 0, 0.0007, 0.001)
    left = torch.where(gx > 0, 0.001, 0.0007)
    lid = -gy / 2.0 - p[:, 5]  # LivePortrait's lid value: positive opens. Ours (eyelids, blinks): positive closes.
    motions.exp[:, _col(11, 0)] += gx * right
    motions.exp[:, _col(15, 0)] += gx * left
    motions.exp[:, _col(11, 1)] += gy * -0.001 + lid * -0.001
    motions.exp[:, _col(15, 1)] += gy * -0.001 + lid * -0.001
    motions.exp[:, _col(13, 1)] += lid * 0.0003
    motions.exp[:, _col(16, 1)] += lid * 0.0003
    # Her own head movement, more or less of it: the rotation away from the portrait's pose, scaled.
    move = p[:, 6]
    if bool(((move - 1.0).abs() > 1e-4).any()):
        r_src = avatar.kp_info.R.to(motions.R.device, motions.R.dtype)  # (1, 3, 3)
        rel = r_src.transpose(-1, -2) @ motions.R  # (n, 3, 3)
        motions.R[:] = r_src @ roma.rotvec_to_rotmat(roma.rotmat_to_rotvec(rel) * move[:, None])
    # Head: a small extra rotation in front of the generated one.
    if bool((p[:, 2:5].abs() > 1e-4).any()):
        rad = torch.deg2rad(p[:, 2:5])
        pitch, yaw, roll = rad[:, 0], rad[:, 1], rad[:, 2]
        zero, one = torch.zeros_like(pitch), torch.ones_like(pitch)
        rx = torch.stack([one, zero, zero, zero, pitch.cos(), -pitch.sin(), zero, pitch.sin(), pitch.cos()], dim=1).reshape(n, 3, 3)
        ry = torch.stack([yaw.cos(), zero, yaw.sin(), zero, one, zero, -yaw.sin(), zero, yaw.cos()], dim=1).reshape(n, 3, 3)
        rz = torch.stack([roll.cos(), -roll.sin(), zero, roll.sin(), roll.cos(), zero, zero, zero, one], dim=1).reshape(n, 3, 3)
        motions.R[:] = (rz @ ry @ rx) @ motions.R


# ---- size in the frame: drawing her smaller against the background -----------------
#
# The per-avatar setting "frame.zoom" ("Size in the frame"). Above 1 is a crop, done
# by the streamer (kio_video_shape.py): closer, at no cost here. Below 1 cannot be a
# crop, because nothing lies outside the picture, so it is done here instead: she and
# her matte are scaled down about the middle of the picture's bottom edge, just before
# they are laid over the background. Her shoulders stay on the bottom edge and more of
# the background shows above and beside her. Where a portrait's shoulders run off its
# sides, the cut shows as a straight edge once she is small enough; that is the
# portrait's limit. An avatar whose portrait carries its own background (no matte)
# is left alone: there is nothing behind it to show. Called from components/putback.py.
_MIN_FRAME_SCALE = 0.5


def frame_scale(blended: torch.Tensor, alpha: torch.Tensor, avatar) -> tuple[torch.Tensor, torch.Tensor]:
    """The (N, 3, H, W) picture and its (N, 1, H, W) matte, scaled down if this avatar is set smaller than 1."""
    s = float(settings.get(avatar.id, "frame.zoom"))
    if s >= 0.999:
        return blended, alpha
    s = max(s, _MIN_FRAME_SCALE)
    n = blended.shape[0]
    # Where each output point is read from, on the -1..1 scale: the bottom centre (0, 1) stays put.
    theta = torch.tensor([[1.0 / s, 0.0, 0.0], [0.0, 1.0 / s, 1.0 - 1.0 / s]], device=blended.device, dtype=blended.dtype)
    grid = F.affine_grid(theta.unsqueeze(0).expand(n, -1, -1), list(blended.shape), align_corners=False)
    # The matte is nothing outside the picture; her colours are held at the edge so the rim does not darken.
    small = F.grid_sample(blended, grid, mode="bilinear", padding_mode="border", align_corners=False)
    matte = F.grid_sample(alpha, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return small, matte


_face_boxes: dict[str, dict | None] = {}


def face_box(avatar) -> dict | None:
    """Where the animated square (face, hair, neck) sits in the picture, as fractions of its width and height.

    Read from the transform the renderer keeps for pasting the animated crop back
    into the full picture (Avatar.M_grid maps picture coordinates to crop
    coordinates, both on a -1..1 scale). Used by the streamer to centre a
    per-session crop on the face; see kio_video_shape.py.
    """
    if avatar.id not in _face_boxes:
        try:
            m = avatar.M_grid.detach().float().cpu().reshape(2, 3)
            inv = torch.linalg.inv(m[:, :2])
            centre = -(inv @ m[:, 2])
            cx, cy = (float(centre[0]) + 1) / 2, (float(centre[1]) + 1) / 2
            hx, hy = float(inv[:, 0].norm()) / 2, float(inv[:, 1].norm()) / 2
            clamp = lambda v: round(min(max(v, 0.0), 1.0), 4)  # noqa: E731
            _face_boxes[avatar.id] = {"x0": clamp(cx - hx), "y0": clamp(cy - hy), "x1": clamp(cx + hx), "y1": clamp(cy + hy)}
        except Exception:  # noqa: BLE001 - a crop is a nicety; never fail a request over it
            _face_boxes[avatar.id] = None
    return _face_boxes[avatar.id]
