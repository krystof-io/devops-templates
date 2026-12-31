"""FlashHead as a face service: speech in, video frames out, one piece at a time.

Plain HTTP on this pod only. The streamer (../streamer) is the client.

  GET  /health    200 once the model is compiled
  GET  /avatars   {"avatars": [...], "backgrounds": ["portrait", ...]}
  GET  /avatar-geometry   which part of the picture to show: all of it
  POST /render?avatar=ID&mode=MODE&look=JSON[&background=B][&session=S&keep=K]
       body: 16 kHz mono int16, exactly one piece (X-Piece-Samples in every reply)
       reply: the piece's frames, I420, back to back; X-Session names the session

Without `session` a new session starts, and any other ends. `keep` says how many frames
of the previous piece were shown; the rest is forgotten and this piece continues from
there. That is how a reply can start, or stop, in the middle of a piece.

AVATARS_DIR holds one folder per avatar:

  selene/neutral.png     required
  selene/thinking.png    optional, one for each mode name (listening, tool, ...)

It is read again whenever a session starts, so pictures can be added at any time.
FlashHead checks its picture for every piece it makes: posing that picture makes the
avatar breathe and sway, and swapping it changes her expression.

FlashHead draws the background too, and it moves with her. With CUTOUT=1 she is cut out of
every frame and laid over a background that keeps still. `background` names it:
BACKGROUNDS_DIR/<name>.png, or "portrait" for the one in her own neutral picture, with the
place where she stands filled in. An unknown name also gives "portrait".
The cutout can take lace, loose hair or a helmet's plume for background. Where a picture has
transparency of its own, `detail` puts back what that says is hers (Guide).

`look` is how she moves and looks, every value in LOOK below. It and `background` can change
with every piece.
"""
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

log = logging.getLogger("face")
SETTINGS = ("FACE_PORT", "AVATARS_DIR", "FLASHHEAD_REPO", "FLASHHEAD_CKPT_DIR", "FLASHHEAD_WAV2VEC_DIR",
            "FLASHHEAD_MODEL_TYPE", "FLASHHEAD_LOSSY_ACCEL", "FLASHHEAD_SEED", "FLASHHEAD_LEAD_IN_PIECES",
            "FLASHHEAD_WARMUP_IMAGE", "CUTOUT", "CUTOUT_REPO", "CUTOUT_WEIGHTS", "BACKGROUNDS_DIR",
            # read by PyTorch, CUDA and Hugging Face's libraries
            "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH", "PYTORCH_CUDA_ALLOC_CONF", "HF_HUB_OFFLINE", "HOME")
NAME = re.compile(r"[A-Za-z0-9_-]{1,80}")
OWN = "portrait"  # the background of the avatar's own picture
# name -> (what leaves her picture as FlashHead makes it, lowest, highest)
LOOK = {
    "breath_depth": (0, 0, 20),       # how far the shoulders rise, in percent of her face's height
    "breath_seconds": (4, 2, 20),     # one breath, in and out
    "sway": (0, 0, 10),               # how far her head tilts to each side, in degrees
    "sway_speed": (1, 0.1, 5),
    "tilt": (0, -15, 15),             # her head leans to one side and stays there, in degrees
    "speech": (1, 0, 3),              # how strongly her voice moves her mouth and face
    # The rest needs CUTOUT=1.
    "size": (1, 0.3, 1),              # drawn smaller, about the middle of the bottom edge
    "closer": (1, 1, 1.3),            # drawn larger, about her face, on top of `size`
    "side": (0, -0.5, 0.5),           # moved to the right, by this share of the picture
    "background_blur": (0, 0, 40),    # pixels
    "background_brightness": (1, 0, 3),
    "brightness": (1, 0, 3),          # hers
    "warmth": (0, -1, 1),
    "saturation": (1, 0, 3),
    "edge": (0, 0, 8),                # pixels taken off her outline
    "detail": (0, 0, 1),              # how much of what only her picture's transparency shows is put back
}
AS_MADE = {name: value[0] for name, value in LOOK.items()}
# These change gradually, by at most this much in a second: she moves, and does not jump.
GRADUAL = {"breath_depth": 4, "sway": 3, "tilt": 4, "closer": 0.04}


def read_look(text):
    given = json.loads(text)
    if not isinstance(given, dict) or set(given) != set(LOOK):
        raise ValueError(f"look must have exactly these values: {', '.join(LOOK)}")
    look = {}
    for name, (_, low, high) in LOOK.items():
        value = float(given[name])
        if not low <= value <= high:
            raise ValueError(f"look: {name} must be {low} to {high}")
        look[name] = value
    return look


def ramp(x, start, end):
    """0 before start, 1 after end, smooth between."""
    x = np.clip((x - start) / (end - start), 0, 1)
    return x * x * (3 - 2 * x)


def middle_square(path, side):
    """The middle of a picture file, as side x side RGB."""
    pixels = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if pixels is None:
        raise ValueError(f"cannot read {path}")
    h, w = pixels.shape[:2]
    if h != w:
        log.warning("%s is %dx%d, not square: using its middle", path, w, h)
    return np.ascontiguousarray(resized_middle(pixels, side)[..., ::-1])


def resized_middle(pixels, side):
    h, w = pixels.shape[:2]
    s = min(h, w)
    pixels = pixels[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
    return cv2.resize(pixels, (side, side), interpolation=cv2.INTER_AREA)


def transparency(path, side):
    """The same square of the picture's own transparency: 1 = her, 0 = not. None if it says nothing."""
    pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.ndim != 3 or pixels.shape[2] != 4:
        return None
    own = resized_middle(pixels[..., 3], side).astype(np.float32) / np.iinfo(pixels.dtype).max
    return own if 0.02 < (own > 0.5).mean() < 0.98 else None


def fill(pixels, known):
    """Fill what is not known (0) smoothly from what is (1). pixels: HxWx3, known: HxW, float32."""
    h, w = known.shape
    if min(h, w) <= 2 or known.min() >= 1:
        average = (pixels * known[..., None]).sum((0, 1)) / max(known.sum(), 1e-6)
        return np.where(known[..., None] > 0, pixels, average.astype(np.float32))
    half = (w // 2, h // 2)
    share = cv2.resize(known, half, interpolation=cv2.INTER_AREA)
    small = cv2.resize(pixels * known[..., None], half, interpolation=cv2.INTER_AREA) / np.maximum(share, 1e-6)[..., None]
    small = fill(small, np.minimum(share * 4, 1))
    return pixels * known[..., None] + cv2.resize(small, (w, h)) * (1 - known[..., None])


class Cutout:
    """Cuts the person out of each frame and lays her over a still background.

    RobustVideoMatting: it remembers earlier frames, which keeps loose hair from flickering,
    and works out the colour of half-covered pixels without the old background in it.
    """

    STEP = 6  # frames at a time; its memory is kept after each step

    def __init__(self, torch, device, repo, weights):
        sys.path.insert(0, repo)
        from model import MattingNetwork
        self.torch, self.device = torch, device
        self.net = MattingNetwork("resnet50").eval()
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.net.to(device).half()
        self.forget()

    def forget(self):
        self.memory = [[None] * 4]  # after each step of the last piece

    def tensor(self, rgb):
        """uint8 HxWx3 -> 3xHxW, 0 to 1."""
        return self.torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).half() / 255

    def own_background(self, rgb):
        """The background of a picture, with the person filled in."""
        with self.torch.no_grad():
            memory = [None] * 4
            for _ in range(2):
                _, alpha, *memory = self.net(self.tensor(rgb).expand(1, self.STEP, -1, -1, -1), *memory)
        person = (alpha[0, -1, 0].float().cpu().numpy() > 0.02).astype(np.uint8)
        known = 1 - cv2.dilate(person, np.ones((7, 7), np.uint8)).astype(np.float32)
        return fill(rgb.astype(np.float32), known).clip(0, 255).astype(np.uint8)

    def dress(self, person, alpha, look, closer, middle):
        """Her colours, outline, size and place. closer: one for each frame. middle: of her face, -1 to 1."""
        F = self.torch.nn.functional
        if look["saturation"] != 1:
            grey = (person * person.new_tensor([0.299, 0.587, 0.114])[:, None, None]).sum(1, keepdim=True)
            person = grey + look["saturation"] * (person - grey)
        if look["brightness"] != 1 or look["warmth"]:
            gain = [look["brightness"] * (1 + 0.2 * look["warmth"] * k) for k in (1, 0, -1)]
            person = person * person.new_tensor(gain)[:, None, None]
        person = person.clamp(0, 1)
        if look["edge"]:
            whole, part = int(look["edge"]), look["edge"] % 1
            inner = [-F.max_pool2d(-alpha, 2 * n + 1, 1, n) for n in (whole, whole + 1)]
            alpha = inner[0] * (1 - part) + inner[1] * part
        if look["size"] != 1 or look["side"] or max(closer) != 1:
            s, right, down = look["size"], 2 * look["side"], 1 - look["size"]
            x, y = s * middle[0] + right, s * middle[1] + down  # where her face is drawn; that point stays
            place = self.torch.tensor([[[1 / (s * c), 0, (x - x / c - right) / s], [0, 1 / (s * c), (y - y / c - down) / s]]
                                       for c in closer], device=person.device)
            grid = F.affine_grid(place, list(person.shape), align_corners=False).to(person.dtype)
            person = F.grid_sample(person, grid, padding_mode="border", align_corners=False)
            alpha = F.grid_sample(alpha, grid, padding_mode="zeros", align_corners=False)
        return person, alpha

    def lay_over(self, frames, background, keep, piece, look, closer, middle, hers=None):
        """frames: 3xNxHxW, 0 to 1. keep: frames shown of the piece before this one.
        hers: Nx1xHxW, what is certainly her, or None."""
        memory = self.memory[-1] if keep >= piece else self.memory[min(keep // self.STEP, len(self.memory) - 1)]
        self.memory, out = [memory], []
        with self.torch.no_grad():
            for n, part in enumerate(frames.half().permute(1, 0, 2, 3)[None].split(self.STEP, dim=1)):
                person, alpha, *memory = self.net(part, *memory)
                self.memory.append(memory)
                person, alpha = person[0], alpha[0]
                if hers is not None:
                    more = self.torch.maximum(alpha, hers[n * self.STEP:][:self.STEP])
                    # What is put back has the colours of the frame: the network only knows those of what it found.
                    person = (person * alpha + part[0] * (more - alpha)) / more.clamp(min=1e-3)
                    alpha = more
                person, alpha = self.dress(person, alpha, look, closer[n * self.STEP:][:self.STEP], middle)
                out.append(person * alpha + background * (1 - alpha))
        return self.torch.cat(out).permute(1, 0, 2, 3)


class Guide:
    """Where the transparency of an avatar's pictures says she is, in each frame.

    Her shoulders go where `Picture.posed` puts them. Her head does more than it is asked to, so
    it is looked for in every sixth frame. Near the outline only what differs from the picture's
    background counts, so that a small error does not show a rim of it.
    """

    SMALL = 128  # side of the pictures her head is looked for in
    EVERY = 6
    RIM = 6  # pixels
    CLOSER = 0.02  # how much more a frame is to be like the new picture than the old, before that one is trusted

    def __init__(self, torch, device):
        self.torch, self.device = torch, device
        self.forget()

    def forget(self):
        self.picture, self.places = None, []  # of the last piece: where her head was in each frame
        # The picture she comes from, the frames since, and the one from which she has arrived.
        self.left, self.left_places, self.since, self.arrived = None, [], 0, None

    def look_for(self, picture, frame, guess):
        """Where each point of the frame is in the picture, for her head, and how alike they are.
        guess: the same place, 2x3, in pixels."""
        ratio = picture.pixels.shape[0] / self.SMALL
        start = guess.astype(np.float32).copy()
        start[:, 2] /= ratio
        try:
            alike, found = cv2.findTransformECC(frame, picture.small, start, cv2.MOTION_EUCLIDEAN,
                                                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-4),
                                                picture.small_head, 3)
        except cv2.error:  # nothing alike
            return guess, 0
        found[:, 2] *= ratio
        centre = np.array([*picture.face_centre, 1], np.float32)
        far = np.abs(found @ centre - guess @ centre).max() > 0.15 * picture.size
        return (guess, 0) if far or abs(found[1, 0] - guess[1, 0]) > 0.15 else (found, alike)

    def follow(self, picture, frames, poses, before):
        """What is hers in the frames by one picture, Nx1xHxW, where her head was in each,
        and how like the picture every sixth is."""
        torch, F = self.torch, self.torch.nn.functional
        count = frames.shape[0]
        head, torso, own, inner, backdrop = picture.on(torch, self.device, self.RIM)
        places, likeness = [np.float32([[1, 0, 0], [0, 1, 0]])] * count, []
        if picture.moves:
            at = list(range(self.EVERY - 1, count, self.EVERY))
            small = F.interpolate(frames[at].float(), (self.SMALL, self.SMALL), mode="area")
            small = (small * small.new_tensor([0.299, 0.587, 0.114])[:, None, None]).sum(1).cpu().numpy()
            known = [] if before is None else [(-1, before)]
            for k, frame in zip(at, small):
                asked = picture.turned(poses[k][1])
                # From where she was, turned by as much as she was asked to turn since.
                guess = asked if not known else known[-1][1] + asked - picture.turned(poses[max(known[-1][0], 0)][1])
                place, alike = self.look_for(picture, frame, guess)
                known.append((k, place))
                likeness.append(alike)
            ks, ms = [k for k, _ in known], np.stack([m for _, m in known]).reshape(len(known), 6)
            places = list(np.stack([np.interp(range(count), ks, m) for m in ms.T], 1).reshape(count, 2, 3).astype(np.float32))
        side = own.shape[-1]
        y, x = torch.meshgrid(*[torch.arange(side, device=self.device, dtype=torch.float32)] * 2, indexing="ij")
        m = torch.from_numpy(np.stack(places)).to(self.device)[:, :, :, None, None]
        rise = torch.tensor([p[0] for p in poses], device=self.device, dtype=torch.float32)[:, None, None]
        to_x = x + head * (m[:, 0, 0] * x + m[:, 0, 1] * y + m[:, 0, 2] - x)
        to_y = y + head * (m[:, 1, 0] * x + m[:, 1, 1] * y + m[:, 1, 2] - y) + rise * picture.size * torso
        grid = (torch.stack([to_x, to_y], -1) * 2 + 1) / side - 1
        own, inner = F.grid_sample(torch.cat([own, inner], 1).expand(count, -1, -1, -1), grid,
                                   padding_mode="border", align_corners=False).split(1, dim=1)
        differs = (frames.float() - backdrop).abs().amax(1, keepdim=True)
        differs = F.avg_pool2d(differs, 5, 1, 2, count_include_pad=False)  # or single pixels show
        differs = ((differs - 0.04) / 0.08).clamp(0, 1)
        return torch.maximum(torch.minimum(own, inner), own * differs), places, likeness

    def trace(self, picture, frames, poses, places, keep):
        if picture.own is None:
            return None, [], []
        return self.follow(picture, frames, poses, places[keep - 1] if places and keep else None)

    def hers(self, picture, frames, poses, keep):
        """frames: Nx3xHxW, 0 to 1. poses: rise and tilt asked for in each. keep: frames shown of the last piece."""
        count = frames.shape[0]
        if picture is not self.picture:
            self.left, self.left_places, self.since, self.arrived = self.picture, self.places, 0, None
            self.places = []
        elif self.left:
            self.since += keep
            if self.arrived is not None and self.arrived >= self.since:
                self.arrived = None  # that was not shown
            elif self.arrived is not None and self.since >= self.arrived + self.EVERY:
                self.left = None
        self.picture = picture
        with self.torch.no_grad():
            hers, self.places, new = self.trace(picture, frames, poses, self.places, keep)
            if self.left:
                old, self.left_places, before = self.trace(self.left, frames, poses, self.left_places, keep)
                if old is None or hers is None:
                    self.left = None if self.since >= 3 * count else self.left  # nothing to compare: long enough
                    return None if self.left else hers
                # FlashHead takes from half a second to two. Until she is there, only what is hers in both
                # pictures counts; the rest of the old one goes first, and that of the new one comes last.
                there = [a > b + self.CLOSER for a, b in zip(new, before)]
                if self.arrived is None:
                    self.arrived = next((self.since + (n + 1) * self.EVERY - 1 for n in range(1, len(there))
                                         if there[n - 1] and there[n]), None)
                at = self.since + self.torch.arange(count, device=self.device)[:, None, None, None]
                both = self.torch.minimum(old, hers)
                came = 0 if self.arrived is None else ((at - self.arrived) / self.EVERY).clamp(0, 1)
                hers = both + (old - both) * (1 - at / self.EVERY).clamp(0, 1) + (hers - both) * came
        return hers


class Picture:
    """One picture of an avatar, and how its shoulders and head can move."""

    def __init__(self, pixels, face, own=None):
        """pixels: float32 HxWx3, -1 to 1. face: x1, y1, x2, y2 in pixels, brow to chin, or None.
        own: its transparency, HxW, or None."""
        self.pixels = pixels
        self.own, self.ready, self.size = own, None, 0
        self.middle = 0, 0  # of her face, -1 to 1 from left to right and from top to bottom
        self.moves = face is not None
        if not self.moves:
            return
        x1, y1, x2, chin = face
        self.middle = (x1 + x2) / pixels.shape[1] - 1, (y1 + chin) / pixels.shape[0] - 1
        self.size = size = chin - y1
        self.x, self.y = np.meshgrid(*(np.arange(n, dtype=np.float32) for n in pixels.shape[1::-1]))
        self.pivot = (x1 + x2) / 2, chin + 0.3 * size
        # Keep the background still: only what is near the body moves.
        aside = np.abs(self.x - self.pivot[0])
        self.torso = (ramp(self.y, chin, chin + 0.5 * size) * (1 - ramp(self.y, chin + 1.5 * size, chin + 4.5 * size))
                      * (1 - ramp(aside, 1.8 * size, 2.8 * size)))
        self.head = (1 - ramp(self.y, chin, chin + 0.6 * size)) * (1 - ramp(aside, 0.8 * size, 1.8 * size))
        self.face_centre = (x1 + x2) / 2, (y1 + chin) / 2
        if own is not None:
            small = (Guide.SMALL, Guide.SMALL)
            self.small = cv2.resize((pixels @ np.float32([0.299, 0.587, 0.114]) + 1) / 2, small, interpolation=cv2.INTER_AREA)
            self.small_head = (cv2.resize(own * self.head, small, interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)

    def turned(self, degrees):
        """Where each point is taken from when the head is tilted: 2x3, in pixels."""
        c, s, (x, y) = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees)), self.pivot
        return np.float32([[c, s, x - c * x - s * y], [-s, c, y + s * x - c * y]])

    def on(self, torch, device, rim):
        """What Guide needs, on the GPU. Made when it is first asked for."""
        if self.ready is None:
            known = 1 - cv2.dilate((self.own > 0.02).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)
            parts = [self.head, self.torso] if self.moves else [np.zeros_like(self.own)] * 2
            parts += [self.own, cv2.erode(self.own, np.ones((2 * rim + 1,) * 2, np.uint8))]
            self.ready = ([torch.from_numpy(part.astype(np.float32)).to(device)[None, None] for part in parts]
                          + [torch.from_numpy(fill((self.pixels + 1) / 2, known)).to(device).permute(2, 0, 1)])
            self.ready[:2] = [part[0] for part in self.ready[:2]]
        return self.ready

    def posed(self, rise, degrees):
        """The picture with shoulders raised by a share of the face's height, and head tilted."""
        if not self.moves or not (rise or degrees):
            return self.pixels
        angle = np.deg2rad(degrees) * self.head
        dx, dy = self.x - self.pivot[0], self.y - self.pivot[1]
        x = self.pivot[0] + np.cos(angle) * dx + np.sin(angle) * dy
        y = self.pivot[1] - np.sin(angle) * dx + np.cos(angle) * dy + rise * self.size * self.torso
        return cv2.remap(self.pixels, x.astype(np.float32), y.astype(np.float32), cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)


class Engine:
    """The model and the one session it can hold. Always used from the same thread."""

    def __init__(self, env):
        os.chdir(env["FLASHHEAD_REPO"])  # it opens its settings file by relative path
        sys.path.insert(0, env["FLASHHEAD_REPO"])
        import torch
        from flash_head import inference
        from flash_head.utils.cpu_face_handler import CPUFaceHandler
        self.torch, self.lib, self.find_faces = torch, inference, CPUFaceHandler()
        self.seed, self.lead_in = int(env["FLASHHEAD_SEED"]), int(env["FLASHHEAD_LEAD_IN_PIECES"])
        self.pipeline = inference.get_pipeline(
            world_size=1, ckpt_dir=env["FLASHHEAD_CKPT_DIR"],
            model_type=env["FLASHHEAD_MODEL_TYPE"], wav2vec_dir=env["FLASHHEAD_WAV2VEC_DIR"])
        p = inference.get_infer_params()
        self.fps, self.rate, self.width, self.height = p["tgt_fps"], p["sample_rate"], p["width"], p["height"]
        self.frame_num, self.motion = p["frame_num"], p["motion_frames_num"]
        self.piece = self.frame_num - self.motion
        self.per_frame = self.rate // self.fps
        self.window_frames = p["cached_audio_duration"] * self.fps
        self.window_samples = p["cached_audio_duration"] * self.rate
        self.opened = {}  # avatar -> (its files, state after the lead-in)
        self.silence = self.sound(np.zeros(self.window_samples, np.float32))
        if env["CUTOUT"] not in ("0", "1"):
            raise ValueError("CUTOUT must be 0 or 1")
        self.cutout = None
        self.guide = Guide(torch, self.pipeline.device)
        if env["CUTOUT"] == "1":
            self.cutout = Cutout(torch, self.pipeline.device, env["CUTOUT_REPO"], env["CUTOUT_WEIGHTS"])

    # ---- pictures

    def load(self, path):
        rgb = middle_square(path, self.width)
        boxes, scores = self.find_faces(rgb)
        face = None
        if boxes and max(scores) >= 0.5:
            face = np.array(boxes[int(np.argmax(scores))]) * [self.width, self.height, self.width, self.height]
        else:
            log.warning("no face found in %s: no breathing or sway", path)
        return Picture(rgb.astype(np.float32) / 127.5 - 1, face, transparency(path, self.width))

    def latent(self, picture, rise, tilt):
        posed = self.torch.from_numpy(picture.posed(rise, tilt)).to(self.pipeline.device, self.pipeline.param_dtype)
        with self.torch.no_grad():
            return self.pipeline.vae.encode(
                posed.permute(2, 0, 1)[None, :, None].repeat(1, 1, self.frame_num, 1, 1))

    # ---- one session

    def sound(self, samples):
        """What the model is told about the last seconds of audio."""
        return self.lib.get_audio_embedding(self.pipeline, samples, self.window_frames - self.frame_num, self.window_frames)

    def backdrop(self, path, look):
        """The background as it is to be shown. path: a picture file, or None for the avatar's own."""
        blur, light = look["background_blur"], look["background_brightness"]
        key = str(path), path and path.stat().st_mtime_ns, blur, light
        if self.hung is None or self.hung[0] != key:
            pixels = middle_square(path, self.width) if path else self.own_background
            if blur:
                pixels = cv2.GaussianBlur(pixels, (0, 0), blur)
            if light != 1:
                pixels = (pixels * np.float32(light)).clip(0, 255).astype(np.uint8)
            self.hung = key, self.cutout.tensor(pixels)
        return self.hung[1]

    def open(self, avatar, files):
        """Start from the first frame. The lead-in is made once for each set of pictures."""
        self.hung = None
        self.guide.forget()
        self.pose = self.pose_before = 0, 0
        stamp = tuple((mode, str(path), path.stat().st_mtime_ns) for mode, path in sorted(files.items()))
        cached = self.opened.get(avatar)
        if cached is None or cached[0] != stamp:
            self.pictures = {mode: self.load(path) for mode, path in files.items()}
            self.lib.get_base_data(self.pipeline, cond_image_path_or_dir=str(files["neutral"]),
                                   base_seed=self.seed, use_face_crop=False)
            if self.cutout:
                self.cutout.forget()
                self.own_background = self.cutout.own_background(middle_square(files["neutral"], self.width))
            self.clocks = self.clocks_before = 0, 0
            self.gradual = self.gradual_before = {name: AS_MADE[name] for name in GRADUAL}
            self.heard = np.zeros(self.window_samples, np.float32)
            for _ in range(self.lead_in):  # thrown away: the first pieces can be blurred
                self.render(np.zeros(self.piece * self.per_frame, np.int16), "neutral", self.piece, AS_MADE)
            p = self.pipeline
            self.opened[avatar] = cached = (stamp, dict(
                pictures=self.pictures, video=self.video, motion=p.latent_motion_frames.clone(),
                colour=p.original_color_reference, own_background=self.own_background,
                cutout=self.cutout and self.cutout.memory))
        state = cached[1]
        p = self.pipeline
        p.latent_motion_frames, p.original_color_reference = state["motion"].clone(), state["colour"]
        p.generator.manual_seed(self.seed)
        self.pictures, self.video = state["pictures"], state["video"]
        self.clocks = self.clocks_before = 0, 0
        self.own_background, self.hung = state["own_background"], None
        if self.cutout:
            self.cutout.memory = state["cutout"]
        self.gradual = self.gradual_before = {name: AS_MADE[name] for name in GRADUAL}
        self.heard = np.zeros(self.window_samples, np.float32)

    video = own_background = hung = None

    def render(self, pcm, mode, keep, look, background=None):
        """One piece of int16 audio in, its frames out, I420."""
        p = self.pipeline
        if keep < self.piece:  # continue from an earlier frame than the last one made
            with self.torch.no_grad():
                p.latent_motion_frames = p.vae.encode(self.video[:, :, keep:keep + self.motion])
            self.heard = self.heard[:len(self.heard) - (self.piece - keep) * self.per_frame]
        # Breaths and seconds of sway so far. Clocks, so that a change of speed does not make her jump.
        share = keep / self.piece
        self.clocks_before = tuple(a + (b - a) * share for a, b in zip(self.clocks_before, self.clocks))
        seconds = self.piece / self.fps
        self.clocks = (self.clocks_before[0] + seconds / look["breath_seconds"],
                       self.clocks_before[1] + seconds * look["sway_speed"])
        self.gradual_before = {name: a + (self.gradual[name] - a) * share for name, a in self.gradual_before.items()}
        self.gradual = {name: a + float(np.clip(look[name] - a, -GRADUAL[name] * seconds, GRADUAL[name] * seconds))
                        for name, a in self.gradual_before.items()}
        now = self.gradual
        # One extra piece is remembered, so that `keep` can take it back.
        self.heard = np.concatenate([self.heard, pcm.astype(np.float32) / 32768.0])
        self.heard = self.heard[-(self.window_samples + self.piece * self.per_frame):]

        breaths, t = (2 * np.pi * clock for clock in self.clocks)
        rise = now["breath_depth"] / 100 * (0.5 - 0.5 * np.cos(breaths))
        tilt = now["tilt"] + now["sway"] * (0.6 * np.sin(t / 7.3) + 0.4 * np.sin(t / 11.9))  # never quite repeats
        # FlashHead moves from one picture to the next by itself, over the piece.
        picture = self.pictures.get(mode, self.pictures["neutral"])
        p.ref_img_latent = self.latent(picture, rise, tilt)
        self.pose_before = [a + (b - a) * share for a, b in zip(self.pose_before, self.pose)]
        self.pose = rise, tilt

        audio = self.sound(self.heard[-self.window_samples:])
        if look["speech"] != 1:
            audio = self.silence + look["speech"] * (audio - self.silence)
        video = p.generate(audio.to(p.device))
        self.video = video[None].to(p.param_dtype)
        frames = ((video[:, self.motion:] + 1) / 2).clamp(0, 1)
        if self.cutout:
            closer = np.linspace(self.gradual_before["closer"], now["closer"], self.piece + 1)[1:].tolist()
            hers = None
            if look["detail"]:
                poses = np.linspace(self.pose_before, self.pose, self.piece + 1)[1:].tolist()
                hers = self.guide.hers(picture, frames.permute(1, 0, 2, 3), poses, keep)
            else:
                self.guide.forget()
            if hers is not None:
                hers = (hers * look["detail"]).to(self.torch.float16)
            frames = self.cutout.lay_over(frames, self.backdrop(background, look), keep, self.piece, look,
                                          closer, self.pictures["neutral"].middle, hers)
        frames = (frames.float() * 255).clamp(0, 255).to(self.torch.uint8)
        frames = frames.permute(1, 2, 3, 0).contiguous().cpu().numpy()
        return b"".join(cv2.cvtColor(frame, cv2.COLOR_RGB2YUV_I420).tobytes() for frame in frames)


class Service:
    def __init__(self, engine_class, env):
        self.avatars_dir, self.backgrounds_dir = Path(env["AVATARS_DIR"]), Path(env["BACKGROUNDS_DIR"])
        self.gpu = ThreadPoolExecutor(1)  # compiled models belong to the thread that compiled them
        self.engine = self.gpu.submit(engine_class, env).result()
        self.session = self.asked = None
        self.recent = deque(maxlen=200)
        log.info("warming up; the first run compiles the model and takes minutes")
        self.gpu.submit(self.warm_up, Path(env["FLASHHEAD_WARMUP_IMAGE"])).result()

    def warm_up(self, image):
        e = self.engine
        silence = np.zeros(e.piece * e.per_frame, np.int16)
        e.open("", {"neutral": image})
        for keep in (e.piece, e.piece, e.piece // 2, e.piece):
            started = time.monotonic()
            e.render(silence, "neutral", keep, AS_MADE)
            log.info("%d frames in %.2f s", e.piece, time.monotonic() - started)
        e.opened.clear()

    def files(self, avatar):
        if not NAME.fullmatch(avatar):
            return {}
        return {f.stem: f for f in (self.avatars_dir / avatar).glob("*.png") if NAME.fullmatch(f.stem)}

    def avatars(self):
        if not self.avatars_dir.is_dir():
            return []
        return sorted(d.name for d in self.avatars_dir.iterdir() if d.is_dir() and "neutral" in self.files(d.name))

    def backgrounds(self):
        """name -> file. The avatar's own comes first and has no file."""
        found = {OWN: None}
        if self.engine.cutout:
            found |= {f.stem: f for f in sorted(self.backgrounds_dir.glob("*.png")) if NAME.fullmatch(f.stem)}
        return found

    def render(self, avatar, mode, background, look, session, keep, pcm):
        started = time.monotonic()
        backgrounds = self.backgrounds()
        if session is None:
            files = self.files(avatar)
            if "neutral" not in files:
                raise LookupError(f"no avatar {avatar!r}: expected {self.avatars_dir / avatar / 'neutral.png'}")
            self.session = None
            self.engine.open(avatar, files)
            self.asked = None
            self.session = uuid.uuid4().hex
            log.info("session for %s opened in %.2f s, pictures: %s", avatar, time.monotonic() - started,
                     ", ".join(sorted(files)))
            keep = self.engine.piece
        elif session != self.session:
            raise PermissionError("this session has ended")
        if background != self.asked:
            self.asked = background
            log.info("background: %s%s", background, "" if background in backgrounds else ", which is not here: her own")
        frames = self.engine.render(pcm, mode, keep, look, backgrounds.get(background))
        took = time.monotonic() - started
        self.recent.append(took)
        if len(self.recent) == self.recent.maxlen:
            log.info("last %d pieces: %.2f s each, slowest %.2f s (must stay under %.2f)", len(self.recent),
                     sum(self.recent) / len(self.recent), max(self.recent), self.engine.piece / self.engine.fps)
            self.recent.clear()
        return frames


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    service = None

    def log_message(self, *args):
        pass

    def answer(self, status, body, kind="application/json", **headers):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        e = self.service.engine
        for name, value in {"Content-Type": kind, "Content-Length": len(body),
                            "X-Piece-Samples": e.piece * e.per_frame, **headers}.items():
            self.send_header(name.replace("_", "-"), str(value))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/health":
            self.answer(200, {"status": "ok"})
        elif path == "/avatars":
            self.answer(200, {"avatars": self.service.avatars(), "backgrounds": list(self.service.backgrounds())})
        elif path == "/avatar-geometry":
            whole = {"x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}
            self.answer(200, {"avatars": {name: whole for name in self.service.avatars()}})
        else:
            self.answer(404, {"error": "not found"})

    def do_POST(self):
        e = self.service.engine
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        url = urlsplit(self.path)
        query = {name: values[0] for name, values in parse_qs(url.query).items()}
        try:
            if url.path != "/render":
                return self.answer(404, {"error": "not found"})
            if len(body) != e.piece * e.per_frame * 2:
                raise ValueError(f"expected {e.piece * e.per_frame * 2} bytes of audio, got {len(body)}")
            keep = int(query.get("keep", e.piece))
            if not 0 <= keep <= e.piece:
                raise ValueError(f"keep must be 0 to {e.piece}")
            frames = self.service.gpu.submit(self.service.render, query.get("avatar", ""), query.get("mode", "neutral"),
                                             query.get("background", OWN), read_look(query.get("look", "{}")),
                                             query.get("session"), keep, np.frombuffer(body, "<i2")).result()
        except LookupError as exc:
            return self.answer(404, {"error": str(exc)})
        except PermissionError as exc:
            return self.answer(409, {"error": str(exc)})
        except ValueError as exc:
            return self.answer(400, {"error": str(exc)})
        except Exception as exc:
            log.exception("render failed")
            return self.answer(500, {"error": f"{type(exc).__name__}: {exc}"})
        self.answer(200, frames, "application/octet-stream", X_Session=self.service.session)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    missing = [name for name in SETTINGS if not os.environ.get(name)]
    if missing:
        sys.exit("missing settings: " + ", ".join(missing))
    # FlashHead prints several lines for every piece.
    sys.stdout = open(os.devnull, "w")
    Handler.service = service = Service(Engine, os.environ)
    port = int(os.environ["FACE_PORT"])
    log.info("ready on port %d; avatars: %s", port, ", ".join(service.avatars()) or "none yet")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
