#!/usr/bin/env python
"""Estimate per-frame face bounding boxes in a video with VGGHeads (L or M).

Self-contained script (no repo imports) built from the validated pipeline in
estimate_bboxes.py:

  - box-only traced models (FLAME/mesh branches removed — bit-exact boxes and
    scores vs the full model, fewer FLOPs), for both model sizes:
        weights/vgg_heads_l_boxonly.trcd   (66.9M params, 128.8 GFLOP @640)
        weights/vgg_heads_m_boxonly.trcd   (49.6M params,  98.9 GFLOP @640)
    Build them from the full traces with:
        python investigate/make_boxonly_model.py [l|m]
  - NVDEC GPU decode via pynvvideocodec (frames land directly in GPU memory,
    no host copies); OpenCV CPU decode is the fallback when unavailable
  - FP16 channels-last inference on tensor cores (~2.1x faster than FP32,
    tracked boxes within ~2 px)
  - fast score-descending NMS (bit-exact vs torchvision batched_nms, ~6x
    faster at batch 16)
  - geometric sanity filter in postprocess: drops candidates with a side
    under 8 px in detector space or <50% of their box area inside the
    frame. vgg_heads_m leaks high-confidence edge-anchor artifacts (boxes
    pinned to the frame boundary — even floating fully off-screen) that
    would otherwise outscore the real face; the dominant-track tie-break
    also prefers tracks that stay inside the frame over boundary-pinned
    ones. vgg_heads_l is unaffected (no such candidates on the sample).
  - a single combined decode + inference loop (detect_video): each iteration
    decodes `batch_size` frames (NVDEC into GPU memory, or OpenCV on the CPU
    with a per-batch H2D copy), copies the batch out of the decoder's
    reusable buffer pool, and runs the pipeline before the next batch is
    decoded — no threads, no whole-video GPU tensor, so arbitrarily long
    videos run at constant GPU memory (~1 batch + model). Outputs are
    bit-exact with the whole-video path at the same settings.

Usage (CLI, runs on the sample video in this folder):
    python investigate/face_bboxes.py --model l
    python investigate/face_bboxes.py --model m --no-cross-check
    python investigate/face_bboxes.py --video videos.txt
      # .txt = one video path per line (blank lines and # comments ignored,
      # relative paths resolve against the list file's directory); one npy
      # per video is saved and a summary table is printed

API:
    from face_bboxes import VGGHeadDetector, detect_video, load_video_gpu

    # preferred: combined decode + inference loop, constant GPU memory
    bboxes, info = detect_video("video.mp4", model="l", batch_size=16)
    # or, if the whole video fits in GPU memory (~4.6 GB for the 186-frame
    # 4K sample): decode everything first, then call the detector directly
    frames, meta = load_video_gpu("video.mp4")          # (T, 3, H, W) uint8 CUDA
    det = VGGHeadDetector(model="l")                    # box-only, FP16 channels-last
    bboxes = det(frames)                                # (T, 5) [x1, y1, x2, y2, conf]

Output contract: bboxes is (T, 5) float32 on the input device with columns
[x1, y1, x2, y2, confidence] in original-pixel coordinates. The tracked face
is the one present in the most frames; frames where it is absent contain
[NaN, NaN, NaN, NaN, -1].

Measured on the 186-frame 4K sample, RTX 4090, batch 16 (steady state):
    model  inference  combined loop end-to-end  peak GPU
    l      2.1 ms/f   6.9 ms/f (decode 3.5)     2.8 GiB
    m      1.7 ms/f   6.9 ms/f (decode 3.5)     2.6 GiB
    (whole-video sequential was 7.2/6.8 ms/f; the OpenCV fallback is
    decode-bound at ~19.6 ms/f.) Peak GPU is 1 batch + model — constant
    regardless of video length; a whole-video tensor would add T*3*H*W
    (4.6 GB for the sample).
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Optional, Sequence, Union

from tqdm import tqdm

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import pad as tv_pad, resize as tv_resize

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = REPO_ROOT / "weights"
HERE = Path(__file__).resolve().parent

_MODEL_CACHE: dict = {}

BENCHMARK_STEPS = (
    "decode",
    "transfer",
    "preprocess",
    "inference",
    "nms",
    "postprocess",
    "tracking",
)

# Dummy forwards per new batch size before real inference. cuDNN's first
# forward for a batch size runs a fallback algorithm; the async plan build
# lands on the 2nd/3rd forward (a 1.4-2.6 s stall) and switches algorithms.
# Four forwards always absorb the stall, so every real batch — including the
# partial tail batch, which __call__ / detect_video warm via
# _warmup_size — runs on the steady-state algorithm and outputs are
# bit-exact across runs regardless of call history.
_WARMUP_FORWARDS = 4

# Resize kernels for the 4K->640 downsample in preprocess().
#   antialias — torchvision antialias resize; faithful to the reference
#               (head_detector/bdetector.py); the default.
#   area      — box filter; ~0.06 ms/f faster at batch 16 with a ~0.4 px mean
#               tracked-box shift (same magnitude as the FP16 vs FP32 delta).
RESIZE_FILTERS = {
    "antialias": lambda images, size: tv_resize(images, size, antialias=True),
    "area": lambda images, size: F.interpolate(images, size=size, mode="area"),
}


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------
def _load_model(
    weights_path: Union[str, Path], device: torch.device, precision: str = "fp32"
) -> torch.jit.ScriptModule:
    """Load (once) and cache a traced VGGHeads model on `device`.

    precision: 'fp16' (half weights + channels-last layout, ~2.1x faster on
    Ampere/Ada) or 'fp32' (bit-exact reference behavior).
    """
    key = (str(weights_path), str(device), precision)
    model = _MODEL_CACHE.get(key)
    if model is None:
        if not Path(weights_path).is_file():
            raise FileNotFoundError(
                f"Model weights not found: {weights_path}. "
                f"Build the box-only trace first: "
                f"python investigate/make_boxonly_model.py [l|m]"
            )
        model = torch.jit.load(str(weights_path), map_location=device)
        model.to(device)
        if precision == "fp16":
            model = model.half().to(memory_format=torch.channels_last)
        elif precision != "fp32":
            raise ValueError(f"precision must be 'fp32' or 'fp16', got {precision!r}")
        model.eval()
        _MODEL_CACHE[key] = model
    return model


# --------------------------------------------------------------------------
# Tracking (tiny, runs on CPU)
# --------------------------------------------------------------------------
def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between (M, 4) xyxy boxes and (N, 4) xyxy boxes -> (M, N)."""
    ix1 = np.maximum(a[:, 0, None], b[None, :, 0])
    iy1 = np.maximum(a[:, 1, None], b[None, :, 1])
    ix2 = np.minimum(a[:, 2, None], b[None, :, 2])
    iy2 = np.minimum(a[:, 3, None], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def _associate_tracks(
    cands_per_frame: Sequence[np.ndarray],
    iou_threshold: float,
    max_age: int,
) -> List[dict]:
    """Greedy SORT-style (IoU-only) association across consecutive frames.

    cands_per_frame[t] is a (K_t, 5) array [x1, y1, x2, y2, score] (K_t may be
    0). Returns a list of track dicts: {"boxes": {t: (4,)}, "scores": {t:
    float}, "last_t": int, "last_box": (4,)}.
    """
    tracks: List[dict] = []
    for t, cands in enumerate(cands_per_frame):
        live = [i for i, tr in enumerate(tracks) if t - tr["last_t"] <= max_age]
        matched_c, matched_l = set(), set()
        if len(cands) > 0 and live:
            last_boxes = np.stack([tracks[i]["last_box"] for i in live])
            iou = _iou_matrix(cands, last_boxes)
            flat = iou.ravel()
            for f in flat.argsort()[::-1]:
                if flat[f] < iou_threshold:
                    break
                ci, li = divmod(int(f), len(live))
                if ci in matched_c or li in matched_l:
                    continue
                matched_c.add(ci)
                matched_l.add(li)
                tr = tracks[live[li]]
                tr["boxes"][t] = cands[ci, :4].copy()
                tr["scores"][t] = float(cands[ci, 4])
                tr["last_t"] = t
                tr["last_box"] = cands[ci, :4].copy()
        for ci in range(len(cands)):
            if ci in matched_c:
                continue
            tracks.append(
                {
                    "boxes": {t: cands[ci, :4].copy()},
                    "scores": {t: float(cands[ci, 4])},
                    "last_t": t,
                    "last_box": cands[ci, :4].copy(),
                }
            )
    return tracks


def _dominant_track(
    tracks: List[dict], frame_wh: Optional[tuple] = None
) -> Optional[dict]:
    """The track present in the most frames (the "face that appears in most
    of the frames").

    Ties broken by (a) fewer frames whose box touches the frame boundary —
    a box pinned to the frame edge in most of its life is an edge-anchor
    artifact of the detector (measured: vgg_heads_m emits several such
    186/186-frame tracks with scores up to 1.0 while the real face is a
    0/186-edge track), not a face — then (b) mean confidence. Pass
    frame_wh=(W, H) to enable (a); without it the tie is pure mean
    confidence.
    """
    best, best_key = None, None
    for tr in tracks:
        n_edge = 0
        if frame_wh is not None:
            W, H = frame_wh
            n_edge = sum(
                1
                for box in tr["boxes"].values()
                if box[0] <= 1 or box[1] <= 1 or box[2] >= W - 2 or box[3] >= H - 2
            )
        key = (len(tr["boxes"]), -n_edge, float(np.mean(list(tr["scores"].values()))))
        if best_key is None or key > best_key:
            best, best_key = tr, key
    return best


# --------------------------------------------------------------------------
# NMS
# --------------------------------------------------------------------------
def _fast_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    conf_threshold: float,
    iou_threshold: float,
    keep_top_k: int,
) -> tuple:
    """Per-frame score-descending greedy NMS over the small conf-passing set.

    boxes: (B, N, 4) xyxy (detector space), scores: (B, N). Returns
    (boxes_list, scores_list) of per-frame numpy arrays (K, 4) / (K,) in
    score-descending order, already confidence-filtered.

    Bit-exact equivalent of torchvision batched_nms (NMS over ALL candidates,
    truncate, conf-filter): in score-descending NMS a lower-score box can
    only be suppressed, never suppress, so below-conf boxes can never affect
    an above-conf survivor. The greedy loop therefore runs in numpy over just
    the above-conf boxes of each frame (after one tiny D2H copy) instead of
    the O((B*N)^2) GPU NMS (~6x faster at batch 16).
    """
    B, N = boxes.shape[0], boxes.shape[1]
    device = boxes.device
    order = scores.argsort(1, descending=True)  # (B, N)
    s_sorted = scores.gather(1, order)  # (B, N), descending per row
    take = (s_sorted >= conf_threshold).sum(1)  # (B,), all above-conf boxes
    empty_b = np.empty((0, 4), dtype=np.float32)
    empty_s = np.empty((0,), dtype=np.float32)
    if int(take.sum()) == 0:
        return [empty_b.copy() for _ in range(B)], [empty_s.copy() for _ in range(B)]
    k = int(take.max())
    pos = torch.arange(k, device=device)[None, :]  # (1, k)
    b_idx = torch.arange(B, device=device)[:, None]  # (B, 1)
    sel = pos < take[:, None]  # (B, k) mask
    sorted_idx = order[b_idx, pos]  # (B, k): original index of rank-j box
    boxes_c = boxes[b_idx, sorted_idx][sel].cpu().numpy()  # (n_sel, 4)
    scores_c = s_sorted[b_idx, pos][sel].cpu().numpy()  # (n_sel,)
    frame_of = b_idx.expand(B, k)[sel].cpu().numpy()  # (n_sel,)
    cands_b = [empty_b.copy() for _ in range(B)]
    cands_s = [empty_s.copy() for _ in range(B)]
    for b in range(B):
        m = frame_of == b
        if not m.any():
            continue
        bx, sc = boxes_c[m], scores_c[m]  # already score-descending
        iou = _iou_matrix(bx, bx)  # (m, m), vectorized once per frame
        kept: List[int] = []
        for i in range(len(bx)):
            if kept and float(iou[i, kept].max()) > iou_threshold:
                continue
            kept.append(i)
            if len(kept) >= keep_top_k:  # survivors are score-descending; stop
                break
        cands_b[b] = bx[kept].astype(np.float32)
        cands_s[b] = sc[kept].astype(np.float32)
    return cands_b, cands_s


# --------------------------------------------------------------------------
# Detector
# --------------------------------------------------------------------------
class VGGHeadDetector:
    """Batched, GPU-accelerated estimator of per-frame face bounding boxes.

    Pipeline (per batch, all on GPU unless noted):
      1. transfer     input slice -> float32 [0, 255] on the device
                       (no-op when the input is already there, e.g. frames
                       from load_video_gpu())
      2. preprocess   resize long side to `image_size`, center-pad, /255
                       (cast to FP16 + channels-last when precision='fp16')
      3. inference    box-only VGGHeads -> (B, 1000, 4) boxes, (B, 1000, 1)
                       scores in 640x640 detector space
      4. nms          score-descending per-frame NMS + confidence filter
      5. postprocess  map boxes back to original resolution, move to CPU
      6. tracking     greedy IoU association over all frames (CPU)

    Every call accumulates per-step timings in `self.last_timings` (ms);
    verbose=True prints the benchmark table after the run.
    """

    def __init__(
        self,
        *,
        weights_path: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
        image_size: int = 640,
        warmup: bool = True,
        warmup_batch_size: int = 16,
        verbose: bool = False,
        precision: str = "fp16",
        preprocess_filter: str = "antialias",
    ):
        """
        Args:
            weights_path: explicit path to a traced box-only model
                (overrides `model`).
            image_size: square detector input; the long side is resized to
                this and the frame is center-padded. Must match the trace
                (640 for the shipped weights).
            warmup: run dummy batches at construction (and automatically at
                the partial tail batch size per call) so every forward uses
                the steady-state cuDNN algorithm — this is what makes
                repeated runs and the combined decode+inference path
                (detect_video) bit-exact.
            warmup_batch_size: dummy batch size to warm at construction
                (match the batch size you plan to call with).
            precision: 'fp16' (default) or 'fp32' (bit-exact reference).
            preprocess_filter: 'antialias' (default, reference-faithful) or
                'area' (slightly faster, ~0.4 px mean box shift).
        """
        self.model_name = Path(weights_path).name
        self.image_size = int(image_size)
        self._warmup_enabled = bool(warmup)
        self.preprocess_filter = preprocess_filter
        if preprocess_filter not in RESIZE_FILTERS:
            raise ValueError(
                f"preprocess_filter must be one of {sorted(RESIZE_FILTERS)}, "
                f"got {preprocess_filter!r}"
            )
        self.verbose = bool(verbose)
        self.precision = precision
        self.fp16 = precision == "fp16"
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        t0 = time.perf_counter()
        self.model = _load_model(weights_path, self.device, precision)
        self.load_ms = (time.perf_counter() - t0) * 1000.0
        self.last_timings: dict = {}
        self.last_tracks: List[dict] = []
        self.last_dominant_track: Optional[dict] = None
        if self._warmup_enabled:
            dummy = torch.zeros(
                (warmup_batch_size, 3, self.image_size, self.image_size),
                device=self.device,
            )
            if self.fp16 and self.device.type == "cuda":
                dummy = dummy.half().to(memory_format=torch.channels_last)
            with torch.inference_mode():
                for _ in range(_WARMUP_FORWARDS):
                    self.model(dummy)
                    self._sync()

    # ------------------------------------------------------------ internals
    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _warmup_size(self, n: int) -> None:
        """Warm batch size n to steady-state numerics (see _WARMUP_FORWARDS).

        Without this, the first real batch at size n would run the cold-start
        cuDNN algorithm and differ slightly from warm runs (measured up to
        ~1.5 px / ~5e-4 score on the sample video).
        """
        if n <= 0:
            return
        dummy = torch.zeros(
            (n, 3, self.image_size, self.image_size), device=self.device
        )
        if self.fp16 and self.device.type == "cuda":
            dummy = dummy.half().to(memory_format=torch.channels_last)
        with torch.inference_mode():
            for _ in range(_WARMUP_FORWARDS):
                self.model(dummy)
                self._sync()

    @staticmethod
    def preprocess(
        images: torch.Tensor, image_size: int, resize_filter: str = "antialias"
    ):
        """(B,3,H,W) float [0,255] -> (B,3,S,S) float [0,1] + (pad_w, pad_h, scale).

        Mirrors head_detector/bdetector.py:SingleHeadDetector._preprocess
        (resize_filter='antialias'). See RESIZE_FILTERS for the 'area' option.
        """
        *_, h, w = images.shape
        scale = image_size / max(h, w)
        if max(h, w) > image_size and scale != 1.0:
            if h > w:
                new_h, new_w = image_size, int(w * scale)
            else:
                new_h, new_w = int(h * scale), image_size
            images = RESIZE_FILTERS[resize_filter](images, (new_h, new_w))
        pad_w = image_size - images.shape[-1]
        pad_h = image_size - images.shape[-2]
        if pad_w > 0 or pad_h > 0:
            images = tv_pad(
                images,
                (pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2),
                fill=127,
            )
        return images.float() / 255.0, int(pad_w // 2), int(pad_h // 2), float(scale)

    def _detect_batch(
        self,
        batch: torch.Tensor,
        scale_01: bool,
        conf_threshold: float,
        nms_iou_threshold: float,
        keep_top_k: int,
        W: int,
        H: int,
        timer: dict,
        sync: Optional[callable] = None,
    ) -> List[np.ndarray]:
        """Steps 1-5 for one batch. Returns per-frame (K, 5) candidate arrays.

        sync: per-step timing sync callable (default: self._sync, a full
        device sync). detect_video runs decode and inference on the same
        default stream, so it uses the default sync as well.
        """
        if sync is None:
            sync = self._sync
        # 1. transfer (original dtype on the wire, then cast on-device)
        t0 = time.perf_counter()
        xb = batch.to(self.device, non_blocking=True)
        if xb.dtype == torch.uint8 or not xb.is_floating_point():
            xb = xb.float()
        elif scale_01:
            xb = xb * 255.0
        sync()
        timer["transfer"] += (time.perf_counter() - t0) * 1000.0

        # 2. preprocess (resize, pad, /255)
        t0 = time.perf_counter()
        xprep, pad_w, pad_h, scale = self.preprocess(
            xb, self.image_size, self.preprocess_filter
        )
        if self.fp16 and xb.is_cuda:
            xprep = xprep.half().to(memory_format=torch.channels_last)
        sync()
        timer["preprocess"] += (time.perf_counter() - t0) * 1000.0

        # 3. inference
        t0 = time.perf_counter()
        out = self.model(xprep)
        boxes, scores = out[0], out[1]  # (B, 1000, 4), (B, 1000, 1)
        if boxes.dtype == torch.float16:
            boxes, scores = boxes.float(), scores.float()
        sync()
        timer["inference"] += (time.perf_counter() - t0) * 1000.0

        # 4. NMS (conf-filtered greedy, one tiny D2H copy; see _fast_nms)
        t0 = time.perf_counter()
        nb, ns = _fast_nms(
            boxes, scores.squeeze(-1), conf_threshold, nms_iou_threshold, keep_top_k
        )
        sync()
        timer["nms"] += (time.perf_counter() - t0) * 1000.0

        # 5. postprocess (detector space -> original pixels; tiny, on CPU)
        t0 = time.perf_counter()
        cands: List[np.ndarray] = []
        for b in range(len(nb)):
            if nb[b].size:
                nb[b][:, [0, 2]] -= pad_w
                nb[b][:, [1, 3]] -= pad_h
                nb[b] /= scale
                # Geometric sanity: drop candidates that cannot be a visible
                # face — a side shorter than 8 px in detector space (e.g.
                # ~48 px at 4K), or less than 50% of the box area inside the
                # frame. Small models (vgg_heads_m) leak high-confidence
                # edge-anchor artifacts here, including boxes floating fully
                # off-screen; strong models are unaffected.
                w = nb[b][:, 2] - nb[b][:, 0]
                h = nb[b][:, 3] - nb[b][:, 1]
                min_side = 8.0 / scale
                ix1 = np.clip(nb[b][:, 0], 0.0, float(W))
                iy1 = np.clip(nb[b][:, 1], 0.0, float(H))
                ix2 = np.clip(nb[b][:, 2], 0.0, float(W))
                iy2 = np.clip(nb[b][:, 3], 0.0, float(H))
                iarea = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                keep = (
                    (w >= min_side)
                    & (h >= min_side)
                    & (iarea >= 0.5 * np.maximum(w * h, 1e-9))
                )
                nb[b], ns[b] = nb[b][keep], ns[b][keep]
                if nb[b].size:
                    np.minimum(nb[b][:, 0::2], W - 1, out=nb[b][:, 0::2])
                    np.minimum(nb[b][:, 1::2], H - 1, out=nb[b][:, 1::2])
            cands.append(
                np.column_stack([nb[b], ns[b]])
                if nb[b].size
                else np.empty((0, 5), dtype=np.float32)
            )
        timer["postprocess"] += (time.perf_counter() - t0) * 1000.0
        return cands

    # ------------------------------------------------------------ public API
    def track(
        self,
        cands_per_frame: Sequence[np.ndarray],
        track_iou_threshold: float = 0.3,
        max_track_age: int = 5,
        frame_wh: Optional[tuple] = None,
    ) -> np.ndarray:
        """Step 6: associate candidates into tracks and pick the dominant one.

        frame_wh=(W, H) enables the edge-aware tie-break in
        _dominant_track (see its docstring). Returns (T, 5) float32
        [x1, y1, x2, y2, conf]; absent frames get [NaN, NaN, NaN, NaN, -1].
        Also stored in `last_tracks` / `last_dominant_track`.
        """
        tracks = _associate_tracks(cands_per_frame, track_iou_threshold, max_track_age)
        best = _dominant_track(tracks, frame_wh)
        T = len(cands_per_frame)
        out = np.full((T, 5), np.nan, dtype=np.float32)
        out[:, 4] = -1.0
        if best is not None:
            for t, box in best["boxes"].items():
                out[t] = (box[0], box[1], box[2], box[3], best["scores"][t])
        self.last_tracks = tracks
        self.last_dominant_track = best
        return out

    def __call__(
        self,
        frames: Union[torch.Tensor, np.ndarray],
        *,
        batch_size: int = 16,
        conf_threshold: float = 0.5,
        nms_iou_threshold: float = 0.5,
        track_iou_threshold: float = 0.3,
        max_track_age: int = 5,
        keep_top_k: int = 16,
        verbose: Optional[bool] = None,
    ) -> torch.Tensor:
        """Estimate per-frame face boxes for a (T, 3, H, W) RGB video tensor.

        Frames may be uint8 [0, 255] (e.g. from load_video_gpu) or float in
        [0, 1]. Returns (T, 5) float32 [x1, y1, x2, y2, confidence] on the
        input's device; frames without the tracked face are
        [NaN, NaN, NaN, NaN, -1].
        """
        show = self.verbose if verbose is None else verbose
        if not torch.is_tensor(frames):
            frames = torch.as_tensor(frames)
        if frames.ndim != 4 or frames.shape[1] != 3:
            raise ValueError(
                f"Expected frames of shape (T, 3, H, W), got {tuple(frames.shape)}"
            )
        T, _, H, W = frames.shape
        if T == 0:
            return torch.empty((0, 5), dtype=torch.float32, device=frames.device)

        in_device = frames.device
        # Assume the whole video shares the first frame's value range.
        scale_01 = frames.is_floating_point() and bool(
            (frames[0].abs() <= 1.0 + 1e-6).all()
        )

        # Warm the partial tail batch size (see _warmup_size).
        tail = T % batch_size
        if self._warmup_enabled and tail:
            self._warmup_size(tail)

        timer = defaultdict(float)
        cands_per_frame: List[np.ndarray] = []
        t_wall = time.perf_counter()
        with torch.inference_mode():
            for s in range(0, T, batch_size):
                e = min(s + batch_size, T)
                cands_per_frame.extend(
                    self._detect_batch(
                        frames[s:e],
                        scale_01,
                        conf_threshold,
                        nms_iou_threshold,
                        keep_top_k,
                        W,
                        H,
                        timer,
                    )
                )
                if show:
                    n_det = sum(c.shape[0] for c in cands_per_frame)
                    print(
                        f"  batch {s:>4}-{e - 1:>4}  {e - s:>2} frames  detections so far {n_det}"
                    )

        # 6. tracking (CPU)
        t0 = time.perf_counter()
        out = self.track(
            cands_per_frame, track_iou_threshold, max_track_age, frame_wh=(W, H)
        )
        timer["tracking"] += (time.perf_counter() - t0) * 1000.0

        wall_s = time.perf_counter() - t_wall
        self.last_timings = {k: timer.get(k, 0.0) for k in BENCHMARK_STEPS}
        self.last_wall_s = wall_s

        if show:
            self.print_benchmark(T, batch_size, wall_s)
        return torch.from_numpy(out).to(in_device)

    def print_benchmark(self, T: int, batch_size: int, wall_s: float) -> None:
        """Print the per-step table from the most recent call."""
        timer = self.last_timings
        total_ms = sum(timer.values())
        prec = "FP16 channels-last" if self.fp16 else "FP32"
        print(
            f"\nStep benchmark — {self.model_name}, {prec}, {T} frames, "
            f"batch={batch_size}, device={self.device}"
        )
        print(f"  {'step':<14} {'total':>10} {'share':>7} {'ms/frame':>10}")
        for step in BENCHMARK_STEPS:
            ms = timer.get(step, 0.0)
            share = 100.0 * ms / total_ms if total_ms > 0 else 0.0
            print(f"  {step:<14} {ms:>8.1f} ms {share:>6.1f}% {ms / T:>9.2f}")
        peak = (
            torch.cuda.max_memory_allocated(self.device) / 1e9
            if self.device.type == "cuda"
            else 0.0
        )
        print(
            f"  {'TOTAL':<14} {total_ms:>8.1f} ms {'100.0%':>7} {total_ms / T:>9.2f}"
            f"   (wall {wall_s * 1000.0:.0f} ms, peak GPU {peak:.2f} GiB, "
            f"model load {self.load_ms:.0f} ms)"
        )
        best = self.last_dominant_track
        n_frames_best = 0 if best is None else len(best["boxes"])
        print(
            f"  tracks: {len(self.last_tracks)}; dominant track covers "
            f"{n_frames_best}/{T} frames ({100.0 * n_frames_best / max(T, 1):.1f}%)"
        )
        if self.last_tracks:
            sizes = sorted((len(tr["boxes"]) for tr in self.last_tracks), reverse=True)
            print(f"  track lengths: {sizes[:10]}{' ...' if len(sizes) > 10 else ''}")


# --------------------------------------------------------------------------
# Video loading
# --------------------------------------------------------------------------
def load_video_gpu(
    path: Union[str, Path], gpu_id: Optional[int] = None, decode_batch: int = 16
) -> tuple:
    """Decode a video with NVDEC directly into a (T, 3, H, W) uint8 RGB CUDA
    tensor (pynvvideocodec >= 2.x; the hardware decoder writes GPU memory and
    the YUV->RGB conversion happens on the GPU, so frames never touch the
    host). Returns (frames, meta) with meta = {"fps", "width", "height",
    "num_frames", "decode_s"}. Raises if pynvvideocodec is unavailable or
    decoding fails — callers can fall back to load_video_tensor().

    NOTE: keeps the ENTIRE video resident in GPU memory (T * 3 * H * W
    bytes; ~4.6 GB for the 186-frame 4K sample). For long videos use
    detect_video() instead, which streams batch by batch at constant memory.
    """
    try:
        import PyNvVideoCodec as nvc
        from PyNvVideoCodec.decoders.SimpleDecoder import SimpleDecoder
    except ImportError as e:
        raise RuntimeError(
            "pynvvideocodec (>= 2.x, module PyNvVideoCodec) is not installed; "
            "pip install pynvvideocodec"
        ) from e

    t0 = time.perf_counter()
    dec = SimpleDecoder(
        str(path),
        gpu_id=0 if gpu_id is None else int(gpu_id),
        output_color_type=nvc.OutputColorType.RGBP,  # planar (3, H, W) per frame
    )
    try:
        stream_meta = dec.get_stream_metadata()
        T = len(dec)
        if T == 0:
            raise RuntimeError(f"No frames decoded from: {path}")
        first = torch.as_tensor(dec[0])  # (3, H, W) uint8 on cuda
        frames = torch.empty((T, *first.shape), dtype=torch.uint8, device=first.device)
        frames[0] = first
        for s in range(1, T, decode_batch):
            e = min(s + decode_batch, T)
            frames[s:e] = torch.stack([torch.as_tensor(f) for f in dec[s:e]])
    finally:
        del dec
    meta = {
        "fps": float(stream_meta.average_fps),
        "width": int(stream_meta.width),
        "height": int(stream_meta.height),
        "num_frames": T,
        "decode_s": time.perf_counter() - t0,
    }
    return frames, meta


def load_video_tensor(path: Union[str, Path]) -> torch.Tensor:
    """Decode a video to a (T, 3, H, W) uint8 RGB tensor via OpenCV (CPU).

    Fallback for machines without NVDEC/pynvvideocodec; frames are copied
    host->device once per batch inside VGGHeadDetector.
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    frames = []
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from: {path}")
    arr = np.stack(frames)
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


def read_video_list(path: Union[str, Path], base: Path) -> List[Path]:
    """Read a text file with one video path per line.

    Blank lines and lines starting with '#' are ignored. Relative paths are
    resolved against the directory containing the list file. Raises
    RuntimeError if the list has no entries or any listed video is missing.
    """
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"Video list not found: {path}")
    if not base.is_dir():
        raise RuntimeError(f"Base directory not found: {base}")
    videos: List[Path] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        p = Path(line)
        videos.append(p if p.is_absolute() else base / line)
    if not videos:
        raise RuntimeError(f"No video paths in list: {path}")
    missing = [str(v) for v in videos if not v.is_file()]
    if missing:
        print("Videos from list not found:\n  " + "\n  ".join(missing))
    return videos


# --------------------------------------------------------------------------
# Combined decode + inference loop (arbitrary video length, no threads)
# --------------------------------------------------------------------------
def detect_video(
    path: Union[str, Path],
    *,
    model: str = "l",
    batch_size: int = 16,
    conf_threshold: float = 0.5,
    nms_iou_threshold: float = 0.5,
    track_iou_threshold: float = 0.3,
    max_track_age: int = 5,
    keep_top_k: int = 16,
    detector: Optional[VGGHeadDetector] = None,
    stride: int = 1,
    verbose: bool = False,
) -> "tuple[torch.Tensor, dict]":
    """Detect face boxes in a video file, decoding and inferring in a single
    combined loop, `batch_size` frames at a time.

    No threads and no whole-video tensor: each iteration decodes one batch
    (NVDEC via pynvvideocodec, frames land directly in GPU memory — or, if
    pynvvideocodec is unavailable, OpenCV CPU decode with a per-batch H2D
    copy), makes a private copy of the batch, and runs the detection
    pipeline on the same CUDA stream before the next batch is decoded. GPU
    memory therefore holds only the current batch plus the model and its
    intermediates (e.g. ~2.5 GB at 4K with batch 16) regardless of the
    video length, so arbitrarily long videos work.

    Outputs are bit-exact with load_video_gpu(path) + detector(frames, ...)
    at the same batch size and settings (verified on the sample video): the
    decode is deterministic per frame index, and both paths warm every
    batch size they use (see VGGHeadDetector._warmup_size).

    `model` selects the weights when `detector` is None.

    Returns (bboxes (T, 5) on the detector's device, info) where info =
    {"timings": per-step ms dict (includes "decode"), "wall_s": float,
    "meta": {"fps", "width", "height", "num_frames"},
    "backend": "nvdec" | "cv2"}.
    """
    if detector is None:
        detector = VGGHeadDetector(model=model)
    dev = detector.device
    if dev.type != "cuda":
        raise RuntimeError("detect_video requires a CUDA detector")

    try:
        raise ImportError("PyNvVideoCodec not found") # force fallback to OpenCV for jambase
        import PyNvVideoCodec as nvc
        from PyNvVideoCodec.decoders.SimpleDecoder import SimpleDecoder
    except ImportError:
        nvc = None

    timer = defaultdict(float)
    cands_per_frame: List[np.ndarray] = []
    detect = detector._detect_batch

    if nvc is not None:
        # ------------------------------ NVDEC path (primary) --------------
        dec = SimpleDecoder(
            str(path),
            gpu_id=0,
            output_color_type=nvc.OutputColorType.RGBP,  # planar (3, H, W)
        )
        try:
            stream_meta = dec.get_stream_metadata()
            T = len(dec)//stride
            if T == 0:
                raise RuntimeError(f"No frames decoded from: {path}")
            W = int(stream_meta.width)
            H = int(stream_meta.height)
            fps = float(stream_meta.average_fps)
        except Exception:
            del dec
            raise
        # Warm the partial tail batch size before the timer (see
        # _warmup_size); no decode work is in flight yet, so the device-wide
        # sync inside is harmless.
        tail = T % batch_size
        if getattr(detector, "_warmup_enabled", True) and tail:
            detector._warmup_size(tail)
        backend = "nvdec"
        t_wall = time.perf_counter()
        with torch.inference_mode():
            for s in range(0, T, batch_size):
                e = min(s + batch_size, T)
                t0 = time.perf_counter()
                # dec[s:e] returns views of the decoder's internal buffers,
                # which are reused by later decodes; torch.stack makes a
                # private copy that outlives them (one fused copy, ~0.7 ms
                # for a 16-frame 4K batch).
                batch = torch.stack([torch.as_tensor(f) for f in dec[s:e:stride]])
                detector._sync()
                timer["decode"] += (time.perf_counter() - t0) * 1000.0
                cands_per_frame.extend(
                    detect(
                        batch,
                        False,
                        conf_threshold,
                        nms_iou_threshold,
                        keep_top_k,
                        W,
                        H,
                        timer,
                    )
                )
        del dec
    else:
        # ----------------- OpenCV CPU fallback: same combined loop --------
        import cv2

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {path}")
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not W or not H:
            cap.release()
            raise RuntimeError("cannot determine frame size from video metadata")
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
        # CAP_PROP_FRAME_COUNT can be wrong for some containers; warm the
        # best-effort tail size anyway (harmless if the guess is off).
        tail = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)//stride % batch_size
        if getattr(detector, "_warmup_enabled", True) and tail:
            detector._warmup_size(tail)
        backend = "cv2"
        t_wall = time.perf_counter()
        t_done = 0
        pbar = tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), unit="f", leave=False, dynamic_ncols=True, desc="Decoding")
        with torch.inference_mode():
            while True:
                t0 = time.perf_counter()
                imgs = []
                for _ in range(batch_size):
                    ret, fr = cap.read()
                    if not ret:
                        break
                    pbar.update(1)
                    for _ in range(stride - 1):
                        cap.grab()  # skip frames for stride > 1
                        pbar.update(1)
                    imgs.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                detector._sync()
                timer["decode"] += (time.perf_counter() - t0) * 1000.0
                if not imgs:
                    break
                batch = (
                    torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous()
                )
                # host -> device happens in the "transfer" step of detect()
                cands_per_frame.extend(
                    detect(
                        batch,
                        False,
                        conf_threshold,
                        nms_iou_threshold,
                        keep_top_k,
                        W,
                        H,
                        timer,
                    )
                )
                t_done += len(imgs)
        T = t_done
        pbar.close()
        cap.release()
        if T == 0:
            raise RuntimeError(f"No frames decoded from: {path}")

    t0 = time.perf_counter()
    out = detector.track(
        cands_per_frame, track_iou_threshold, max_track_age, frame_wh=(W, H)
    )
    timer["tracking"] += (time.perf_counter() - t0) * 1000.0
    wall_s = time.perf_counter() - t_wall
    detector.last_timings = {k: timer.get(k, 0.0) for k in BENCHMARK_STEPS}
    detector.last_wall_s = wall_s
    if verbose:
        detector.print_benchmark(T, batch_size, wall_s)

    bboxes = torch.from_numpy(out).to(dev)
    info = {
        "timings": detector.last_timings,
        "wall_s": wall_s,
        "meta": {"fps": fps, "width": W, "height": H, "num_frames": T},
        "backend": backend,
    }
    return bboxes, info


# --------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------
def _cross_check(
    det: VGGHeadDetector,
    video: Path,
    bboxes: torch.Tensor,
    T: int,
    W: int,
    H: int,
    *,
    batch_size: int,
    conf: float,
    nms_iou: float,
    track_iou: float,
    keep_top_k: int,
) -> str:
    """Re-run the whole-video path (load_video_gpu + direct call) on one
    video and compare it with the combined-loop result. Returns a one-line
    report; the 8 GiB budget keeps long videos off this path.

    The comparison is NaN-aware: [NaN, ..., -1] rows must match in position,
    and all other values must be bit-exact.
    """
    whole_bytes = T * 3 * W * H
    if whole_bytes > 8 * 2**30:
        return (
            "Cross-check skipped — whole-video GPU tensor would need "
            f"~{whole_bytes / 2 ** 30:.1f} GiB (> 8 GiB budget); the "
            f"combined loop is the only viable path for this video"
        )
    try:
        t0 = time.perf_counter()
        frames, _meta = load_video_gpu(video)
        t_dec = time.perf_counter() - t0
        bboxes_ref = det(
            frames,
            batch_size=batch_size,
            conf_threshold=conf,
            nms_iou_threshold=nms_iou,
            track_iou_threshold=track_iou,
            keep_top_k=keep_top_k,
        )
        both_nan = torch.isnan(bboxes_ref) & torch.isnan(bboxes)
        diff = (bboxes_ref != bboxes) & ~both_nan
        n_diff = int(diff.sum().item())
        if n_diff:
            rows_diff = torch.where(diff.any(dim=1))[0]
            b1, b2 = bboxes[rows_diff], bboxes_ref[rows_diff]
            d = (b2 - b1).abs()
            fin4 = ~(torch.isnan(b1[:, :4]) | torch.isnan(b2[:, :4]))
            finc = ~(torch.isnan(b1[:, 4]) | torch.isnan(b2[:, 4]))
            bmax_s = (
                f"{float(d[:, :4][fin4].max()):.2f} px"
                if fin4.any()
                else "n/a (presence/absence flip)"
            )
            smax_s = f"{float(d[:, 4][finc].max()):.2e}" if finc.any() else "n/a"
            cmp_txt = (
                f"differs on {int(rows_diff.numel())}/{T} frames "
                f"(max box {bmax_s}, max conf {smax_s})"
            )
        else:
            cmp_txt = "bit-exact vs combined loop"
        return f"Cross-check (whole-video decode {t_dec:.2f}s): {cmp_txt}"
    except Exception as e:  # noqa: BLE001 - cross-check is best-effort
        return (
            f"Cross-check unavailable ({type(e).__name__}: {e}); "
            f"the combined-loop result stands"
        )


def _process_video(
    det: VGGHeadDetector,
    video: Path,
    *,
    batch_size: int,
    conf: float,
    nms_iou: float,
    track_iou: float,
    keep_top_k: int,
    stride: int,
    do_cross_check: bool,
    show_benchmark: bool,
) -> dict:
    """One combined decode+inference pass over one video, plus the optional
    whole-video cross-check. Returns a record dict (bboxes kept on device)."""
    torch.cuda.reset_peak_memory_stats(det.device)
    t0 = time.perf_counter()
    bboxes, info = detect_video(
        video,
        detector=det,
        batch_size=batch_size,
        conf_threshold=conf,
        nms_iou_threshold=nms_iou,
        track_iou_threshold=track_iou,
        keep_top_k=keep_top_k,
        stride=stride,
        verbose=show_benchmark,
    )
    cold_s = time.perf_counter() - t0
    T, meta = bboxes.shape[0], info["meta"]
    rows = bboxes.cpu().numpy()
    # NOTE: dict order matters — peak_gib is read before the cross-check
    # allocates the whole-video tensor, so the reported peak covers only the
    # combined pass.
    return {
        "video": video,
        "bboxes": bboxes,
        "T": T,
        "fps": meta["fps"],
        "W": meta["width"],
        "H": meta["height"],
        "cold_s": cold_s,
        "steady_s": info["wall_s"],
        "ms_f": info["wall_s"] / T * 1000.0,
        "backend": info["backend"],
        "peak_gib": torch.cuda.max_memory_allocated(det.device) / 1e9,
        "n_face": int((rows[:, 4] >= 0).sum()),
        "cross_check": (
            _cross_check(
                det,
                video,
                bboxes,
                T,
                meta["width"],
                meta["height"],
                batch_size=batch_size,
                conf=conf,
                nms_iou=nms_iou,
                track_iou=track_iou,
                keep_top_k=keep_top_k,
            )
            if do_cross_check
            else "Cross-check skipped (--no-cross-check)"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate per-frame face boxes with VGGHeads (L or M), "
        "box-only trace, NVDEC, FP16 channels-last, fast NMS."
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="detector size (default: l)",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="input video, or a .txt file with one video path "
        "per line (blank lines and # comments ignored, "
        "relative paths resolve against the list file's "
        "directory); ",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="root directory for relative video paths in a list "
        "(default: none)",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=1, help="frame stride (1 = every frame, 2 = every other frame, etc.)")
    parser.add_argument("--conf", type=float, default=0.5, help="confidence threshold")
    parser.add_argument("--nms-iou", type=float, default=0.5, help="NMS IoU threshold")
    parser.add_argument(
        "--track-iou", type=float, default=0.3, help="tracker IoU threshold"
    )
    parser.add_argument("--keep-top-k", type=int, default=16)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument(
        "--filter",
        dest="resize_filter",
        choices=sorted(RESIZE_FILTERS),
        default="antialias",
        help="resize kernel in preprocess",
    )
    parser.add_argument(
        "--no-cross-check",
        action="store_true",
        help="skip the whole-video cross-check pass (in list mode "
        "only the first video is cross-checked anyway, to "
        "keep runtime linear)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="single video: output .npy (default: "
        "bboxes_sample_<model>.npy next to this script); "
        "video list: output directory, one .npy per video "
        "(default: the list file's directory)",
    )
    args = parser.parse_args()

    print(f"Model: vgg_heads_{args.model} (box-only trace)")

    # Resolve + validate inputs before paying the detector build cost.
    list_mode = False
    if args.video is None:
        if args.root is None:
            parser.error("--video or --root is required")
        list_mode = True
        videos = sorted(args.root.glob("**/*.mp4"))
        assert len(videos) > 0, f"no .mp4 videos found under: {args.root}"
        if args.output is not None and args.output.suffix.lower() == ".npy":
            raise SystemExit(
                "error: with a video list, --output must be a " "directory"
            )
        out_dir = args.output if args.output is not None else args.root
        out_dir = out_dir.resolve()
        assert out_dir.is_dir(), f"output directory not found: {out_dir}"
    elif args.video.suffix.lower() == ".txt":
        if args.root is None:
            parser.error("--root is required when --video is a list")
        list_mode = True
        try:
            videos = read_video_list(args.video, base=args.root)
            assert len(videos) > 0, f"video list is empty: {args.video}"
        except RuntimeError as e:
            raise SystemExit(f"error: {e}")
        if args.output is not None and args.output.suffix.lower() == ".npy":
            raise SystemExit(
                "error: with a video list, --output must be a " "directory"
            )
        out_dir = args.output if args.output is not None else args.video.parent
        out_dir = out_dir.resolve()
        assert out_dir.is_dir(), f"output directory not found: {out_dir}"
    else:
        videos = [args.video]
        out_dir = None
    if len(videos) == 1:
        print(f"Video: {videos[0]}")
    else:
        print(f"Video list: {args.video} — {len(videos)} videos") 

    t0 = time.perf_counter()
    det = VGGHeadDetector(
        weights_path=args.model, precision=args.precision, preprocess_filter=args.resize_filter
    )
    t_build = time.perf_counter() - t0
    print(
        f"Detector built in {t_build:.2f}s (one-time: weights, {args.precision.upper()}, "
        f"channels-last, cuDNN warmup)"
    )

    for i, video in enumerate(tqdm(videos, dynamic_ncols=True, desc="Processing"), 1):
        if list_mode:
            output_file = out_dir / video.relative_to(args.root).with_suffix(".pt")
        else:
            output_file = (
                args.output
                if args.output is not None
                else HERE / f"bboxes_sample_{args.model}.pt"
            )
        
        try:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            output_file.touch(exist_ok=False)
        except FileExistsError:
            continue  # skip already-processed videos in a list

        try:
            rec = _process_video(
                det,
                video,
                batch_size=args.batch_size,
                conf=args.conf,
                nms_iou=args.nms_iou,
                track_iou=args.track_iou,
                keep_top_k=args.keep_top_k,
                stride=args.stride,
                do_cross_check=(not args.no_cross_check) and (not list_mode or i == 1),
                show_benchmark=not list_mode,
            )
            if list_mode and i > 1 and not args.no_cross_check:
                rec["cross_check"] = "Cross-check skipped (list mode: first video only)"
            torch.save(rec["bboxes"], output_file)
        except KeyboardInterrupt:
            print("\nInterrupted by user; exiting")
            output_file.unlink(missing_ok=True)
            break
        except Exception as e:
            output_file.unlink(missing_ok=True)
            if list_mode:
                print(f"\nError processing {video}: {type(e).__name__}: {e}")
            else:
                raise


if __name__ == "__main__":
    main()
