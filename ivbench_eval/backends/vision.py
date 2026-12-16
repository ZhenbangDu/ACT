"""Vision backends: subject detection (Sep. + Layout), frame extraction.

Subject detector = open-vocab, queried by the sample's subject text, returning
a normalized box per frame or None. Primary = **Grounded-SAM2**
(Grounding-DINO box + SAM 2 mask, returns the mask's tight bbox) per the metric
spec; **YOLOE** is the fast fallback (open-vocab det+masks in one model). Both
subclass the same ``set_query``/``detect``→Region interface. A detection error / no-box on a
frame must NOT fail-open to "no overlap" (that would score perfect separation);
callers use the median-area fallback + raise-if-blind rule from
``SubjectTrack.resolve``.

Frame extraction pulls N evenly spaced RGB frames (path, timestamp) via OpenCV.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

from ivbench_eval.schema import Region


# --------------------------------------------------------------------------- #
# Subject detector
# --------------------------------------------------------------------------- #
@runtime_checkable
class SubjectDetector(Protocol):
    def set_query(self, query: str) -> None: ...
    def detect(self, image_path: str) -> Optional[Region]: ...


class SubjectDetectorUnavailable(RuntimeError):
    pass


def _finite_box_or_raise(x0, y0, x1, y1, ctx: str):
    """Validate a pixel/normalized box: all coords finite, x1>x0, y1>y0, AND the
    extents (x1-x0, y1-y0) finite (opposite extreme coords can overflow the
    subtraction to inf). A NaN/inf/reversed box is schema drift → raise (never
    silently drop to no-subject, which would fake-pass occlusion). Returns
    (x0,y0,x1,y1) as floats."""
    import math as _m
    vals = [float(x0), float(y0), float(x1), float(y1)]
    if not all(_m.isfinite(v) for v in vals):
        raise SubjectDetectorUnavailable(f"{ctx}: non-finite box {vals}")
    if vals[2] <= vals[0] or vals[3] <= vals[1]:
        raise SubjectDetectorUnavailable(f"{ctx}: reversed/zero box {vals}")
    if not (_m.isfinite(vals[2] - vals[0]) and _m.isfinite(vals[3] - vals[1])):
        raise SubjectDetectorUnavailable(f"{ctx}: box extent overflows {vals}")
    return vals


class GroundedSAM2Detector:
    """Open-vocab subject detector = Grounding-DINO family (box) + SAM 2 (mask).

    Per frame, the text
    query drives Grounding-DINO to a box, SAM 2 refines it to a segmentation
    mask, and we return the mask's TIGHT bounding box (a mask bbox is tighter
    than the raw detector box → a more accurate subject extent for the
    occlusion ``rS`` term). Largest instance is chosen.

    Detector: the HF ``IDEA-Research/grounding-dino-*`` transformers model
    (open-weights). (MM-Grounding-DINO is a stronger drop-in if you point
    ``gdino_model`` at its checkpoint; not auto-selected here.) SAM 2 via the
    ``sam2`` package. Import-guarded; ``require=True`` (default) raises rather
    than degrading Sep./Layout silently.

    NOTE: occlusion here still uses the mask's BOUNDING BOX (via the shared
    Region math), not per-pixel mask IoU. The tight mask-bbox already fixes the
    gross box-overestimation of subject area; full pixel-mask occlusion is a
    documented future refinement (would carry the mask through evaluate.py).
    """

    def __init__(self, box_threshold: float = 0.25, text_threshold: float = 0.25,
                 device: Optional[str] = None, require: bool = True,
                 gdino_model: str = "IDEA-Research/grounding-dino-base",
                 sam2_cfg: str = "facebook/sam2.1-hiera-large") -> None:
        self._box_t = box_threshold
        self._text_t = text_threshold
        self._query = ""
        self._device = device
        self._gdino = None
        self._gproc = None
        self._sam = None
        try:  # pragma: no cover - needs the libs + weights
            self._load(gdino_model, sam2_cfg)
        except Exception as exc:  # pragma: no cover
            if require:
                raise SubjectDetectorUnavailable(
                    "Grounded-SAM2 is required for Sep./Layout scoring "
                    "(pip install transformers sam2; ensure GroundingDINO + "
                    f"SAM2 weights are reachable). Underlying: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

    def _load(self, gdino_model, sam2_cfg):  # pragma: no cover
        import torch  # noqa: F401
        from transformers import (AutoModelForZeroShotObjectDetection,
                                   AutoProcessor)
        self._gproc = AutoProcessor.from_pretrained(gdino_model)
        self._gdino = AutoModelForZeroShotObjectDetection.from_pretrained(gdino_model)
        if self._device:
            self._gdino = self._gdino.to(self._device)
        self._gdino.eval()
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore
        sam_kwargs = {"device": self._device} if self._device else {}
        self._sam = SAM2ImagePredictor.from_pretrained(sam2_cfg, **sam_kwargs)

    def set_query(self, query: str) -> None:
        # Grounding-DINO wants a lowercase, period-terminated prompt.
        q = (query or "").strip().lower()
        self._query = (q + ".") if q and not q.endswith(".") else q

    def detect(self, image_path: str) -> Optional[Region]:  # pragma: no cover
        if self._gdino is None or self._sam is None or not self._query:
            return None
        import numpy as np
        import torch
        from PIL import Image

        with Image.open(image_path) as im:
            im = im.convert("RGB")
            W, H = im.size
            arr = np.asarray(im)

        inp = self._gproc(images=im, text=self._query, return_tensors="pt")
        if self._device:
            inp = {k: v.to(self._device) for k, v in inp.items()}
        with torch.no_grad():
            out = self._gdino(**inp)
        # transformers>=5 renamed `box_threshold` -> `threshold`; support both.
        try:
            post_all = self._gproc.post_process_grounded_object_detection(
                out, inp["input_ids"], threshold=self._box_t,
                text_threshold=self._text_t, target_sizes=[(H, W)],
            )
        except TypeError:
            post_all = self._gproc.post_process_grounded_object_detection(
                out, inp["input_ids"], box_threshold=self._box_t,
                text_threshold=self._text_t, target_sizes=[(H, W)],
            )
        # ONE image in → exactly ONE post-process result. Any other count is
        # schema drift (not mergeable), not "no detection".
        if not isinstance(post_all, (list, tuple)) or len(post_all) != 1:
            raise SubjectDetectorUnavailable(
                f"Grounding-DINO post_process returned "
                f"{len(post_all) if hasattr(post_all, '__len__') else '?'} results "
                "(expected 1); schema drift."
            )
        post = post_all[0]
        # STRICT: a MISSING "boxes" key or a non-sized boxes is schema drift →
        # raise (a valid no-detection is a PRESENT, empty, sized boxes tensor).
        if not isinstance(post, dict) or "boxes" not in post:
            raise SubjectDetectorUnavailable(
                "Grounding-DINO post_process result has no 'boxes' field; schema "
                "drift, refusing to score occlusion as perfect."
            )
        boxes = post["boxes"]
        # POSITIVE type check: a real box container is a torch.Tensor / ndarray /
        # list / tuple (ordered, indexable rows). Anything else — dict, set,
        # str, frozenset, generator — is drift even if it has a __len__.
        import numpy as _np
        _ok_types = [list, tuple, _np.ndarray]
        try:
            import torch as _torch  # noqa: PLC0415
            _ok_types.append(_torch.Tensor)
        except Exception:
            pass
        if not isinstance(boxes, tuple(_ok_types)):
            raise SubjectDetectorUnavailable(
                f"Grounding-DINO 'boxes' is {type(boxes).__name__}, not a tensor/"
                "array/list of boxes; drift."
            )
        if len(boxes) == 0:
            return None                 # valid: query genuinely not found here
        # Validate EVERY box (a NaN/inf/reversed box anywhere is schema drift,
        # even a non-winning one), then pick the largest by area.
        parsed = []
        for i in range(len(boxes)):
            b = boxes[i]
            try:
                raw = [float(b[0]), float(b[1]), float(b[2]), float(b[3])]
            except Exception as exc:
                raise SubjectDetectorUnavailable(
                    f"Grounding-DINO box[{i}]={b!r} unparseable ({exc}); drift."
                ) from exc
            parsed.append(_finite_box_or_raise(*raw, ctx=f"GroundingDINO box[{i}]"))
        best_box = max(parsed, key=lambda v: (v[2] - v[0]) * (v[3] - v[1]))

        # SAM2 mask for the chosen box; tight bbox of the mask is the subject.
        self._sam.set_image(arr)
        masks, scores, _ = self._sam.predict(
            box=np.array(best_box)[None, :], multimask_output=False
        )
        m = masks[0] if masks is not None and len(masks) else None
        if m is not None and getattr(m, "ndim", 0) == 3:
            m = m[0]
        if m is not None and bool(m.any()):
            ys, xs = np.where(m > 0)
            x0, x1 = xs.min() / W, (xs.max() + 1) / W
            y0, y1 = ys.min() / H, (ys.max() + 1) / H
        else:  # SAM2 empty → fall back to the raw detector box (clipped to frame)
            x0 = min(max(best_box[0] / W, 0.0), 1.0)
            y0 = min(max(best_box[1] / H, 0.0), 1.0)
            x1 = min(max(best_box[2] / W, 0.0), 1.0)
            y1 = min(max(best_box[3] / H, 0.0), 1.0)
            if x1 - x0 <= 0 or y1 - y0 <= 0:
                # the detector DID find the subject, but its box lies (almost)
                # entirely outside the frame and SAM produced no mask. That is a
                # detector/geometry anomaly, NOT "subject absent" — raise rather
                # than return None (which would fake-pass non-occlusion).
                raise SubjectDetectorUnavailable(
                    f"Grounding-DINO box {best_box} clips to zero area in-frame "
                    "and SAM2 mask is empty; cannot localize a present subject."
                )
        w, h = x1 - x0, y1 - y0
        if w <= 0 or h <= 0:
            return None
        return Region(x=x0, y=y0, w=w, h=h)


class YoloEDetector:
    """Fast fallback: YOLOE (open-vocab detection + native masks, 1 model).

    Survey pick for the speed path (dominates YOLO-World on accuracy+speed+masks).
    Drop-in Region detector; box is the mask's tight bbox when a mask is present.
    """

    def __init__(self, weights: str = "yoloe-v8l-seg.pt",
                 conf: float = 0.10, require: bool = True) -> None:
        self._conf = conf
        self._query = ""
        self._model = None
        try:
            from ultralytics import YOLOE  # type: ignore
            self._model = YOLOE(weights)
        except Exception as exc:  # pragma: no cover
            if require:
                raise SubjectDetectorUnavailable(
                    "YOLOE is required for Sep./Layout scoring "
                    "(pip install -U ultralytics; ensure YOLOE weights are "
                    f"reachable). Underlying: {type(exc).__name__}: {exc}"
                ) from exc

    def set_query(self, query: str) -> None:  # pragma: no cover
        self._query = (query or "").strip()
        if self._model is not None and self._query:
            self._model.set_classes(
                [self._query], self._model.get_text_pe([self._query])
            )

    def detect(self, image_path: str) -> Optional[Region]:  # pragma: no cover
        if self._model is None:
            return None
        if not self._query:            # guard: no active query → no stale detections
            return None
        from PIL import Image
        with Image.open(image_path) as im:
            W, H = im.size
        res = self._model.predict(image_path, conf=self._conf, verbose=False)
        # ultralytics predict() on ONE image returns a list with EXACTLY one
        # Results. None / bare [] / >1 results = schema drift, not "no detection"
        # (no-detection is a present Results with length-0 .boxes).
        if res is None or not isinstance(res, list) or len(res) != 1:
            raise SubjectDetectorUnavailable(
                f"YOLOE predict() returned {type(res).__name__} of "
                f"{len(res) if isinstance(res, list) else '?'} (expected a "
                "1-element Results list); schema drift."
            )
        r0 = res[0]
        # a Results object MUST expose a non-None .boxes that is a real Boxes
        # (len-able with .xyxy). Absence/None/wrong-type is drift, not
        # "no detection" (which is a present Boxes of length 0).
        boxes = getattr(r0, "boxes", None)
        if boxes is None or not hasattr(boxes, "xyxy"):
            raise SubjectDetectorUnavailable(
                "YOLOE Results has no valid .boxes (Boxes with .xyxy); schema drift."
            )
        # Materialize the iteration FIRST and cross-check it against len(boxes)
        # BEFORE trusting either — a container that reports len 0 but iterates
        # one box (or vice-versa) is a contradictory/drift object, not a valid
        # no-detection. (Don't early-return on len==0 alone.)
        box_list = list(boxes)
        # a real ultralytics Boxes is always sized; an UNSIZED .xyxy-carrying
        # object is schema drift → raise (do NOT fall back to the iterated count,
        # which would let an unsized zero-box iterable read as no-detection).
        try:
            reported = len(boxes)
        except TypeError as exc:
            raise SubjectDetectorUnavailable(
                f"YOLOE boxes object is unsized ({exc}); schema drift."
            ) from exc
        if reported != len(box_list):
            raise SubjectDetectorUnavailable(
                f"YOLOE boxes reports len={reported} but iterated {len(box_list)}; "
                "contradictory container, schema drift."
            )
        if len(box_list) == 0:
            return None                 # valid: query not found on this frame
        masks = getattr(r0, "masks", None)   # YOLOE seg models carry masks
        best, best_area, best_i = None, -1.0, -1
        for i, b in enumerate(box_list):
            # a malformed box is schema drift, not "no subject" → raise
            try:
                raw = [float(v) for v in b.xyxy[0]]
            except Exception as exc:
                raise SubjectDetectorUnavailable(
                    f"YOLOE box[{i}] has no parseable xyxy ({exc}); schema drift."
                ) from exc
            x0, y0, x1, y1 = _finite_box_or_raise(*raw, ctx=f"YOLOE box[{i}]")
            # _finite_box_or_raise already guarantees x1>x0, y1>y0 (positive area)
            area = (x1 - x0) * (y1 - y0)
            if area > best_area:
                best_area, best_i = area, i
                best = Region(x=x0 / W, y=y0 / H, w=(x1 - x0) / W, h=(y1 - y0) / H)
        if best is None:
            raise SubjectDetectorUnavailable(
                f"YOLOE boxes len={len(box_list)} but no usable box parsed; drift."
            )
        # prefer the mask's tight bbox for the chosen instance (survey: masks
        # give a more accurate subject extent than the raw detector box). Use
        # masks.xy (polygons already in ORIGINAL-image pixel coords — this
        # respects Ultralytics letterbox/resize; raw masks.data is a padded grid
        # in a different frame and would shift the box).
        if masks is not None:
            try:
                import numpy as np
                xy = masks.xy[best_i]  # (N,2) polygon in original-image pixels
                pts = np.asarray(xy, dtype=float)
                if pts.ndim == 2 and pts.shape[0] >= 3 and np.isfinite(pts).all():
                    x0p, y0p = pts[:, 0].min(), pts[:, 1].min()
                    x1p, y1p = pts[:, 0].max(), pts[:, 1].max()
                    if x1p > x0p and y1p > y0p:
                        best = Region(x=x0p / W, y=y0p / H,
                                      w=(x1p - x0p) / W, h=(y1p - y0p) / H)
            except Exception:
                pass  # mask refinement is best-effort; the box already stands
        return best


@dataclass
class SubjectTrack:
    """Per-frame subject boxes with the fail-closed resolution rule.

    ``by_frame`` maps frame_path -> Region|None (raw detections). ``resolve``
    fills None frames with the median-area detected box; if NO frame detected
    anything it raises (occlusion/layout cannot be scored → recorded as a real
    per-item error, never a fake perfect score).
    """

    by_frame: dict[str, Optional[Region]]

    def resolve(self, query: str) -> dict[str, Region]:
        found = sorted((b for b in self.by_frame.values() if b is not None),
                       key=lambda r: r.w * r.h)
        if not found:
            raise SubjectDetectorUnavailable(
                f"subject detector found no {query!r} box in ANY of "
                f"{len(self.by_frame)} frames — cannot score occlusion/layout"
            )
        fallback = found[len(found) // 2]
        return {fp: (b if b is not None else fallback)
                for fp, b in self.by_frame.items()}


class FakeSubjectDetector:
    """Returns a fixed box per path (offline tests). None = no detection."""

    def __init__(self, by_path: dict[str, Optional[Region]] | None = None,
                 default: Optional[Region] = None) -> None:
        self._by_path = by_path or {}
        self._default = default
        self._query = ""

    def set_query(self, query: str) -> None:
        self._query = query

    def detect(self, image_path: str) -> Optional[Region]:
        return self._by_path.get(image_path, self._default)


# --------------------------------------------------------------------------- #
# Frame extraction
# --------------------------------------------------------------------------- #
def extract_frames(video_path: str, out_dir: str, n: int,
                   duration_sec: float) -> list[tuple[str, float]]:
    """Extract ``n`` evenly spaced RGB frames → (png_path, timestamp_sec).

    Uses OpenCV; raises if the video can't be opened (never returns [] silently).
    Timestamps are evenly spaced over [0, duration_sec].
    """
    import cv2  # type: ignore

    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if total <= 0 and fps > 0:
            total = int(round(fps * duration_sec))
        n = max(1, n)
        out: list[tuple[str, float]] = []
        for i in range(n):
            frac = 0.0 if n == 1 else i / (n - 1)
            ts = frac * duration_sec
            fidx = int(round(frac * max(0, total - 1))) if total > 0 else 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok:
                continue
            p = os.path.join(out_dir, f"frame_{i:03d}.png")
            cv2.imwrite(p, frame)
            out.append((p, ts))
        if not out:
            raise RuntimeError(f"decoded 0 frames from {video_path}")
        return out
    finally:
        cap.release()
