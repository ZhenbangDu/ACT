"""OCR backend — PP-OCR (PaddleOCR PP-OCRv5/v6) scene-text det + rec.

Interface:  OCRBackend.read_frame(image_path) -> list[OCRSpan]
returns every recognized text span on the frame with a normalized box + string,
so the caller can match by content and know where the text landed.

PP-OCR provides scene-text detection and recognition with localized boxes.

Real impl loads PP-OCR lazily and caches it; FakeOCR returns scripted spans for
offline tests. The metric core depends only on ``OCRSpan`` + ``OCRBackend``,
never on paddle directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

from ivbench_eval.schema import Region


@dataclass
class OCRSpan:
    text: str
    conf: float
    box: Optional[Region]   # normalized; None if the backend does not localize


@runtime_checkable
class OCRBackend(Protocol):
    def read_frame(self, image_path: str) -> list[OCRSpan]:
        """Recognize ALL text spans on a full frame (normalized boxes)."""
        ...


def spans_in_region(spans: list[OCRSpan], region: Region,
                    iou_floor: float = 0.0) -> list[OCRSpan]:
    """Spans whose box-center falls inside ``region`` (or all, if unlocalized).

    Center-in-region keeps a big decorative caption from leaking into a small
    event's crop while still catching text whose box slightly overflows.
    """
    from ivbench_eval.aggregate import _inter_area  # local: avoid cycle at import

    keep: list[OCRSpan] = []
    for s in spans:
        if s.box is None:
            keep.append(s)
            continue
        cx = s.box.x + s.box.w / 2.0
        cy = s.box.y + s.box.h / 2.0
        if (region.x <= cx <= region.x + region.w
                and region.y <= cy <= region.y + region.h):
            keep.append(s)
        elif iou_floor > 0 and _inter_area(s.box, region) > iou_floor * max(
            1e-9, s.box.w * s.box.h
        ):
            keep.append(s)
    return keep


def concat_text(spans: list[OCRSpan]) -> str:
    """Reading-order-ish concatenation (top-to-bottom, left-to-right)."""
    def key(s: OCRSpan):
        if s.box is None:
            return (0.0, 0.0)
        return (round(s.box.y, 2), s.box.x)
    return " ".join(s.text for s in sorted(spans, key=key) if s.text)


# --------------------------------------------------------------------------- #
# Real backend: PP-OCR (scene-text)
# --------------------------------------------------------------------------- #
class PPOCRBackend:
    """PP-OCR (PaddleOCR PP-OCRv5/v6) SCENE-TEXT backend — det + rec + per-line
    quad boxes, normalized to [0,1].

    PP-OCR provides localized scene-text boxes and recognized strings.

    Loads once (cached). RAISES on import/parse failure — never silent-empty,
    which would fake-pass every text metric. An image with genuinely NO text is
    a valid empty result (returns []); an unparseable engine response raises.
    """

    def __init__(self, lang: str = "en", ocr_version: str = "PP-OCRv6",
                 use_gpu: bool = True, enable_mkldnn: Optional[bool] = False) -> None:
        self._lang = lang
        self._ocr_version = ocr_version
        self._use_gpu = use_gpu  # NOTE: paddleocr>=3 auto-selects device;
        # kept for API compat, not passed (constructor arg name varies by version).
        # enable_mkldnn: paddleocr>=3 on CPU with paddle>=3.3 + the new PIR
        # executor crashes inside the oneDNN (MKL-DNN) op path
        #   NotImplementedError: ConvertPirAttribute2RuntimeAttribute not support
        #   [pir::ArrayAttribute<pir::DoubleAttribute>]  (onednn_instruction.cc)
        # so we DISABLE oneDNN by default (enable_mkldnn=False). The FLAGS_use_mkldnn=0
        # env var does NOT take effect through paddlex's static predictor — only this
        # explicit kwarg does. Set enable_mkldnn=None to leave paddle's default.
        self._enable_mkldnn = enable_mkldnn
        self._engine = None
        self._api = None   # "predict" (paddleocr>=3) | "ocr" (legacy 2.x)

    def _ensure(self):
        if self._engine is not None:
            return
        try:
            from paddleocr import PaddleOCR  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "PP-OCR backend requires `paddleocr` (pip install paddleocr "
                "paddlepaddle-gpu, or paddlepaddle for CPU). Import failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        # paddleocr>=3 constructor takes ocr_version + lang and exposes predict();
        # 2.x takes use_angle_cls/lang and exposes ocr(). We fall back to the 2.x
        # signature ONLY for the specific "unexpected keyword argument" TypeError
        # (an old paddleocr that doesn't know ocr_version) — NOT for arbitrary
        # internal load failures, which must surface. If the fallback triggers we
        # WARN that ocr_version is unhonored (the 2.x default model runs).
        try:  # pragma: no cover - needs the lib
            v3_kwargs = {"ocr_version": self._ocr_version, "lang": self._lang}
            # Video frames are upright, so document orientation and unwarping
            # preprocessing are disabled while text detection stays enabled.
            for _k in ("use_doc_orientation_classify", "use_doc_unwarping",
                       "use_textline_orientation"):
                v3_kwargs[_k] = False
            if self._enable_mkldnn is not None:
                v3_kwargs["enable_mkldnn"] = self._enable_mkldnn
            try:
                self._engine = PaddleOCR(**v3_kwargs)
            except TypeError as mk_exc:  # pragma: no cover
                # a paddleocr build that doesn't accept enable_mkldnn → retry
                # without it (ONLY for that exact signature mismatch); any other
                # TypeError propagates to the ocr_version fallback / surfaces.
                import re as _re0
                if ("enable_mkldnn" in v3_kwargs
                        and _re0.search(
                            r"unexpected keyword argument ['\"]enable_mkldnn['\"]",
                            str(mk_exc))):
                    v3_kwargs.pop("enable_mkldnn", None)
                    self._engine = PaddleOCR(**v3_kwargs)
                else:
                    raise
            self._api = "predict" if hasattr(self._engine, "predict") else "ocr"
        except TypeError as exc:  # pragma: no cover
            msg = str(exc)
            # ONLY the specific "unexpected keyword argument 'ocr_version'"
            # signature mismatch triggers the 2.x fallback — match the tokens
            # ADJACENTLY so an unrelated "unexpected keyword 'device'" error that
            # merely mentions ocr_version elsewhere does NOT fall back.
            import re as _re
            sig = _re.search(r"unexpected keyword argument ['\"]ocr_version['\"]", msg)
            if not sig:
                raise
            # The requested OCR version must be available for a pinned run.
            raise RuntimeError(
                f"installed paddleocr does not accept ocr_version={self._ocr_version!r} "
                f"(too old for the pinned recogniser). It would silently score with its own default "
                f"while the results claim {self._ocr_version!r}. Install paddleocr>=3.7."
            )

    # OCR spans are cached by frame and recognizer version. The companion
    # metadata file is written after the spans so incomplete caches are ignored.
    def read_frame(self, image_path: str) -> "list[OCRSpan]":
        import os, json as _json
        cache = image_path + ".ocr.json"
        meta = image_path + ".ocr.meta.json"
        if os.path.exists(cache):
            try:
                got = _json.load(open(meta)).get("ocr_version")
            except Exception:
                got = None
            if got == self._ocr_version:
                try:
                    raw = _json.load(open(cache))
                    out = []
                    for d in raw:
                        b = d.get("box")
                        out.append(OCRSpan(text=d.get("text", ""),
                                           conf=float(d.get("conf", 0.0)),
                                           box=(Region(**b) if b else None)))
                    return out
                except Exception:
                    pass                   # corrupt cache -> recompute
        spans = self._read_frame_uncached(image_path)
        try:
            ser = []
            for sp in (spans or []):
                b = getattr(sp, "box", None)
                ser.append({"text": getattr(sp, "text", ""),
                            "conf": float(getattr(sp, "conf", 0.0)),
                            "box": ({"x": b.x, "y": b.y, "w": b.w, "h": b.h} if b else None)})
            tmp = cache + ".tmp"
            with open(tmp, "w") as fh:
                _json.dump(ser, fh)
            os.replace(tmp, cache)
            tmp = meta + ".tmp"
            with open(tmp, "w") as fh:
                _json.dump({"ocr_version": self._ocr_version,
                            "lang": self._lang,
                            "backend": "pp-ocr"}, fh)
            os.replace(tmp, meta)
        except Exception:
            pass                           # caching is best-effort
        return spans
    def _read_frame_uncached(self, image_path: str) -> list[OCRSpan]:
        self._ensure()
        from PIL import Image
        with Image.open(image_path) as im:
            W, H = im.size
        if self._api == "predict":  # pragma: no cover - needs the lib
            res = self._engine.predict(image_path)  # type: ignore[attr-defined]
            return _parse_ppocr_predict(res, W, H)
        res = self._engine.ocr(image_path)  # type: ignore[attr-defined]
        return _parse_ppocr_legacy(res, W, H)


# Import alias for the scene-text OCR backend.
PaddleOCRVLBackend = PPOCRBackend


def _box_from_quad(quad, W: int, H: int) -> Region:
    """Normalized bbox of a text polygon. A valid text quad has >=3 corner
    points, all finite, spanning a positive POLYGON area (shoelace) — this
    rejects a point, a 2-pt segment, collinear/diagonal points (zero polygon
    area but non-zero bbox), and NaN/inf. Anything malformed → ValueError
    (callers treat as schema drift)."""
    import math as _math
    pts = list(quad)
    if len(pts) < 3:
        raise ValueError(f"polygon needs >=3 points, got {len(pts)}: {quad!r}")
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    if not all(_math.isfinite(v) for v in xs + ys):
        raise ValueError(f"polygon has non-finite coords: {quad!r}")
    # shoelace polygon area (0 for collinear points → reject). Threshold is a
    # sub-pixel epsilon so a genuine tiny glyph box survives while a truly
    # collinear/zero-area quad is rejected.
    area2 = 0.0
    for i in range(len(pts)):
        x1p, y1p = xs[i], ys[i]
        x2p, y2p = xs[(i + 1) % len(pts)], ys[(i + 1) % len(pts)]
        area2 += x1p * y2p - x2p * y1p
    # overflow/NaN in the accumulator (extreme finite coords) is itself invalid
    if not _math.isfinite(area2) or abs(area2) < 0.5:   # <0.25 px^2 → degenerate
        raise ValueError(f"degenerate/non-finite-area polygon: {quad!r}")
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"degenerate (zero-extent) polygon: {quad!r}")
    rx, ry = x0 / W, y0 / H
    rw, rh = (x1 - x0) / W, (y1 - y0) / H
    import math as _m2
    if not all(_m2.isfinite(v) for v in (rx, ry, rw, rh)):
        raise ValueError(f"polygon normalizes to non-finite Region: {quad!r}")
    return Region(x=rx, y=ry, w=rw, h=rh)


def _parse_ppocr_predict(res, W: int, H: int) -> list[OCRSpan]:  # pragma: no cover
    """Parse PaddleOCR>=3 predict() output. Each result exposes a dict via
    .json / ['res'] carrying parallel rec_texts / rec_scores / rec_polys (or
    dt_polys). Empty text lists are a VALID no-text frame → []; a result object
    present but with NO recognizable text field raises (unknown schema)."""
    # STRICT fail-closed: the ONLY valid empty is a list-typed rec_texts of
    # length 0. Anything else (bare [], non-dict block, missing rec_texts, a
    # non-list rec_texts, mismatched parallel arrays, malformed polys) is schema
    # drift → RAISE. Silently returning [] would fake-pass every text metric.
    if res is None:
        raise RuntimeError("PP-OCR predict() returned None (no result object).")
    # A predict() call for ONE image returns exactly one result object, possibly
    # wrapped in a 1-length list/tuple. >=2 results for one image is schema drift
    # (we call predict per-image), not a mergeable multi-page bag → RAISE.
    if isinstance(res, (list, tuple)):
        items = list(res)
        if len(items) == 0:
            raise RuntimeError("PP-OCR predict() returned an empty container "
                               "(expected exactly 1 result object per image).")
        if len(items) > 1:
            raise RuntimeError(
                f"PP-OCR predict() returned {len(items)} result objects for one "
                "image (expected 1); schema drift — refusing to merge/ignore."
            )
    else:
        items = [res]
    out: list[OCRSpan] = []
    for it in items:
        d = None
        j = getattr(it, "json", None)
        if isinstance(j, dict):
            d = j
        elif isinstance(it, dict):
            d = it
        elif hasattr(it, "get"):
            d = it
        block = d.get("res") if (isinstance(d, dict) and "res" in d) else d
        if not isinstance(block, dict):
            raise RuntimeError(
                f"PP-OCR predict() result is not a dict (got {type(block).__name__}); "
                "cannot parse — extend _parse_ppocr_predict rather than scoring 0."
            )
        if "rec_texts" not in block:
            raise RuntimeError(
                "PP-OCR predict() result dict has no 'rec_texts' key "
                f"(keys={list(block.keys())[:12]}); schema drift, refusing to "
                "silently score 0 text."
            )
        rec_texts = block["rec_texts"]
        # rec_texts MUST be a list/tuple (a scalar like 'abc' or 42 = drift, not
        # a valid one-char/empty read).
        if not isinstance(rec_texts, (list, tuple)):
            raise RuntimeError(
                f"PP-OCR 'rec_texts' is {type(rec_texts).__name__}, expected a "
                "list; schema drift."
            )
        n = len(rec_texts)
        rec_scores = _dig(block, ["rec_scores", "scores", "rec_score"])
        rec_polys = _dig(block, ["rec_polys", "dt_polys", "boxes", "polys"])
        # Validate parallel arrays FIRST (before the n==0 early-out): a
        # nonempty rec_scores/rec_polys with rec_texts==[] is schema drift, not
        # a valid no-text frame.
        if rec_scores is not None and _seq_len_or_raise(rec_scores, "rec_scores") != n:
            raise RuntimeError(
                f"PP-OCR rec_scores length != rec_texts {n}; schema drift."
            )
        if rec_polys is not None and _seq_len_or_raise(rec_polys, "rec_polys") != n:
            raise RuntimeError(
                f"PP-OCR rec_polys length != rec_texts {n}; schema drift."
            )
        if n == 0:
            continue  # canonical no-text frame (parallel arrays confirmed empty)
        for i in range(n):
            t = rec_texts[i]
            sc = _strict_conf(rec_scores[i]) if rec_scores is not None else 1.0
            box = None
            if rec_polys is not None:
                try:
                    box = _box_from_quad(rec_polys[i], W, H)
                except Exception as exc:
                    raise RuntimeError(
                        f"PP-OCR rec_polys[{i}]={rec_polys[i]!r} is malformed "
                        f"({exc}); schema drift."
                    ) from exc
            out.append(OCRSpan(text=str(t), conf=sc, box=box))
    return out


def _parse_ppocr_legacy(res, W: int, H: int) -> list[OCRSpan]:  # pragma: no cover
    """Parse paddleocr 2.x ocr() output: [[ [quad, (text, score)], ... ]].

    STRICT: the ONLY valid empty forms are the documented no-text results
    ``None`` / ``[None]`` / ``[[]]`` (batch of one image). A bare ``[]`` (no
    per-image entry at all), ``{}``, ``0``, ``[0]`` are schema drift → RAISE.
    All pages are iterated (not just res[0])."""
    if res is None:
        return []
    # PP-OCR 2.x canonically returns a LIST (not tuple). Require list exactly so
    # a stray tuple like `(None,)` / `[()]` cannot masquerade as valid empty.
    if not isinstance(res, list):
        raise RuntimeError(
            f"PP-OCR ocr() returned {type(res).__name__}, expected a list."
        )
    if len(res) == 0:
        # bare [] = NO per-image result at all → drift (a no-text image is
        # [None]/[[]], which still carries one per-image entry).
        raise RuntimeError(
            "PP-OCR ocr() returned a bare empty list (no per-image result); "
            "a genuine no-text image is [None] or [[]]. Schema drift."
        )
    out: list[OCRSpan] = []
    for page in res:
        if page is None or (isinstance(page, list) and len(page) == 0):
            continue                    # [None] / [[]] = no text on this image
        if not isinstance(page, list):  # tuple/other page = drift (not [[]] )
            raise RuntimeError(
                f"PP-OCR ocr() page is {type(page).__name__}, expected a list of "
                "lines; schema drift."
            )
        for line in page:
            try:
                quad, rec = line[0], line[1]
                txt, score = rec[0], rec[1]
            except Exception as exc:
                raise RuntimeError(
                    f"PP-OCR ocr() line has unexpected shape: {line!r} ({exc}); "
                    "extend _parse_ppocr_legacy."
                ) from exc
            out.append(OCRSpan(text=str(txt), conf=_strict_conf(score),
                               box=_box_from_quad(quad, W, H)))
    return out


def _seq_len_or_raise(x, name: str) -> int:
    """Length of a SIZED sequence (list/tuple/ndarray). A scalar or a lazy
    iterator has no meaningful length → schema drift (raise), NOT length 0
    (which would let `rec_scores=0` or `iter([...])` masquerade as an empty
    parallel array and fake-pass)."""
    if isinstance(x, (list, tuple)):
        return len(x)
    # numpy array (has shape + __len__) is fine; anything else is drift
    if hasattr(x, "shape") and hasattr(x, "__len__"):
        try:
            return len(x)
        except TypeError:
            pass
    raise RuntimeError(
        f"PP-OCR field {name!r} is {type(x).__name__}, not a sized sequence; "
        "schema drift (refusing to treat as empty)."
    )


def _strict_conf(v) -> float:
    """Coerce an OCR confidence to a float in [0,1], REJECTING bool, str/bytes,
    NaN/inf, and out-of-range values — but ACCEPTING python int/float AND numpy
    scalars (float32/float64), since PP-OCR v3 emits numpy scores. A bad conf
    must not silently pass or become NaN and be filtered as 'no text'."""
    import math as _m
    # reject python bool AND numpy.bool_ (both would coerce True->1.0; note
    # numpy.bool_.__name__ == 'bool' and it is NOT an int subclass, so match the
    # type directly), plus str/bytes.
    _is_np_bool = False
    try:
        import numpy as _np  # noqa: PLC0415
        _is_np_bool = isinstance(v, _np.bool_)
    except Exception:
        pass
    if (isinstance(v, bool) or _is_np_bool
            or isinstance(v, (str, bytes, bytearray))):
        raise RuntimeError(f"PP-OCR confidence {v!r} is not a real number; drift.")
    try:
        f = float(v)          # int, float, numpy.float32/64 all convert
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"PP-OCR confidence {v!r} is not a real number ({exc}); drift."
        ) from exc
    if not _m.isfinite(f) or f < 0.0 or f > 1.0:
        raise RuntimeError(f"PP-OCR confidence {f} out of [0,1] / non-finite; drift.")
    return f


def _dig(d, keys):  # pragma: no cover
    """Return d[k] for the first present, non-None key. numpy-safe: uses
    `is not None` (not truthiness — a numpy array's truth value is ambiguous)."""
    if not isinstance(d, dict):
        return None
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


# --------------------------------------------------------------------------- #
# Fake backend for offline tests
# --------------------------------------------------------------------------- #
class FakeOCR:
    """Returns a fixed span list per image path (set by the test harness).

    ``by_path`` maps image_path -> list[OCRSpan]; unknown paths → []."""

    def __init__(self, by_path: dict[str, list[OCRSpan]] | None = None,
                 default: list[OCRSpan] | None = None) -> None:
        self._by_path = by_path or {}
        self._default = default or []

    def read_frame(self, image_path: str) -> list[OCRSpan]:
        return list(self._by_path.get(image_path, self._default))
