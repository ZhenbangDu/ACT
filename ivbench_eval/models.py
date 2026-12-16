"""Pinned model identifiers and sampling settings for IVBench evaluation.

OCR, subject detection, scene judging, and frame sampling are part of the
evaluation protocol. Non-default selections require ``--unpinned`` and are
recorded in the output stamp.
"""
from __future__ import annotations

import hashlib
import json

PROTOCOL = "ivbench-eval/1.3-frozen-scene"

MODELS = {
    "ocr": {
        "backend": "pp-ocr",
        "model": "PP-OCRv6",
        "requires": "paddleocr>=3.7 (earlier versions ignore ocr_version and score with their own default)",
        "note": "scene-text det+rec. NOT PaddleOCR-VL, which is a document-parsing model.",
    },
    "subject": {
        "backend": "grounded-sam2",
        "detector": "IDEA-Research/grounding-dino-base",
        "segmenter": "facebook/sam2.1-hiera-large",
        "note": "box from Grounding-DINO, tight mask from SAM 2.1. YOLOE is a fallback, not the protocol.",
    },
    "vlm": {
        "backend": "gemini",
        "model": "gemini-2.5-flash",
        "note": "judges the frozen claims in scene_claims/claims.jsonl; needs GEMINI_API_KEY.",
    },
}

SAMPLING = {
    "n_frames": 16,
    "scoring_sample_fps": 8,
    "canvas": [832, 480],
    "duration_sec": 5.0,
    "temporal_membership": "sampled-grid-halfopen-keep-final-F16-v1",
    "scene_frame_indices": [0, 3, 6, 9, 12, 15],
    "scene_mask": "ocr-localized-pixelation",
    "timing_iou": "cell-duration-weighted IoU of target and OCR-detected frame sets",
    "note": "frame count and canvas are part of the measurement; see the package README.",
}

# the CLI spec strings that mean "the pinned model"
PINNED_SPECS = {
    "ocr": "pp-ocrv6",
    "subject": "grounded-sam2",
    "vlm": "gemini:gemini-2.5-flash",
}


def fingerprint() -> str:
    """Stable digest of the pinned protocol. Two runs with the same fingerprint are comparable."""
    blob = json.dumps({"protocol": PROTOCOL, "models": MODELS, "sampling": SAMPLING},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.blake2b(blob.encode(), digest_size=8).hexdigest()


def stamp(pinned: bool = True) -> dict:
    """The block written into every result.json and summary.json."""
    return {"protocol": PROTOCOL, "protocol_fingerprint": fingerprint(),
            "models": MODELS, "sampling": SAMPLING, "pinned": bool(pinned)}


def check(kind: str, spec: str) -> None:
    """Raise unless `spec` selects the pinned model for `kind`."""
    want = PINNED_SPECS[kind]
    got = (spec or "").strip().lower()
    if got in ("", want):
        return
    # Generic aliases resolve to the pinned OCR model; PP-OCRv5 requires --unpinned.
    if kind == "ocr" and got in ("pp-ocr", "ppocr", "ppocrv6", "paddle", "paddleocr"):
        return
    if kind == "subject" and got in ("gsam2", "gdino-sam2", "groundedsam2"):
        return
    if kind == "vlm" and got in ("gemini", "gemini:gemini-2.5-flash"):
        return
    raise SystemExit(
        f"IVBench-Eval runs a FROZEN protocol: --{kind} is pinned to {want!r}, got {spec!r}.\n"
        f"Numbers from a different model are not comparable with the published table.\n"
        f"If you know that and want it anyway, pass --unpinned; the output will be marked pinned=false."
    )
