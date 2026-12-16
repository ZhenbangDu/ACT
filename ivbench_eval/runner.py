r"""Batch runner, backend factory, and summary aggregation for IVBench-Eval.

CLI:
    python -m ivbench_eval.runner \
        --manifest samples.jsonl \       # one JSON Sample per line + "video" path
        --out results/ \
        --ocr pp-ocrv6 \
        --vlm gemini:gemini-2.5-flash \
        --subject grounded-sam2 \
        --n-frames 16

Each manifest row is a Sample dict plus a "video" field. The runner emits
per-item JSON and a summary of the seven benchmark metrics. Each summary score
is a direct mean over applicable sample scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Optional

from ivbench_eval.evaluate import ItemResult, evaluate_item
from ivbench_eval.schema import Sample


# --------------------------------------------------------------------------- #
# Backend factory
# --------------------------------------------------------------------------- #
def make_ocr(spec: str):
    spec = (spec or "").lower()
    # Generic aliases resolve to the OCR model pinned in models.PINNED_SPECS.
    if spec in ("", "pp-ocr", "ppocr", "pp-ocrv6", "ppocrv6", "paddle", "paddleocr"):
        from ivbench_eval.backends.ocr import PPOCRBackend
        return PPOCRBackend(ocr_version="PP-OCRv6")
    if spec in ("pp-ocrv5", "ppocrv5"):
        # Non-default OCR selection requires --unpinned and is stamped accordingly.
        from ivbench_eval.backends.ocr import PPOCRBackend
        return PPOCRBackend(ocr_version="PP-OCRv5")
    if spec in ("paddleocr-vl", "paddle-vl"):
        # This alias selects the scene-text OCR backend.
        from ivbench_eval.backends.ocr import PPOCRBackend
        return PPOCRBackend(ocr_version="PP-OCRv6")
    if spec == "fake":
        from ivbench_eval.backends.ocr import FakeOCR
        return FakeOCR()
    raise ValueError(f"unknown --ocr {spec!r}")


def make_vlm(spec: Optional[str]):
    if not spec or spec == "none":
        return None
    if spec.startswith("gemini"):
        from ivbench_eval.backends.vlm import GeminiVLMBackend
        model = spec.split(":", 1)[1] if ":" in spec else "gemini-2.5-flash"
        return GeminiVLMBackend(model=model)
    if spec == "fake":
        from ivbench_eval.backends.vlm import FakeVLM
        return FakeVLM()
    raise ValueError(f"unknown --vlm {spec!r}")


def make_subject(spec: Optional[str]):
    if not spec or spec == "none":
        return None
    if spec in ("grounded-sam2", "gsam2", "gdino-sam2", "groundedsam2"):
        from ivbench_eval.backends.vision import GroundedSAM2Detector
        # Use CUDA for Grounding-DINO and SAM2 when available.
        _dev = None
        try:
            import torch
            if torch.cuda.is_available():
                _dev = "cuda"
        except Exception:
            _dev = None
        return GroundedSAM2Detector(device=_dev)
    if spec in ("yoloe", "yolo-e"):
        from ivbench_eval.backends.vision import YoloEDetector
        return YoloEDetector()
    if spec == "fake":
        from ivbench_eval.backends.vision import FakeSubjectDetector
        return FakeSubjectDetector()
    raise ValueError(f"unknown --subject {spec!r} "
                     "(use grounded-sam2 | yoloe | fake)")


# --------------------------------------------------------------------------- #
# Batch summary aggregation
# --------------------------------------------------------------------------- #
_COLS = ["text_acc", "place", "timing", "layout", "layout_contain",
         "scene_align", "separation"]


def macro_summary(results: list[ItemResult]) -> dict:
    """Average each sample score directly over its applicable sample set."""
    out: dict = {"columns": {}, "n_items": len(results)}
    for col in _COLS:
        applicable = ([r for r in results if r.layout_applicable]
                      if col in ("layout", "layout_contain") else results)
        values = [getattr(r, col) for r in applicable if getattr(r, col) is not None]
        complete = bool(applicable) and len(values) == len(applicable)
        out["columns"][col] = {
            "macro": sum(values) / len(applicable) if complete else None,
            "coverage": len(values) / len(applicable) if applicable else 0.0,
            "n": len(values),
            "denominator": len(applicable),
        }
    return out


def _load_frozen_claims(path: str) -> dict[str, list[str]]:
    claims: dict[str, list[str]] = {}
    with open(path) as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            item_id = row["item_id"]
            entries = row["claims"]
            if item_id in claims or not 3 <= len(entries) <= 8:
                raise ValueError(f"invalid frozen claims for {item_id}")
            values = []
            for entry in entries:
                if (entry.get("type") not in ("entity", "attribute", "action", "setting")
                        or not isinstance(entry.get("claim"), str)
                        or not entry["claim"].strip()):
                    raise ValueError(f"invalid visual claim for {item_id}")
                values.append(entry["claim"])
            claims[item_id] = values
    return claims


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _load_manifest(path: str) -> list[tuple[Sample, str]]:
    rows: list[tuple[Sample, str]] = []
    with open(path) as f:
        if path.endswith(".jsonl"):
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                rows.append((Sample.from_dict(d), d["video"]))
        else:
            data = json.load(f)
            for d in data:
                rows.append((Sample.from_dict(d), d["video"]))
    return rows


def main(argv: Optional[list[str]] = None) -> int:
    from ivbench_eval import models as M

    ap = argparse.ArgumentParser(
        "ivbench-eval",
        description=f"IVBench-Eval protocol {M.PROTOCOL}. "
                    "Model choices are pinned; see --unpinned.")
    ap.add_argument("--manifest", required=True,
                    help="JSONL/JSON of Sample dicts, each with a 'video' path")
    ap.add_argument("--out", required=True, help="output dir")
    ap.add_argument("--claims", default=str(Path(__file__).resolve().parents[2]
                    / "IVBench-500" / "scene_claims" / "claims.jsonl"),
                    help="frozen IVBench scene claims JSONL")
    ap.add_argument("--ocr", default=M.PINNED_SPECS["ocr"])
    ap.add_argument("--vlm", default=M.PINNED_SPECS["vlm"])
    ap.add_argument("--subject", default=M.PINNED_SPECS["subject"])
    ap.add_argument("--n-frames", type=int, default=M.SAMPLING["n_frames"])
    ap.add_argument("--shard", default="", help="k/N")
    ap.add_argument("--unpinned", action="store_true",
                    help="allow models other than the pinned ones. Results are stamped "
                         "pinned=false and are NOT comparable with the published table.")
    args = ap.parse_args(argv)

    # a frame count is part of the measurement, not a speed knob: fewer frames changes Timing and
    # the temporal pooling of every other column, so it is pinned alongside the models
    if not args.unpinned:
        for kind, spec in (("ocr", args.ocr), ("vlm", args.vlm),
                           ("subject", args.subject)):
            M.check(kind, spec)
        if args.n_frames != M.SAMPLING["n_frames"]:
            raise SystemExit(
                f"--n-frames is pinned to {M.SAMPLING['n_frames']}, got {args.n_frames}. "
                f"Pass --unpinned if you accept incomparable numbers.")
    rows = _load_manifest(args.manifest)
    claims = _load_frozen_claims(args.claims) if args.vlm != "none" else {}
    if claims:
        missing = [sample.item_id for sample, _video in rows if sample.item_id not in claims]
        if missing:
            raise SystemExit(f"frozen scene claims missing for {len(missing)} samples")
    STAMP = M.stamp(pinned=not args.unpinned)
    if claims:
        claims_fingerprint = hashlib.blake2b(Path(args.claims).read_bytes(),
                                             digest_size=8).hexdigest()
        STAMP["claims_fingerprint"] = claims_fingerprint
        STAMP["protocol_fingerprint"] = hashlib.blake2b(
            (STAMP["protocol_fingerprint"] + claims_fingerprint).encode(),
            digest_size=8).hexdigest()
    print(f"protocol {STAMP['protocol']}  fingerprint {STAMP['protocol_fingerprint']}  "
          f"pinned={STAMP['pinned']}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    if args.shard.strip():
        k, n = (int(x) for x in args.shard.split("/"))
        rows = [r for i, r in enumerate(rows) if i % n == k]

    ocr = make_ocr(args.ocr)
    vlm = make_vlm(args.vlm)
    subject = make_subject(args.subject)

    results: list[ItemResult] = []
    for i, (sample, video) in enumerate(rows, 1):
        item_out = os.path.join(args.out, sample.item_id)
        if os.path.exists(os.path.join(item_out, "result.json")):
            with open(os.path.join(item_out, "result.json")) as f:
                cached = json.load(f)
            if (cached.get("protocol_fingerprint") != STAMP["protocol_fingerprint"]
                    or cached.get("pinned") != STAMP["pinned"]):
                raise SystemExit(
                    f"{item_out}/result.json belongs to another evaluation protocol; "
                    "choose a fresh --out directory")
            previous = _load_result(item_out)
            previous.domain = sample.domain  # type: ignore[attr-defined]
            results.append(previous)
            continue
        os.makedirs(item_out, exist_ok=True)
        print(f"[{i}/{len(rows)}] {sample.item_id}", flush=True)
        try:
            r = evaluate_item(
                video, sample, ocr=ocr, subject_detector=subject, vlm=vlm,
                out_dir=os.path.join(item_out, "frames"),
                n_frames=args.n_frames, scene_claims=claims.get(sample.item_id),
            )
            r.domain = sample.domain  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001
            r = ItemResult(item_id=sample.item_id, cond_mode=sample.condition.mode,
                           layout_applicable=sample.subject_layout is not None)
            r.errors.append(repr(exc)[:300])
            (open(os.path.join(item_out, "error.log"), "w")
             .write(traceback.format_exc()))
        with open(os.path.join(item_out, "result.json"), "w") as f:
            # the protocol block travels with every item, so a result found on disk months later
            # still says which models produced it
            json.dump({**r.as_dict(), **STAMP}, f, indent=2)
        results.append(r)

    summary = {**macro_summary(results), **STAMP}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n=== per-sample means ===")
    for col, v in summary["columns"].items():
        m = v["macro"]
        print(f"  {col:12s} {'--' if m is None else f'{m:.3f}'}"
              f"   (coverage {v['coverage']:.0%})")
    return 0


def _load_result(item_out: str) -> ItemResult:
    with open(os.path.join(item_out, "result.json")) as f:
        d = json.load(f)
    r = ItemResult(item_id=d["item_id"], cond_mode=d.get("cond_mode", "t2v"))
    r.layout_applicable = bool(d.get("layout_applicable"))
    for k in ("text_acc", "place", "separation", "layout", "layout_contain", "timing",
              "scene_align", "text_acc_p10", "layout_coverage"):
        setattr(r, k, d.get(k))
    r.hard_failures = d.get("hard_failures", [])
    r.errors = d.get("errors", [])
    r.domain = d.get("domain", "general")  # type: ignore[attr-defined]
    return r


if __name__ == "__main__":
    sys.exit(main())
