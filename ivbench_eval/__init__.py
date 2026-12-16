"""IVBench-Eval — standalone evaluator for text-controlled video generation.

Input: a generated video + an authored SAMPLE (ground-truth brief with text
events, requested regions, subject layout, condition inputs).
Output: per-item IVBench metrics, scored on final decoded pixels.

Metrics (all in [0,1], higher better):
  Text Acc.   per-event mean(1-NED)         [also p10 = CVaR0.90, appendix]
  Place       per-event mean(containment * anchor-D); anchor-D=1 when no anchor
              authored, so Place = containment for anchor-free events
  Sep.        1 - max(p95 rT, p95 rS)       (text<->subject, both ways)
  Layout      median_t IoU_axis (1D/2D)     (subject-position subset only)
  Precision   median_t subject containment (subject-position subset only)
  Timing      per-event tIoU(observed, requested window)
  Scene       q_align (VLM atomic-claim entailment)   [Gemini]

OCR backend  = PP-OCRv6 scene-text (PaddleOCR >= 3.7), pinned.
VLM backend   = Gemini API (scene-brief alignment).
Subject       = Grounded-SAM2 (Grounding-DINO box + SAM 2 mask); YOLOE fallback.

Design: the three external models sit behind narrow adapters
(backends/ocr.py, backends/vlm.py, backends/vision.py); all metric math is pure and
offline-testable with fakes.
"""

from __future__ import annotations

__all__ = ["__version__"]
__version__ = "0.2.0"
