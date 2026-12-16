"""Pixelate OCR-localized text before scene judgment."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image


def mask_detected_text(frame_path: str, spans: list) -> str:
    source = Path(frame_path)
    boxes = []
    for span in spans:
        box = getattr(span, "box", None)
        if box is None:
            continue
        vals = (box.x, box.y, box.w, box.h)
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"non-finite OCR box in {source.name}")
        fx0 = max(0.0, box.x - 0.012)
        fy0 = max(0.0, box.y - 0.012)
        fx1 = min(1.0, box.x + box.w + 0.012)
        fy1 = min(1.0, box.y + box.h + 0.012)
        if fx1 <= fx0 or fy1 <= fy0:
            continue
        area = (fx1 - fx0) * (fy1 - fy0)
        nchars = len((getattr(span, "text", "") or "").strip())
        if area > 0.05 and nchars <= 2:
            continue
        boxes.append((fx0, fy0, fx1, fy1, area, nchars))
    if not boxes:
        return str(source)

    target_dir = source.parent / "scene_masked"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / source.name
    with Image.open(source) as original:
        image = original.convert("RGB")
        width, height = image.size
        for fx0, fy0, fx1, fy1, area, nchars in boxes:
            x0, y0 = int(fx0 * width), int(fy0 * height)
            x1, y1 = int(fx1 * width), int(fy1 * height)
            if x1 <= x0 or y1 <= y0:
                continue
            block = max(6, int(round((y1 - y0) / 3)))
            if area > 0.25 and nchars < 25:
                block = min(20, block)
            patch = image.crop((x0, y0, x1, y1))
            coarse = patch.resize((max(1, patch.width // block),
                                   max(1, patch.height // block)), Image.BILINEAR)
            image.paste(coarse.resize(patch.size, Image.NEAREST), (x0, y0))
        image.save(target)
    return str(target)
