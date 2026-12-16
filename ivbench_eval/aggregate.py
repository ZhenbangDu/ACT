"""Pure aggregation + geometry primitives for IVBench-Eval (no I/O, no models).

Everything here is deterministic and offline-testable. The video/OCR/VLM layers
call into these; the metric definitions live here so they can be unit-tested
against hand-built number sequences.
"""

from __future__ import annotations

import math
from typing import Sequence

from ivbench_eval.schema import Region


# --------------------------------------------------------------------------- #
# Temporal pooling
# --------------------------------------------------------------------------- #
def mean_pool(values: Sequence[float], default: float = 0.0) -> float:
    """Arithmetic mean — the MAIN-TABLE temporal aggregator (EvalCrafter /
    AnyText precedent). Empty → default."""
    vals = list(values)
    if not vals:
        return default
    return float(sum(vals) / len(vals))


def cvar_worst_decile(values: Sequence[float], q: float = 0.10,
                      default: float = 0.0) -> float:
    """Exact empirical CVaR at level (1-q): mean of the worst ``q`` MASS of the
    samples, with FRACTIONAL weighting of the boundary observation.

    Appendix "temporal robustness" statistic (worst-decile / p10), NOT a
    main-table column. Precedent: percentile temporal pooling in blind VQA (Tu
    et al. ICIP 2020) + CVaR (Rockafellar & Uryasev 2000). Preferred over raw
    min (VMAF): min is noise-sensitive to one bad frame; the tail MEAN is robust.

    Exact estimator (not ceil): the worst q*n observations by mass. For n=16,
    q=.10 → 1.6 observations: the lowest gets weight 1.0, the 2nd-lowest 0.6,
    normalized by 1.6 — NOT an equal average of the two lowest (the ceil bug).
    Empty → default.
    """
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n == 0:
        return default
    mass = q * n
    if mass <= 0:
        return vals[0]
    full = int(math.floor(mass))
    frac = mass - full
    acc = sum(vals[:full])
    wsum = float(full)
    if frac > 0 and full < n:
        acc += frac * vals[full]
        wsum += frac
    if wsum <= 0:            # mass < 1 → just the single worst observation
        return vals[0]
    return float(acc / wsum)


def percentile(values: Sequence[float], q: float, default: float = 0.0) -> float:
    """Linear-interpolated q-th percentile (q in [0,100]). Empty → default."""
    vals = sorted(float(v) for v in values)
    if not vals:
        return default
    if len(vals) == 1:
        return vals[0]
    pos = (q / 100.0) * (len(vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return float(vals[lo] * (1 - frac) + vals[hi] * frac)


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp to [lo, hi]. NaN/inf are REJECTED (a non-finite score is a bug in
    the caller, and max/min(NaN) silently returns a bound → fake pass). Callers
    must pass finite floats."""
    f = float(v)
    if f != f or f in (float("inf"), float("-inf")):
        raise ValueError(f"non-finite value into clamp: {v!r}")
    return max(lo, min(hi, f))


# --------------------------------------------------------------------------- #
# 2D box geometry (normalized coords)
# --------------------------------------------------------------------------- #
def _area(r: Region) -> float:
    return max(0.0, r.w) * max(0.0, r.h)


def _inter_area(a: Region, b: Region) -> float:
    x0 = max(a.x, b.x)
    y0 = max(a.y, b.y)
    x1 = min(a.x + a.w, b.x + b.w)
    y1 = min(a.y + a.h, b.y + b.h)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return (x1 - x0) * (y1 - y0)


def containment(p: Region, r: Region) -> float:
    """C = |P ∩ R| / |P| — fraction of the text box P inside allowed region R.

    Font-size invariant (denominator is |P|, not the union) — this is why IVBench
    uses it instead of IoU for text placement. Degenerate P → 0.
    """
    ap = _area(p)
    if ap <= 0.0:
        return 0.0
    return clamp(_inter_area(p, r) / ap)


def anchor_distance_term(p: Region, r: Region,
                         anchor: tuple[float, float] | None) -> float:
    """D = exp[-(dist(center(P), a) / (0.25 * diag(R)))^2] when an anchor is given.

    ``anchor`` is an OPTIONAL preferred point inside R. When it is ABSENT
    (None) the region carries no anchor preference, so D = 1.0 (Place reduces to
    pure containment C): the region R already encodes "where the text may sit",
    and an absent preference must NOT be silently reinterpreted as "must be at
    R's center" — for a full-height/full-width band that would penalise the free
    axis along which placement was deliberately left unconstrained. To request a
    specific point (e.g. top-left), author an explicit ``anchor`` in the manifest.

    When an anchor IS given, D is the Gaussian falloff of the text-box center
    from that anchor, scaled by a quarter of the allowed region's diagonal.
    The scale is a quarter of the allowed region's diagonal.
    """
    if anchor is None:
        return 1.0
    cx, cy = p.x + p.w / 2.0, p.y + p.h / 2.0
    ax, ay = anchor
    diag = math.hypot(r.w, r.h)
    if diag <= 0.0:
        return 0.0
    d = math.hypot(cx - ax, cy - ay) / (0.25 * diag)
    return math.exp(-(d * d))


def place_score(p: Region, r: Region,
                anchor: tuple[float, float] | None) -> float:
    """Per-frame placement = containment C times optional anchor term D.

    When no ``anchor`` is authored, D = 1 so placement equals containment.
    """
    c = containment(p, r)
    d = anchor_distance_term(p, r, anchor)
    if c <= 0.0:
        return 0.0
    return clamp(c * d)


def iou_2d(a: Region, b: Region) -> float:
    """Standard 2D IoU. Union denominator → shrink-proof."""
    inter = _inter_area(a, b)
    union = _area(a) + _area(b) - inter
    if union <= 0.0:
        return 0.0
    return clamp(inter / union)


def iou_1d(a: Region, b: Region, axis: str) -> float:
    """1D interval IoU on a single axis (union denominator → subject shrunk to a
    point scores 0). axis='x' uses [x, x+w]; axis='y' uses [y, y+h]."""
    if axis == "x":
        a0, a1, b0, b1 = a.x, a.x + a.w, b.x, b.x + b.w
    elif axis == "y":
        a0, a1, b0, b1 = a.y, a.y + a.h, b.y, b.y + b.h
    else:
        raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = (a1 - a0) + (b1 - b0) - inter
    if union <= 0.0:
        return 0.0
    return clamp(inter / union)


def contain_1d(a: Region, b: Region, axis: str) -> float:
    """1D CONTAINMENT of a inside b on one axis: |a∩b| / |a|. A subject fully inside
    the GT band scores 1.0 regardless of how small it is — unlike iou_1d whose union
    denominator penalises a compact subject exactly as hard as a mis-placed one.
    (Same containment form IVBench Place already uses for text-in-region.)"""
    if axis == "x":
        a0, a1, b0, b1 = a.x, a.x + a.w, b.x, b.x + b.w
    elif axis == "y":
        a0, a1, b0, b1 = a.y, a.y + a.h, b.y, b.y + b.h
    else:
        raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    span = a1 - a0
    if span <= 0.0:
        return 0.0
    return clamp(inter / span)


def contain_2d(a: Region, b: Region) -> float:
    """2D containment |a∩b| / |a|."""
    inter = _inter_area(a, b)
    aa = _area(a)
    if aa <= 0.0:
        return 0.0
    return clamp(inter / aa)


def layout_containment(detected: Region, target: Region, axis: str) -> float:
    """Layout scored as containment instead of IoU."""
    if axis == "xy":
        return contain_2d(detected, target)
    return contain_1d(detected, target, axis)


def layout_iou(detected: Region, target: Region, axis: str) -> float:
    """Subject-layout IoU: 1D on the constrained axis, or full 2D when axis='xy'."""
    if axis == "xy":
        return iou_2d(detected, target)
    return iou_1d(detected, target, axis)


# --------------------------------------------------------------------------- #
# Text<->subject occlusion (both directions)
# --------------------------------------------------------------------------- #
def occ_ratios(text_box: Region, subject_box: Region | None) -> tuple[float, float]:
    """(rT, rS): rT = |T∩S|/|T| (text covered by subject),
    rS = |T∩S|/|S| (subject covered by text). No subject → (0, 0)."""
    if subject_box is None:
        return (0.0, 0.0)
    inter = _inter_area(text_box, subject_box)
    at, as_ = _area(text_box), _area(subject_box)
    rt = inter / at if at > 0 else 0.0
    rs = inter / as_ if as_ > 0 else 0.0
    return (clamp(rt), clamp(rs))


def separation_score(rt_series: Sequence[float],
                     rs_series: Sequence[float]) -> float:
    """q_sep = 1 - max(p95 rT, p95 rS); zero when no valid pair exists."""
    if len(rt_series) != len(rs_series):
        raise ValueError("separation requires paired text and subject overlaps")
    if not rt_series:
        return 0.0
    p95_rt = percentile(rt_series, 95.0, default=0.0)
    p95_rs = percentile(rs_series, 95.0, default=0.0)
    return clamp(1.0 - max(p95_rt, p95_rs))


# --------------------------------------------------------------------------- #
# Temporal window compliance
# --------------------------------------------------------------------------- #
def temporal_iou(observed: list[tuple[float, float]],
                 requested: tuple[float, float]) -> float:
    """Continuous-interval temporal IoU helper.

    tIoU between the union of observed on-screen intervals and the requested
    window. ``observed`` = list of (start, end) intervals where the text was
    legible; ``requested`` = (t_start, t_end). Both in seconds.

    Union-based: intersection of observed-union with requested, over the union
    of the two supports. Empty observed → 0. Zero-length requested → 0.
    """
    r0, r1 = requested
    if r1 <= r0:
        return 0.0
    obs = [(a, b) for (a, b) in observed if b > a]
    if not obs:
        return 0.0
    # merge observed intervals
    obs.sort()
    merged: list[list[float]] = [list(obs[0])]
    for a, b in obs[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    inter = 0.0
    obs_len = 0.0
    for a, b in merged:
        obs_len += b - a
        lo, hi = max(a, r0), min(b, r1)
        if hi > lo:
            inter += hi - lo
    union = obs_len + (r1 - r0) - inter
    if union <= 0.0:
        return 0.0
    return clamp(inter / union)
