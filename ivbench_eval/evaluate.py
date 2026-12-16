"""Core evaluator: (video, Sample, backends) -> ItemResult with every column.

Scores ONLY final decoded pixels. Per metric it builds a per-frame series inside
each text event's active window, pools by mean (main table) and also records p10
(= CVaR0.90 appendix robustness). Text/Place/Timing are per-event then averaged;
Sep./Layout use the subject track; Scene calls the VLM.
Text-event support uses sampled-frame timestamps and half-open internal
intervals; Timing IoU uses those same grid cells, weighted by cell duration.

Backends are injected (dependency injection) so the whole thing runs offline
with fakes. ``evaluate_item`` never silently returns a perfect score when a
detector/OCR is missing — it raises or records an explicit error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ivbench_eval import aggregate as agg
from ivbench_eval.backends.ocr import OCRBackend
from ivbench_eval.backends.vision import SubjectTrack
from ivbench_eval.schema import Region, Sample, TextEvent
from ivbench_eval.text_match import critical_tokens_ok, text_accuracy


TEMPORAL_RULE = "sampled-grid-halfopen-keep-final-F16-v1"
_TIME_EPSILON = 1e-9


def _event_active_at(timestamp: float, start: float, end: float,
                     duration: float) -> bool:
    """Internal event windows are [start, end); retain the final clip frame."""
    return (start - _TIME_EPSILON <= timestamp < end - _TIME_EPSILON
            or (end == duration and abs(timestamp - duration) <= _TIME_EPSILON))


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #
@dataclass
class EventResult:
    event_id: str
    text_acc_mean: float
    text_acc_p10: float           # appendix CVaR0.90 robustness
    place_mean: float
    timing_tiou: float
    critical_ok: bool
    n_frames: int


@dataclass
class ItemResult:
    item_id: str
    # main-table columns (None = N/A for this item, e.g. Layout without request)
    text_acc: Optional[float] = None
    place: Optional[float] = None
    separation: Optional[float] = None
    layout: Optional[float] = None
    layout_contain: Optional[float] = None
    layout_applicable: bool = False
    timing: Optional[float] = None
    scene_align: Optional[float] = None
    cond_mode: str = "t2v"
    # appendix / diagnostics
    text_acc_p10: Optional[float] = None
    hard_failures: list[str] = field(default_factory=list)
    per_event: list[EventResult] = field(default_factory=list)
    layout_coverage: Optional[float] = None
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "text_acc": self.text_acc,
            "place": self.place,
            "separation": self.separation,
            "layout": self.layout,
            "layout_contain": self.layout_contain,
            "layout_applicable": self.layout_applicable,
            "timing": self.timing,
            "scene_align": self.scene_align,
            "cond_mode": self.cond_mode,
            "text_acc_p10": self.text_acc_p10,
            "hard_failures": list(self.hard_failures),
            "layout_coverage": self.layout_coverage,
            "errors": list(self.errors),
            "per_event": [e.__dict__ for e in self.per_event],
        }


def evaluate_item(
    video_path: str,
    sample: Sample,
    *,
    ocr: OCRBackend,
    subject_detector=None,          # backends.vision.SubjectDetector | None
    vlm=None,                       # backends.vlm.VLMBackend | None
    frames: Optional[list[tuple[str, float]]] = None,
    frame_extractor=None,           # callable(video, out_dir, n, dur) or None
    out_dir: Optional[str] = None,
    n_frames: int = 16,
    ocr_conf_floor: float = 0.30,
    scene_claims: Optional[list[str]] = None,
) -> ItemResult:
    """Evaluate one (video, sample). Frames may be pre-extracted (tests) or
    pulled via ``frame_extractor``. Every external model is optional; a metric
    whose backend is absent is left None (N/A) rather than faked."""
    res = ItemResult(item_id=sample.item_id, cond_mode=sample.condition.mode,
                     layout_applicable=sample.subject_layout is not None)

    # ---- frames ---------------------------------------------------------- #
    if frames is None:
        if frame_extractor is None:
            from ivbench_eval.backends.vision import extract_frames as frame_extractor  # type: ignore
        assert out_dir is not None, "out_dir required when extracting frames"
        frames = frame_extractor(video_path, out_dir, n_frames, sample.duration_sec)
    if not frames:
        res.errors.append("no frames")
        return res

    # ---- OCR once per frame (full frame), reused by all text events ------ #
    spans_by_frame = {fp: ocr.read_frame(fp) for (fp, _t) in frames}
    eligible_spans = {
        fp: [span for span in spans if span.conf >= ocr_conf_floor]
        for fp, spans in spans_by_frame.items()
    }

    # ---- subject track (Sep. + Layout) ----------------------------------- #
    # A detector error leaves subject metrics unavailable. A successful run
    # with no subject is a measured absence and scores zero.
    subj_query = sample.effective_subject_query()
    subj_boxes: dict[str, Region] = {}
    subject_detected = None  # None=not attempted, True/False=ran
    if subject_detector is not None and subj_query:
        try:
            subject_detector.set_query(subj_query)
            raw = {fp: subject_detector.detect(fp) for (fp, _t) in frames}
        except Exception as exc:                 # typed infra failure -> N/A
            res.errors.append(f"subject-detector: {exc}")
            raw = None
        if raw is not None:
            if any(b is not None for b in raw.values()):
                subject_detected = True
                subj_boxes = SubjectTrack(raw).resolve(subj_query)
            else:
                subject_detected = False         # method absence
                res.hard_failures.append(f"subject_absent:{subj_query}")

    # frame cells: midpoint tiling over [0, duration] (exact, spacing-agnostic).
    cells = _frame_cells(frames, sample.duration_sec)   # {fp: (ts, lo, hi)}

    # ---- per-event: Text / Place / Timing -------------------------------- #
    # OCR is assigned to an event by CONTENT (best edit-distance match over the
    # whole frame), NOT by region — so correct-but-misplaced text still scores
    # Text high while Place scores the misplacement (decoupled; region-crop
    # coupling double-counted placement as Text=0 too). Region is used ONLY for
    # the Place containment of the matched span.
    ev_results: list[EventResult] = []
    rt_all: list[float] = []
    rs_all: list[float] = []
    for ev in sample.text_events:
        req = (
            (0.0 if ev.t_start is None else ev.t_start),
            (sample.duration_sec if ev.t_end is None else ev.t_end),
        )
        if not 0.0 <= req[0] < req[1] <= sample.duration_sec:
            raise ValueError(f"invalid text window: {sample.item_id}/{ev.id}: {req}")
        # Assign support by the sampled timestamp. A boundary sample belongs
        # only to the following event, except the final-duration endpoint.
        active = [(fp, ts) for (fp, (ts, _lo, _hi)) in cells.items()
                  if _event_active_at(ts, req[0], req[1], sample.duration_sec)]
        active.sort(key=lambda x: x[1])
        if not active:
            raise ValueError(
                f"no sampled frame in text window: {sample.item_id}/{ev.id}: {req}")
        active_paths = {fp for fp, _ts in active}
        matched = {fp: _assign_by_content(ev.text, eligible_spans[fp])
                   for fp in cells}

        acc_series: list[float] = []
        place_series: list[float] = []
        crit_hits = False
        for (fp, ts) in active:
            span, acc = matched[fp]
            acc_series.append(acc)
            box = span.box if (span is not None and span.box is not None) else None
            place_series.append(
                agg.place_score(box, ev.region, ev.anchor) if box else 0.0
            )
            if box is not None and subj_boxes:
                rt, rs = agg.occ_ratios(box, subj_boxes.get(fp))
                rt_all.append(rt)
                rs_all.append(rs)
            # critical tokens: per-frame, on the ASSIGNED span only (not a
            # cross-frame concat that could launder tokens from other frames).
            if ev.critical_tokens and span is not None and critical_tokens_ok(
                ev.critical_tokens, span.text
            ):
                crit_hits = True

        # Both target and detected support live on the SAME sampled-frame grid.
        # Cells only supply duration weights; overlap with a continuous window
        # does not make a frame active. Out-of-window detections enlarge union.
        detected_paths = {fp for fp, (_span, acc) in matched.items()
                          if acc >= 0.75}
        weights = {fp: hi - lo for fp, (_ts, lo, hi) in cells.items()}
        intersection = sum(weights[fp] for fp in active_paths & detected_paths)
        union = sum(weights[fp] for fp in active_paths | detected_paths)

        crit_ok = (not ev.critical_tokens) or crit_hits
        ev_results.append(EventResult(
            event_id=ev.id,
            text_acc_mean=agg.mean_pool(acc_series),
            text_acc_p10=agg.cvar_worst_decile(acc_series),
            place_mean=agg.mean_pool(place_series),
            timing_tiou=intersection / union if union > 0.0 else 0.0,
            critical_ok=crit_ok,
            n_frames=len(active),
        ))
        if not crit_ok and ev.priority == "high":
            res.hard_failures.append(f"critical_token_mismatch:{ev.id}")

    res.per_event = ev_results
    if ev_results:
        res.text_acc = agg.mean_pool([e.text_acc_mean for e in ev_results])
        res.text_acc_p10 = agg.mean_pool([e.text_acc_p10 for e in ev_results])
        res.place = agg.mean_pool([e.place_mean for e in ev_results])
        res.timing = agg.mean_pool([e.timing_tiou for e in ev_results])

    # ---- Separation ------------------------------------------------------ #
    if subject_detected is False or (subject_detected is True and not rt_all):
        res.separation = 0.0
    elif subj_boxes and rt_all:
        res.separation = agg.separation_score(rt_all, rs_all)

    # ---- Layout (subject-position subset only) --------------------------- #
    if sample.subject_layout is not None:
        sl = sample.subject_layout
        if subject_detected is False:
            # brief demanded a subject at a position; the subject is in NO frame
            # -> it is not in the requested place -> Layout = 0 (method absence),
            # NOT N/A. (A free N/A here would reward failing to render it.)
            res.layout = 0.0
            res.layout_contain = 0.0
            res.layout_coverage = 0.0
        elif subj_boxes:
            ious = [agg.layout_iou(subj_boxes[fp], sl.target, sl.axis)
                    for (fp, _t) in frames if fp in subj_boxes]
            cons = [agg.layout_containment(subj_boxes[fp], sl.target, sl.axis)
                    for (fp, _t) in frames if fp in subj_boxes]
            if ious:
                res.layout = _median(ious)
                res.layout_coverage = len(ious) / len(frames)
            if cons:
                res.layout_contain = _median(cons)

    # ---- Scene alignment (VLM) ------------------------------------------- #
    if vlm is not None:
        try:
            if not scene_claims or not 3 <= len(scene_claims) <= 8:
                raise ValueError(f"frozen scene claims missing or invalid: {sample.item_id}")
            from ivbench_eval.scene.masking import mask_detected_text
            ordered = sorted(frames, key=lambda item: item[1])
            if len(ordered) != 16:
                raise ValueError("scene alignment requires 16 sampled frames")
            indices = [0, 3, 6, 9, 12, 15]
            masked = [mask_detected_text(ordered[i][0], spans_by_frame[ordered[i][0]])
                      for i in indices]
            ar = vlm.score_alignment(masked, sample.brief_text, claims=scene_claims)
            res.scene_align = ar.score
        except Exception as exc:
            res.errors.append(f"scene: {exc}")

    return res


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _frame_cells(frames: list[tuple[str, float]],
                 duration: float) -> dict[str, tuple[float, float, float]]:
    """Midpoint temporal tiling: each frame owns [prev_mid, next_mid], covering
    [0, duration] with no gaps/overlaps regardless of frame spacing. Returns
    {frame_path: (timestamp, cell_lo, cell_hi)}. Single frame → the whole clip.
    """
    fs = sorted(frames, key=lambda x: x[1])
    n = len(fs)
    out: dict[str, tuple[float, float, float]] = {}
    if n == 0:
        return out
    if n == 1:
        fp, ts = fs[0]
        out[fp] = (ts, 0.0, duration)
        return out
    ts_list = [t for (_p, t) in fs]
    mids = [0.0] + [0.5 * (ts_list[i] + ts_list[i + 1]) for i in range(n - 1)] + [duration]
    for i, (fp, ts) in enumerate(fs):
        lo = max(0.0, mids[i])
        hi = min(duration, mids[i + 1])
        if hi < lo:
            hi = lo
        out[fp] = (ts, lo, hi)
    return out


def _assign_by_content(target: str, spans):
    """Best content match for ``target`` over ALL spans on a frame (decouples
    Text accuracy from region). Returns (span_or_None, accuracy). No spans → 0.

    Concatenation of ALL spans is also tried so a target split across adjacent
    detected words still matches; the returned span (for Place/occlusion) is the
    single best-matching localized span."""
    from ivbench_eval.text_match import text_accuracy

    if not spans:
        return (None, 0.0)
    best_span = None
    best_acc = 0.0
    for s in spans:
        a = text_accuracy(target, s.text)
        if a > best_acc:
            best_acc, best_span = a, s
    # The reading-order concatenation handles targets split across OCR spans.
    # Placement uses the union of localized spans carrying the target text when
    # they form one text block; otherwise it uses a single localized span.
    concat = _concat(spans)
    a_all = text_accuracy(target, concat)
    if a_all > best_acc:
        best_acc = a_all
        anchor = _union_anchor(target, spans)
        if anchor is not None:
            best_span = anchor
        else:
            loc = [s for s in spans if s.box is not None]
            # last resort: the span closest to the target's own words, else the
            # largest box (never confidence, which carries no positional signal)
            best_span = max(loc, key=lambda s: s.box.w * s.box.h) if loc else best_span
    return (best_span, best_acc)


_UNION_SPAN_MATCH_TAU = 0.34   # a span must carry a real piece of the target
_UNION_ROW_GAP = 0.12          # normalised y-gap that still counts as one block


def _union_anchor(target: str, spans):
    """Bounding box of the spans that genuinely carry ``target``'s text.

    Returns a lightweight span-like object (``.text``, ``.box``, ``.conf``) whose
    box is the union of the matching spans, or ``None`` when no span matches or
    the matches are scattered across the frame (untrustworthy assignment)."""
    from ivbench_eval.text_match import text_accuracy
    from ivbench_eval.schema import Region

    cands = [s for s in spans
             if s.box is not None and text_accuracy(target, s.text) >= _UNION_SPAN_MATCH_TAU]
    if not cands:
        return None
    # one text block only: sort by row and require contiguous vertical spacing
    cands.sort(key=lambda s: (s.box.y, s.box.x))
    for a, b in zip(cands, cands[1:]):
        if b.box.y - (a.box.y + a.box.h) > _UNION_ROW_GAP:
            return None
    x0 = min(s.box.x for s in cands)
    y0 = min(s.box.y for s in cands)
    x1 = max(s.box.x + s.box.w for s in cands)
    y1 = max(s.box.y + s.box.h for s in cands)

    class _UnionSpan:
        __slots__ = ("text", "box", "conf")

        def __init__(self, text, box, conf):
            self.text, self.box, self.conf = text, box, conf

    return _UnionSpan(" ".join(s.text for s in cands),
                      Region(x0, y0, max(1e-9, x1 - x0), max(1e-9, y1 - y0)),
                      min(s.conf for s in cands))


def _concat(spans) -> str:
    def key(s):
        return (round(s.box.y, 2), s.box.x) if s.box is not None else (0.0, 0.0)
    return " ".join(s.text for s in sorted(spans, key=key) if s.text)


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
