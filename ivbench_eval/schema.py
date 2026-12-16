"""Input schema for IVBench-Eval: the SAMPLE (ground truth) a video is scored against.

A SAMPLE is authored per benchmark item and is INDEPENDENT of any method's
internal representation (no declared boxes, no contracts) — the evaluator reads
only these public requests plus the decoded video pixels.

Regions are normalized [0,1] x-y-w-h (origin top-left). Times are seconds.
JSON on disk maps 1:1 to these dataclasses via ``Sample.from_dict``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional


@dataclass
class Region:
    """Normalized box [0,1]: (x, y) top-left, (w, h) size."""

    x: float
    y: float
    w: float
    h: float

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.w, self.h)

    @staticmethod
    def from_any(v: Any) -> "Region":
        if isinstance(v, Region):
            return v
        if isinstance(v, dict):
            return Region(float(v["x"]), float(v["y"]), float(v["w"]), float(v["h"]))
        if isinstance(v, (list, tuple)) and len(v) == 4:
            return Region(*(float(x) for x in v))
        raise ValueError(f"cannot parse Region from {v!r}")


@dataclass
class TextEvent:
    """One scripted on-screen text string with its request predicates.

    * ``text``: the exact string that must appear (ground truth for OCR).
    * ``region``: allowed region R the text must sit inside (Place containment).
    * ``anchor``: optional preferred (x, y) point inside R (anchor-distance term).
      When absent there is NO positional preference within R: Place reduces to
      pure containment (D=1). Author an explicit anchor to request a point.
    * ``t_start`` / ``t_end``: requested on-screen window (Timing tIoU); when both
      None the text is treated as full-duration.
    * ``priority``: 'high' events use the stricter Text/Place floors and are the
      only ones whose critical tokens are char-exact (see critical_tokens).
    * ``critical_tokens``: substrings (numbers / units / proper nouns) that must
      be reproduced exactly; a mismatch is a hard failure (appendix HF count).
    """

    id: str
    text: str
    region: Region
    anchor: Optional[tuple[float, float]] = None
    t_start: Optional[float] = None
    t_end: Optional[float] = None
    priority: Literal["high", "normal"] = "normal"
    critical_tokens: list[str] = field(default_factory=list)

    @staticmethod
    def from_dict(d: dict) -> "TextEvent":
        anc = d.get("anchor")
        if anc is not None:
            anc = (float(anc[0]), float(anc[1]))
        return TextEvent(
            id=str(d["id"]),
            text=str(d["text"]),
            region=Region.from_any(d["region"]),
            anchor=anc,
            t_start=(None if d.get("t_start") is None else float(d["t_start"])),
            t_end=(None if d.get("t_end") is None else float(d["t_end"])),
            priority=d.get("priority", "normal"),
            critical_tokens=list(d.get("critical_tokens", [])),
        )


@dataclass
class SubjectLayout:
    """Optional subject-position request (drives the Layout column).

    Present only on briefs that constrain WHERE the subject should be; absent →
    Layout is N/A for this sample (reported on the subject-layout subset only).

    * ``query``: open-vocab detector text query for the subject ("red mug").
    * ``target``: requested subject region.
    * ``axis``: 'x' | 'y' → single-axis 1D interval IoU on that axis;
      'xy' → full 2D IoU (ad product-slot style).
    """

    query: str
    target: Region
    axis: Literal["x", "y", "xy"] = "xy"

    @staticmethod
    def from_dict(d: dict) -> "SubjectLayout":
        return SubjectLayout(
            query=str(d["query"]),
            target=Region.from_any(d["target"]),
            axis=d.get("axis", "xy"),
        )


@dataclass
class ConditionInput:
    """Optional reference input identifying the generation regime.

    mode = 'i2v'  -> ref_image is the reference still (first-frame + retention)
         = 'skel2v' -> pose_ref is the driving skeleton clip/keypoints
         = 'r2v'  -> ref_image is the reference identity
         = 't2v'  -> no reference input
    """

    mode: Literal["t2v", "i2v", "skel2v", "r2v"] = "t2v"
    ref_image: Optional[str] = None
    pose_ref: Optional[str] = None

    @staticmethod
    def from_dict(d: dict) -> "ConditionInput":
        return ConditionInput(
            mode=d.get("mode", "t2v"),
            ref_image=d.get("ref_image"),
            pose_ref=d.get("pose_ref"),
        )


@dataclass
class Sample:
    """A full benchmark item's ground truth."""

    item_id: str
    brief_text: str                       # natural-language brief (Scene align)
    duration_sec: float
    text_events: list[TextEvent] = field(default_factory=list)
    subject_layout: Optional[SubjectLayout] = None
    condition: ConditionInput = field(default_factory=ConditionInput)
    domain: str = "general"
    # optional: subject query for the Sep. metric when there is no SubjectLayout
    # (every scene still has a main subject to keep text off of).
    subject_query: Optional[str] = None

    @staticmethod
    def from_dict(d: dict) -> "Sample":
        return Sample(
            item_id=str(d["item_id"]),
            brief_text=str(d.get("brief_text", "")),
            duration_sec=float(d.get("duration_sec", 5.0)),
            text_events=[TextEvent.from_dict(e) for e in d.get("text_events", [])],
            subject_layout=(
                SubjectLayout.from_dict(d["subject_layout"])
                if d.get("subject_layout") else None
            ),
            condition=ConditionInput.from_dict(d.get("condition", {})),
            domain=d.get("domain", "general"),
            subject_query=d.get("subject_query"),
        )

    def effective_subject_query(self) -> Optional[str]:
        """The query used for Sep. subject detection: explicit subject_query,
        else the layout query, else None (Sep. becomes N/A)."""
        if self.subject_query:
            return self.subject_query
        if self.subject_layout:
            return self.subject_layout.query
        return None
