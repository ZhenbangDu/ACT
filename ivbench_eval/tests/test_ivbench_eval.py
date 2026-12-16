"""Offline tests for IVBench-Eval: pure aggregation math + full pipeline with fakes.

Run:  python -m pytest ivbench_eval/tests -q       (or python ivbench_eval/tests/test_ivbench_eval.py)
No models, no GPU, no network.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

from ivbench_eval import aggregate as agg
from ivbench_eval.backends.ocr import FakeOCR, OCRSpan, concat_text, spans_in_region
from ivbench_eval.backends.vision import FakeSubjectDetector, SubjectTrack, SubjectDetectorUnavailable
from ivbench_eval.backends.vlm import FakeVLM
from ivbench_eval.evaluate import ItemResult, evaluate_item
from ivbench_eval.runner import macro_summary
from ivbench_eval.schema import ConditionInput, Region, Sample, SubjectLayout, TextEvent
from ivbench_eval.text_match import critical_tokens_ok, text_accuracy


def approx(a, b, t=1e-6):
    return abs(a - b) <= t


# ---- pooling --------------------------------------------------------------- #
def test_mean_and_cvar():
    xs = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    assert approx(agg.mean_pool(xs), 0.9)
    # worst decile of 10 values = the single lowest = 0.0
    assert approx(agg.cvar_worst_decile(xs, 0.10), 0.0)
    # p10 differs from mean → captures the intermittent bad frame
    assert agg.cvar_worst_decile(xs) < agg.mean_pool(xs)
    assert agg.mean_pool([]) == 0.0
    assert agg.cvar_worst_decile([]) == 0.0


def test_containment_font_size_invariant():
    R = Region(0.0, 0.7, 1.0, 0.3)          # lower third
    small = Region(0.4, 0.8, 0.05, 0.05)    # tiny, fully inside
    big = Region(0.4, 0.8, 0.5, 0.1)        # bigger, fully inside
    assert approx(agg.containment(small, R), 1.0)
    assert approx(agg.containment(big, R), 1.0)   # size doesn't change C
    half_out = Region(0.4, 0.6, 0.2, 0.2)   # straddles R's top edge (y=0.7)
    assert 0.0 < agg.containment(half_out, R) < 1.0


def test_iou_1d_shrink_proof():
    target = Region(0.0, 0.66, 1.0, 0.34)   # bottom band, y in [0.66,1.0]
    good = Region(0.1, 0.66, 0.3, 0.34)     # same y-extent
    assert approx(agg.iou_1d(good, target, "y"), 1.0)   # y-axis matches fully
    point = Region(0.5, 0.83, 0.02, 0.001)  # subject shrunk to a point on y
    assert agg.iou_1d(point, target, "y") < 0.05        # union denom kills it


def test_separation_bidirectional():
    # text fully covers a tiny subject: rT small but rS = 1 -> low sep
    text = Region(0.0, 0.0, 1.0, 1.0)
    subj = Region(0.4, 0.4, 0.05, 0.05)
    rt, rs = agg.occ_ratios(text, subj)
    assert rs > 0.99 and rt < 0.05
    assert agg.separation_score([rt], [rs]) < 0.05      # caught via rS
    assert approx(agg.separation_score([], []), 0.0)


def test_temporal_iou():
    # observed [1,3], requested [2,4] -> inter=1, union=3 -> 1/3
    assert approx(agg.temporal_iou([(1.0, 3.0)], (2.0, 4.0)), 1.0 / 3.0)
    # perfect
    assert approx(agg.temporal_iou([(2.0, 4.0)], (2.0, 4.0)), 1.0)
    # absent -> 0
    assert agg.temporal_iou([], (2.0, 4.0)) == 0.0


def test_text_accuracy_and_critical_tokens():
    assert approx(text_accuracy("HELLO", "HELLO"), 1.0)
    assert text_accuracy("HELLO", "HELL0") > 0.7      # one-char OCR slip tolerated
    assert text_accuracy("HELLO", "") == 0.0
    # substring-aware: kicker text co-located doesn't tank the headline
    assert text_accuracy("PULL THE PLUG", "SAFETY NOTE PULL THE PLUG") > 0.99
    # critical tokens: char-exact on numerics
    assert critical_tokens_ok(["$39", "400"], "Only $39 at 400 F") is True
    assert critical_tokens_ok(["$39"], "Only $89 today") is False


def test_spans_in_region_center_rule():
    inside = OCRSpan("HI", 0.9, Region(0.45, 0.8, 0.1, 0.05))
    outside = OCRSpan("LOGO", 0.9, Region(0.02, 0.02, 0.1, 0.05))
    R = Region(0.0, 0.66, 1.0, 0.34)
    keep = spans_in_region([inside, outside], R)
    assert [s.text for s in keep] == ["HI"]


def test_subject_track_fallback_and_raise():
    a = Region(0.4, 0.4, 0.2, 0.2)
    tr = SubjectTrack({"f0": a, "f1": None, "f2": a})
    resolved = tr.resolve("mug")
    assert resolved["f1"] is a          # None filled by median-area box
    # all-None -> raise (never fail-open to overlap=0)
    try:
        SubjectTrack({"f0": None, "f1": None}).resolve("mug")
        assert False, "should have raised"
    except SubjectDetectorUnavailable:
        pass


# ---- full pipeline with fakes --------------------------------------------- #
def _sample():
    return Sample(
        item_id="probe1",
        brief_text="a red mug on a wooden desk",
        duration_sec=4.0,
        text_events=[
            TextEvent(id="e1", text="FRESH BREW", region=Region(0.0, 0.7, 1.0, 0.3),
                      t_start=0.0, t_end=4.0, priority="high",
                      critical_tokens=["FRESH"]),
        ],
        subject_layout=SubjectLayout(query="red mug",
                                     target=Region(0.3, 0.2, 0.4, 0.4), axis="xy"),
        condition=ConditionInput(mode="t2v"),
        subject_query="red mug",
        domain="advertisement",
    )


def test_full_pipeline_perfect():
    s = _sample()
    from PIL import Image, ImageDraw
    with tempfile.TemporaryDirectory() as directory:
        frames = []
        for i in range(16):
            path = Path(directory) / f"frame_{i:03d}.png"
            image = Image.new("RGB", (100, 100), (20, 40, 80))
            draw = ImageDraw.Draw(image)
            for x in range(30, 70, 3):
                draw.line((x, 80, x, 87), fill=(240, 240, 240))
            image.save(path)
            frames.append((str(path), i * 4.0 / 15))
        text_span = OCRSpan("FRESH BREW", 0.95, Region(0.3, 0.8, 0.4, 0.08))
        ocr = FakeOCR(default=[text_span])
        subj = FakeSubjectDetector(default=Region(0.3, 0.2, 0.4, 0.4))

        class CaptureVLM(FakeVLM):
            def score_alignment(self, frame_paths, brief_text, claims=None):
                self.paths = frame_paths
                self.seen_claims = claims
                return super().score_alignment(frame_paths, brief_text, claims)

        vlm = CaptureVLM(score=1.0)
        claims = ["A red mug is visible.", "The mug is on a desk.",
                  "The desk is wooden."]
        r = evaluate_item("dummy.mp4", s, ocr=ocr, subject_detector=subj,
                          vlm=vlm, frames=frames, scene_claims=claims)
        assert len(vlm.paths) == 6
        assert [Path(path).name for path in vlm.paths] == [
            f"frame_{i:03d}.png" for i in (0, 3, 6, 9, 12, 15)]
        assert vlm.seen_claims == claims
        assert all("scene_masked" in path for path in vlm.paths)
        with Image.open(frames[0][0]) as before, Image.open(vlm.paths[0]) as after:
            assert before.getpixel((5, 5)) == after.getpixel((5, 5))
            assert before.crop((30, 80, 70, 88)).tobytes() != after.crop((30, 80, 70, 88)).tobytes()
    assert approx(r.text_acc, 1.0, 1e-3)
    assert r.place > 0.9
    assert approx(r.timing, 1.0, 1e-3)
    assert approx(r.separation, 1.0, 1e-3)   # text band and subject don't overlap
    assert approx(r.layout, 1.0, 1e-3)       # subject exactly on target
    assert r.layout_coverage == 1.0
    assert approx(r.scene_align, 1.0)
    assert not r.hard_failures


def test_full_pipeline_critical_token_fail():
    s = _sample()
    frames = [(f"f{i}", i * 4.0 / 3) for i in range(4)]
    # reads "STALE BREW" -> misses critical token FRESH, high-priority -> HF
    ocr = FakeOCR(default=[OCRSpan("STALE BREW", 0.95, Region(0.3, 0.8, 0.4, 0.08))])
    subj = FakeSubjectDetector(default=Region(0.3, 0.2, 0.4, 0.4))
    r = evaluate_item("d.mp4", s, ocr=ocr, subject_detector=subj, frames=frames)
    assert any("critical_token_mismatch" in h for h in r.hard_failures)


def test_adjacent_events_use_halfopen_timestamps_and_keep_final_frame():
    sample = _sample()
    sample.duration_sec = 2.0
    sample.text_events = [
        TextEvent(id="first", text="FIRST", region=Region(0.0, 0.7, 1.0, 0.3),
                  t_start=0.0, t_end=1.0),
        TextEvent(id="second", text="SECOND", region=Region(0.0, 0.7, 1.0, 0.3),
                  t_start=1.0, t_end=2.0),
    ]
    frames = [("f0", 0.0), ("f1", 1.0), ("f2", 2.0)]
    box = Region(0.3, 0.8, 0.4, 0.08)
    ocr = FakeOCR(by_path={
        "f0": [OCRSpan("FIRST", 0.95, box)],
        "f1": [OCRSpan("SECOND", 0.95, box)],
        "f2": [OCRSpan("SECOND", 0.95, box)],
    })
    result = evaluate_item("dummy.mp4", sample, ocr=ocr, frames=frames)
    assert [event.n_frames for event in result.per_event] == [1, 2]
    assert approx(result.text_acc, 1.0)
    assert approx(result.place, 1.0)
    assert approx(result.timing, 1.0)


def test_out_of_window_ocr_lowers_grid_timing_but_not_text_or_separation():
    sample = _sample()
    sample.duration_sec = 2.0
    sample.text_events = [
        TextEvent(id="first", text="FIRST", region=Region(0.0, 0.7, 1.0, 0.3),
                  t_start=0.0, t_end=1.0),
    ]
    frames = [("f0", 0.0), ("f1", 1.0), ("f2", 2.0)]
    ocr = FakeOCR(by_path={
        "f0": [OCRSpan("FIRST", 0.95, Region(0.1, 0.8, 0.2, 0.1))],
        "f1": [OCRSpan("FIRST", 0.95, Region(0.3, 0.3, 0.4, 0.2))],
        "f2": [],
    })
    detector = FakeSubjectDetector(default=Region(0.3, 0.3, 0.4, 0.2))
    result = evaluate_item("dummy.mp4", sample, ocr=ocr,
                           subject_detector=detector, frames=frames)
    assert result.per_event[0].n_frames == 1
    assert approx(result.text_acc, 1.0)
    assert approx(result.separation, 1.0)
    assert approx(result.timing, 0.5 / 1.5)


def test_reference_regime_keeps_the_same_seven_metric_schema():
    sample = _sample()
    sample.condition = ConditionInput(mode="i2v", ref_image="reference.png")
    frames = [(f"f{i}", i * 4.0 / 3) for i in range(4)]
    ocr = FakeOCR(default=[OCRSpan(
        "FRESH BREW", 0.95, Region(0.3, 0.8, 0.4, 0.08))])
    result = evaluate_item("dummy.mp4", sample, ocr=ocr, frames=frames)
    assert result.cond_mode == "i2v"
    assert "cond_score" not in result.as_dict()
    assert approx(result.timing, 1.0)


def test_occlusion_lowers_separation():
    s = _sample()
    frames = [(f"f{i}", i * 4.0 / 3) for i in range(4)]
    ocr = FakeOCR(default=[OCRSpan("FRESH BREW", 0.95, Region(0.3, 0.8, 0.4, 0.1))])
    # subject sitting UNDER the text band -> overlap -> separation drops
    subj = FakeSubjectDetector(default=Region(0.3, 0.78, 0.4, 0.15))
    r = evaluate_item("d.mp4", s, ocr=ocr, subject_detector=subj, frames=frames)
    assert r.separation < 0.99


def test_layout_na_without_request():
    s = _sample()
    s.subject_layout = None
    frames = [(f"f{i}", i * 4.0 / 3) for i in range(4)]
    ocr = FakeOCR(default=[OCRSpan("FRESH BREW", 0.95, Region(0.3, 0.8, 0.4, 0.1))])
    subj = FakeSubjectDetector(default=Region(0.3, 0.2, 0.4, 0.4))
    r = evaluate_item("d.mp4", s, ocr=ocr, subject_detector=subj, frames=frames)
    assert r.layout is None            # N/A when brief doesn't constrain position
    assert r.separation is not None    # Sep still computed (subject_query present)


# ---- metric regression tests ----------------------------------------------- #
def test_ned_nfc_and_no_substring_leak():
    # NFC: composed vs decomposed é compare equal (was 0)
    import unicodedata
    comp = "café"
    decomp = unicodedata.normalize("NFD", comp)
    assert text_accuracy(comp, decomp) > 0.99
    # whole-word: SALE must NOT match inside WHOLESALE (was 1.0) -- boundary holds
    # under case-folding too (folded "sale" still not a whole word in "wholesale").
    assert text_accuracy("SALE", "WHOLESALE") < 0.6
    assert text_accuracy("Sale", "WHOLESALE") == 0.0
    # but extra surrounding WORDS are still tolerated
    assert text_accuracy("PULL THE PLUG", "SAFETY NOTE PULL THE PLUG") > 0.99
    # case is FOLDED: an overlay rendered ALL-CAPS still scores perfect against a
    # title-case target (OCR case is noisy; text-transform is a legit restyle).
    assert text_accuracy("Sale", "SALE") == 1.0
    assert text_accuracy("Power Meets Precision", "POWER MEETS PRECISION") == 1.0
    # content errors still penalised regardless of case
    assert text_accuracy("Sale", "SoldOut") < 0.6
    assert text_accuracy("Sale", "SOLE") < 1.0          # one-char content diff still costs


def test_critical_tokens_stay_case_sensitive():
    # The fuzzy Text score folds case, but the critical-token EXACT gate must NOT:
    # case encodes meaning for units/formulas/identifiers.
    assert critical_tokens_ok(["NaCl"], "add 5g of NaCl") is True
    assert not critical_tokens_ok(["NaCl"], "H2O + NACL")     # NACL != NaCl (case)
    assert critical_tokens_ok(["1 MB"], "size 1 MB") is True
    assert not critical_tokens_ok(["1 MB"], "size 1 Mb")      # Mb != MB (case)
    # boundary class is case-inclusive now that the gate sees mixed case:
    assert not critical_tokens_ok(["Na"], "Banana")           # not a whole token
    assert critical_tokens_ok(["Na"], "add Na now") is True


def test_casefold_multilingual_documented_behavior():
    # Python's locale-independent casefold: document (not fix) the known cases.
    # German eszett folds to 'ss' -> Masse (mass) and Maße (dimensions) collide;
    # this is an accepted OCR-fuzzy-score limitation (critical tokens can protect
    # a case/spelling-sensitive term if a brief needs it).
    assert text_accuracy("Masse", "Maße") == 1.0             # ß -> ss under casefold
    # Greek final sigma vs medial sigma both fold to the same base sigma.
    assert text_accuracy("ς", "σ") == 1.0
    # Turkish dotted/dotless I do NOT compare equal under locale-independent fold.
    assert text_accuracy("İ", "i") < 1.0               # 'İ' vs 'i'


def test_place_is_C_times_D():
    R = Region(0.0, 0.7, 1.0, 0.3)
    # fully contained, centered on anchor -> C=1, D=1 -> 1.0
    centered = Region(0.45, 0.83, 0.1, 0.04)
    assert approx(agg.place_score(centered, R, (0.5, 0.85)), 1.0, 1e-2)
    # fully contained but far from a corner anchor -> C=1, D<1 -> equals D (C*D)
    far = Region(0.0, 0.72, 0.1, 0.04)
    d = agg.anchor_distance_term(far, R, (1.0, 0.99))
    assert approx(agg.place_score(far, R, (1.0, 0.99)), 1.0 * d, 1e-6)


def test_absent_anchor_is_pure_containment():
    # No anchor authored -> NO positional preference -> D=1 -> place == C.
    # A full-height left-third band: text placed anywhere inside (top OR center)
    # must score identically (the free vertical axis must not be penalised).
    band = Region(0.0, 0.0, 0.333, 1.0)          # left-third, FULL HEIGHT
    top = Region(0.10, 0.05, 0.13, 0.06)         # correct side, high up
    mid = Region(0.10, 0.47, 0.13, 0.06)         # correct side, centered
    assert agg.anchor_distance_term(top, band, None) == 1.0
    assert agg.anchor_distance_term(mid, band, None) == 1.0
    # both fully contained -> both place == C == 1.0 (no center bias)
    assert approx(agg.place_score(top, band, None), 1.0, 1e-9)
    assert approx(agg.place_score(mid, band, None), 1.0, 1e-9)
    # containment still governs: text partly outside the band scores < 1
    partly_out = Region(0.28, 0.4, 0.13, 0.06)   # spills past x=0.333
    assert agg.place_score(partly_out, band, None) < 1.0
    assert approx(agg.place_score(partly_out, band, None),
                  agg.containment(partly_out, band), 1e-9)
    # an EXPLICIT anchor still applies its Gaussian penalty (regression guard)
    assert agg.anchor_distance_term(top, band, (0.165, 0.5)) < 1.0


def test_cvar_fractional_not_ceil():
    xs = [0.0, 0.5] + [1.0] * 14           # 16 frames; two low values
    # ceil bug would average the two lowest -> (0.0+0.5)/2 = 0.25
    # exact CVaR0.90: mass=1.6 -> 1.0*0.0 + 0.6*0.5, /1.6 = 0.1875
    assert approx(agg.cvar_worst_decile(xs, 0.10), (0.0 + 0.6 * 0.5) / 1.6, 1e-6)


def test_clamp_rejects_nan():
    import math as _m
    try:
        agg.clamp(_m.nan)
        assert False, "clamp(NaN) should raise, not silently return a bound"
    except ValueError:
        pass


def test_scene_judgment_requires_exact_booleans():
    from ivbench_eval.backends.vlm import _strict_bools
    assert _strict_bools('[true, "false", false]', 3) == [True, False, False]
    assert _strict_bools('[true, false]', 3) is None
    assert _strict_bools('[true, 1, false]', 3) is None


def test_content_assignment_decouples_text_from_place():
    # Correct text rendered OUTSIDE its requested region: Text should stay HIGH
    # (content match), Place should be LOW (wrong location). Region coupling used
    # to force both to 0.
    s = _sample()
    s.subject_layout = None
    frames = [(f"g{i}", i * 4.0 / 3) for i in range(4)]
    # text correct but sitting top-left, far from the requested lower-third band
    misplaced = OCRSpan("FRESH BREW", 0.95, Region(0.02, 0.02, 0.3, 0.06))
    ocr = FakeOCR(default=[misplaced])
    subj = FakeSubjectDetector(default=Region(0.3, 0.2, 0.4, 0.4))
    r = evaluate_item("d.mp4", s, ocr=ocr, subject_detector=subj, frames=frames)
    assert r.text_acc > 0.9        # content correct
    assert r.place < 0.5           # but misplaced
    assert not r.hard_failures     # FRESH present -> critical token ok


def test_subject_absent_scores_layout_zero_not_na():
    s = _sample()   # has subject_layout with query "red mug"
    frames = [(f"h{i}", i * 4.0 / 3) for i in range(4)]
    ocr = FakeOCR(default=[OCRSpan("FRESH BREW", 0.95, Region(0.3, 0.8, 0.4, 0.08))])
    subj = FakeSubjectDetector(default=None)   # detector ran, found nothing
    r = evaluate_item("d.mp4", s, ocr=ocr, subject_detector=subj, frames=frames)
    assert r.layout == 0.0                     # absence is a 0, not a free N/A
    assert r.layout_contain == 0.0
    assert r.separation == 0.0
    assert any("subject_absent" in h for h in r.hard_failures)


def test_no_matched_text_scores_separation_zero():
    s = _sample()
    frames = [(f"f{i}", i * 4.0 / 3) for i in range(4)]
    r = evaluate_item("d.mp4", s, ocr=FakeOCR(default=[]),
                      subject_detector=FakeSubjectDetector(
                          default=Region(0.3, 0.2, 0.4, 0.4)), frames=frames)
    assert r.separation == 0.0


def test_sample_mean_and_applicable_layout_denominator():
    results = []
    for i, score in enumerate((1.0, 0.0, 0.0)):
        r = ItemResult(item_id=str(i), text_acc=score, place=score,
                       timing=score, separation=score, scene_align=score,
                       layout_applicable=i < 2,
                       layout=score if i < 2 else None,
                       layout_contain=score if i < 2 else None)
        r.domain = ("science", "science", "tutorial")[i]
        r.cond_mode = ("t2v", "r2v", "i2v")[i]
        results.append(r)
    summary = macro_summary(results)
    assert len(summary["columns"]) == 7
    assert "cond_score" not in summary["columns"]
    assert approx(summary["columns"]["text_acc"]["macro"], 1 / 3)
    assert approx(summary["columns"]["layout"]["macro"], 0.5)
    assert summary["columns"]["layout"]["denominator"] == 2
    results[2].scene_align = None
    summary = macro_summary(results)
    assert summary["columns"]["scene_align"]["macro"] is None
    assert approx(summary["columns"]["scene_align"]["coverage"], 2 / 3)


def test_narrow_window_frame_cells_tile():
    # midpoint cells tile [0, duration] with no gap/overlap
    frames = [("a", 0.0), ("b", 1.0), ("c", 4.0)]
    from ivbench_eval.evaluate import _frame_cells
    cells = _frame_cells(frames, 4.0)
    spans = sorted((lo, hi) for (_ts, lo, hi) in cells.values())
    assert approx(spans[0][0], 0.0) and approx(spans[-1][1], 4.0)
    for i in range(len(spans) - 1):
        assert approx(spans[i][1], spans[i + 1][0])   # contiguous


# ---- backend parsing tests -------------------------------------------------- #
def test_ppocr_predict_valid_empty_vs_schema_drift():
    from ivbench_eval.backends.ocr import _parse_ppocr_predict
    # canonical no-text frame: rec_texts=[] -> [] (valid)
    assert _parse_ppocr_predict([{"rec_texts": []}], 100, 100) == []
    # a good frame parses
    spans = _parse_ppocr_predict(
        [{"rec_texts": ["HELLO"], "rec_scores": [0.9],
          "rec_polys": [[[10, 10], [50, 10], [50, 30], [10, 30]]]}], 100, 100)
    assert len(spans) == 1 and spans[0].text == "HELLO" and spans[0].box is not None
    # schema drift must RAISE, never silent []:
    for bad in (None, [], [42], [{"foo": 1}],           # no result / no dict / no rec_texts
                [{"rec_texts": 42}],                     # non-list rec_texts
                [{"rec_texts": ["A", "B"], "rec_scores": [0.9]}],   # len mismatch
                [{"rec_texts": ["A"], "rec_polys": [[[0, 0]]]}]):   # malformed poly
        try:
            _parse_ppocr_predict(bad, 100, 100)
            assert False, f"should have raised on {bad!r}"
        except RuntimeError:
            pass


def test_ppocr_legacy_valid_empty_vs_drift():
    from ivbench_eval.backends.ocr import _parse_ppocr_legacy
    assert _parse_ppocr_legacy(None, 100, 100) == []          # no text
    assert _parse_ppocr_legacy([None], 100, 100) == []        # [None] no text
    assert _parse_ppocr_legacy([[]], 100, 100) == []          # [[]] no text
    good = [[[[[0, 0], [10, 0], [10, 5], [0, 5]], ("HI", 0.9)]]]
    assert len(_parse_ppocr_legacy(good, 100, 100)) == 1
    for bad in ({}, 0, [0], [{}], []):                        # falsy junk + bare [] = drift
        try:
            _parse_ppocr_legacy(bad, 100, 100)
            assert False, f"should have raised on {bad!r}"
        except RuntimeError:
            pass
    # all pages iterated (not just res[0])
    good = [[[[[0, 0], [10, 0], [10, 5], [0, 5]], ("HI", 0.9)]],
            [[[[0, 0], [10, 0], [10, 5], [0, 5]], ("YO", 0.8)]]]
    assert len(_parse_ppocr_legacy(good, 100, 100)) == 2


def test_ppocr_predict_edge_cases():
    from ivbench_eval.backends.ocr import _parse_ppocr_predict
    # tuple rec_texts of len 0 = valid empty
    assert _parse_ppocr_predict([{"rec_texts": ()}], 100, 100) == []
    # nonempty parallel array with empty rec_texts = drift (validated before n==0)
    try:
        _parse_ppocr_predict([{"rec_texts": [], "rec_scores": [0.9]}], 100, 100)
        assert False
    except RuntimeError:
        pass
    # a tuple wrapper of one result object parses
    q = [[[10, 10], [50, 10], [50, 30], [10, 30]]]
    got = _parse_ppocr_predict(
        ({"rec_texts": ["HI"], "rec_scores": [0.9], "rec_polys": q},), 100, 100)
    assert len(got) == 1 and got[0].text == "HI"


def test_quad_collinear_and_nan_raise():
    from ivbench_eval.backends.ocr import _box_from_quad
    for bad in ([[0, 0], [5, 5], [10, 10]],                    # collinear diagonal
                [[0, 0], [10, 0], [float("nan"), 5]]):         # non-finite
        try:
            _box_from_quad(bad, 100, 100)
            assert False, f"should have raised on {bad!r}"
        except ValueError:
            pass
    # valid rectangle still works
    ok = _box_from_quad([[10, 10], [50, 10], [50, 30], [10, 30]], 100, 100)
    assert ok.w > 0 and ok.h > 0


def test_finite_box_guard():
    from ivbench_eval.backends.vision import _finite_box_or_raise, SubjectDetectorUnavailable
    assert _finite_box_or_raise(0, 0, 10, 20, "t") == [0.0, 0.0, 10.0, 20.0]
    # negative-origin but ordered box is VALID (area formula fix)
    assert _finite_box_or_raise(-10, -10, 5, 5, "t") == [-10.0, -10.0, 5.0, 5.0]
    for bad in [(0, 0, float("nan"), 5), (10, 0, 5, 20), (0, 0, 0, 5)]:
        try:
            _finite_box_or_raise(*bad, ctx="t")
            assert False, f"should have raised on {bad!r}"
        except SubjectDetectorUnavailable:
            pass


def test_strict_conf_rejects_bad_values():
    from ivbench_eval.backends.ocr import _strict_conf
    assert _strict_conf(0.9) == 0.9 and _strict_conf(1) == 1.0 and _strict_conf(0) == 0.0
    for bad in (True, "0.9", float("nan"), float("inf"), -0.1, 1.5, None):
        try:
            _strict_conf(bad)
            assert False, f"should have raised on {bad!r}"
        except RuntimeError:
            pass


def test_seq_len_scalar_and_iterator_raise():
    from ivbench_eval.backends.ocr import _seq_len_or_raise, _parse_ppocr_predict
    assert _seq_len_or_raise([1, 2, 3], "x") == 3
    assert _seq_len_or_raise((1, 2), "x") == 2
    for bad in (0, 0.9, iter([1, 2])):                        # scalar / lazy iter
        try:
            _seq_len_or_raise(bad, "x")
            assert False, f"should have raised on {bad!r}"
        except RuntimeError:
            pass
    # BLOCKER: rec_scores scalar/iterator with empty rec_texts must RAISE
    for bad in ([{"rec_texts": [], "rec_scores": 0}],
                [{"rec_texts": [], "rec_scores": iter([0.9])}]):
        try:
            _parse_ppocr_predict(bad, 100, 100)
            assert False
        except RuntimeError:
            pass


def test_legacy_tuple_empties_raise():
    from ivbench_eval.backends.ocr import _parse_ppocr_legacy
    # tuple containers must NOT pass as valid-empty (list-only contract)
    for bad in ([()], (None,), ((),)):
        try:
            _parse_ppocr_legacy(bad, 100, 100)
            assert False, f"should have raised on {bad!r}"
        except RuntimeError:
            pass


def test_strict_conf_accepts_numpy_float():
    from ivbench_eval.backends.ocr import _strict_conf
    try:
        import numpy as np
    except ImportError:
        return
    assert abs(_strict_conf(np.float32(0.9)) - 0.9) < 1e-6
    assert _strict_conf(np.float64(1.0)) == 1.0
    try:
        _strict_conf(np.float32("nan"))
        assert False, "NaN numpy float should raise"
    except RuntimeError:
        pass


def test_ppocr_predict_cardinality():
    from ivbench_eval.backends.ocr import _parse_ppocr_predict
    # >1 result object for a single image = schema drift
    try:
        _parse_ppocr_predict([{"rec_texts": []}, {"rec_texts": []}], 100, 100)
        assert False, "two results for one image should raise"
    except RuntimeError:
        pass
    # exactly one empty result is a valid no-text frame
    assert _parse_ppocr_predict(
        [{"rec_texts": [], "rec_scores": [], "rec_polys": []}], 100, 100) == []


def test_quad_shoelace_overflow_raises():
    from ivbench_eval.backends.ocr import _box_from_quad
    huge = 1e200
    try:
        _box_from_quad([[0, 0], [huge, 0], [huge, huge], [0, huge]], 100, 100)
        assert False, "overflow-to-NaN shoelace should raise"
    except ValueError:
        pass


def test_strict_conf_rejects_numpy_bool():
    from ivbench_eval.backends.ocr import _strict_conf
    try:
        import numpy as np
    except ImportError:
        return
    try:
        _strict_conf(np.bool_(True))
        assert False, "numpy.bool_ should raise (not coerce to 1.0)"
    except RuntimeError:
        pass
    assert abs(_strict_conf(np.float32(0.9)) - 0.9) < 1e-6  # real numpy float ok


if __name__ == "__main__":
    import sys
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        fn()
        passed += 1
        print(f"ok  {fn.__name__}")
    print(f"\n{passed}/{len(fns)} passed")
    sys.exit(0)
