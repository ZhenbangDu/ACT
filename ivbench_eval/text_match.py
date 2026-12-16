"""String matching for the Text column: NED + critical-token exact match.

Pure, offline. Reused convention from the main repo's scoring.py: CASE-FOLD,
whitespace-collapse, substring-aware so decorative co-located text doesn't
falsely penalize a legible target. Text accuracy scores CONTENT, not letter
case -- OCR case on video type is noisy and overlay renderers legitimately
restyle case (text-transform:uppercase), so folding keeps the metric fair and
apples-to-apples across baked-text and overlay methods alike.
"""

from __future__ import annotations

import re
import unicodedata


def _norm(s: str, fold_case: bool = False) -> str:
    """NFC-normalize, collapse whitespace, and OPTIONALLY case-fold. This private
    helper defaults to CASE-SENSITIVE (fold_case=False) so it never silently
    changes a caller's behaviour; each public entry point opts in explicitly --
    the fuzzy Text score folds case, the critical-token gate does not. NFC makes
    'é' (composed) == 'e'+combining-acute compare equal."""
    s = unicodedata.normalize("NFC", s or "")
    s = " ".join(s.split())
    return s.casefold() if fold_case else s


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def normalized_edit_distance(target: str, recognized: str,
                             fold_case: bool = True) -> float:
    """NED in [0,1]; 0 identical, 1 maximally different (ICDAR-2019 form).

    NFC-normalized; CASE-INSENSITIVE by default (fold_case=True). Punctuation is
    preserved. Pass fold_case=False for a case-strict variant.
    """
    t, r = _norm(target, fold_case), _norm(recognized, fold_case)
    if not t and not r:
        return 0.0
    denom = max(len(t), len(r))
    if denom == 0:
        return 0.0
    return min(1.0, _levenshtein(t, r) / denom)


def substring_aware_ned(target: str, recognized: str,
                        fold_case: bool = True) -> float:
    """NED of target against the best-matching WHOLE-WORD window of recognized.

    Tolerant only of extra *surrounding words* (a co-located kicker/label), NOT
    of the target being a substring of a longer word: 'SALE' vs 'WHOLESALE'
    scores LOW (no whole-word window equals 'SALE'), while 'PULL THE PLUG' vs
    'SAFETY NOTE PULL THE PLUG' scores ~1 (the trailing three words match).
    Reduces to plain NED when recognized has no extra words. CASE-INSENSITIVE by
    default (fold_case=True) -- content, not letter case, is what Text scores.
    """
    t = _norm(target, fold_case)
    r = _norm(recognized, fold_case)
    if not t and not r:
        return 0.0
    if not t or not r:
        return 1.0
    denom = max(len(t), 1)
    t_words = t.split(" ")
    words = r.split(" ")
    # exact whole-word-subsequence containment → 0 (boundary-safe: compares word
    # lists, so 'sale' cannot match inside 'wholesale').
    nt = len(t_words)
    for i in range(len(words) - nt + 1):
        if words[i:i + nt] == t_words:
            return 0.0
    if len(r) <= len(t):
        return min(1.0, _levenshtein(t, r) / max(len(t), len(r)))
    pad = max(4, len(t) // 5)
    best = _levenshtein(t, r)
    for i in range(len(words)):
        acc = ""
        for j in range(i, len(words)):
            acc = words[j] if not acc else acc + " " + words[j]
            if len(acc) < len(t) - pad:
                continue
            best = min(best, _levenshtein(t, acc))
            if best == 0:
                return 0.0
            if len(acc) > len(t) + pad:
                break
    return min(1.0, best / denom)


def text_accuracy(target: str, recognized: str) -> float:
    """1 - substring-aware NED, in [0,1]. Higher = better. (Text column unit.)
    NFC-normalized, CASE-INSENSITIVE, whole-word-window tolerant."""
    return 1.0 - substring_aware_ned(target, recognized)


def critical_tokens_ok(tokens: list[str], recognized: str) -> bool:
    """All critical tokens (numbers/units/proper nouns) present char-exact.

    Char-exact = the token appears as a contiguous, CASE-SENSITIVE, boundary-
    respecting substring of the recognized text. Case is preserved here even
    though the fuzzy Text score folds it: for units/formulas/identifiers case
    encodes meaning ('NaCl' != 'NACL', '1 Mb' != '1 MB'), so this exact-match
    gate stays strict. A single miss → False (drives the critical_token_mismatch
    hard-failure count). No tokens → True.
    """
    if not tokens:
        return True
    r = _norm(recognized, fold_case=False)
    for tok in tokens:
        tn = _norm(tok, fold_case=False)
        if not tn:
            continue
        # word-boundary match when the token is alphanumeric-bounded; else plain.
        # boundary class is case-inclusive ([A-Za-z]) since r is NOT folded here.
        pat = re.escape(tn)
        if re.search(rf"(?<![0-9A-Za-z]){pat}(?![0-9A-Za-z])", r) is None:
            return False
    return True
