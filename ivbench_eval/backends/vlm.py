"""VLM backend — Gemini API for scene-brief alignment (the Scene column).

Scene Align judges frozen visual claims against six sampled frames after
OCR-localized text is pixelated.

Interface: VLMBackend.score_alignment(frame_paths, brief_text, claims=None) -> AlignResult

Real impl = Gemini (google-genai). Fake returns a fixed score for offline tests.
API key from GEMINI_API_KEY / GOOGLE_API_KEY.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Optional, Protocol, runtime_checkable


@dataclass
class AlignResult:
    score: float                       # fraction of atomic claims supported [0,1]
    claims: list[str] = field(default_factory=list)
    supported: list[bool] = field(default_factory=list)
    raw: str = ""


@runtime_checkable
class VLMBackend(Protocol):
    def score_alignment(self, frame_paths: list[str], brief_text: str,
                        claims: Optional[list[str]] = None) -> AlignResult:
        ...


_JUDGE_SYS = (
    "You are shown frames sampled from one video and a list of atomic visual "
    "claims about the scene. For each claim answer strictly true or false: is "
    "it supported by what is visible across these frames? Judge only objects, "
    "attributes, actions, and setting. On-screen text has been pixelated out; "
    "ignore the pixelated patches. Return a JSON list of booleans in the same "
    "order as the claims."
)


class GeminiVLMBackend:
    """Gemini scene-alignment judge (google-genai)."""

    def __init__(self, model: str = "gemini-2.5-flash",
                 api_key: Optional[str] = None,
                 max_frames: int = 6) -> None:
        self._model = model
        self._api_key = (api_key or os.environ.get("GEMINI_API_KEY")
                         or os.environ.get("GOOGLE_API_KEY"))
        self._max_frames = max_frames
        self._client = None

    def _ensure(self):
        if self._client is not None:
            return
        if not self._api_key:
            raise RuntimeError(
                "GeminiVLMBackend needs GEMINI_API_KEY (or GOOGLE_API_KEY) in "
                "the environment, or api_key=... passed in."
            )
        try:
            from google import genai  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "GeminiVLMBackend requires `google-genai` (pip install "
                f"google-genai). Import failed: {type(exc).__name__}: {exc}"
            ) from exc
        self._client = genai.Client(api_key=self._api_key)

    def _gen(self, system: str, user_parts: list) -> str:  # pragma: no cover
        from google.genai import types  # type: ignore
        resp = self._client.models.generate_content(  # type: ignore[attr-defined]
            model=self._model,
            contents=user_parts,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema={"type": "ARRAY", "items": {"type": "BOOLEAN"}},
            ),
        )
        return resp.text or ""

    def score_alignment(self, frame_paths: list[str], brief_text: str,
                        claims: Optional[list[str]] = None) -> AlignResult:  # pragma: no cover
        if not claims or not 3 <= len(claims) <= 8:
            raise ValueError("scene judgment requires 3–8 frozen visual claims")
        if len(frame_paths) != self._max_frames:
            raise ValueError(f"scene judgment requires {self._max_frames} frames")
        self._ensure()
        from google.genai import types  # type: ignore
        parts: list = [f"Claims (JSON): {json.dumps(claims)}"]
        for fp in frame_paths:
            with open(fp, "rb") as f:
                parts.append(types.Part.from_bytes(data=f.read(),
                                                   mime_type="image/png"))
        last_error = None
        for attempt in range(3):
            try:
                raw = self._gen(_JUDGE_SYS, parts)
            except Exception as exc:
                last_error = exc
                raw = ""
            supported = _strict_bools(raw, len(claims))
            if supported is not None:
                score = sum(supported) / len(claims)
                return AlignResult(score=score, claims=list(claims),
                                   supported=supported, raw=raw)
            if attempt < 2:
                time.sleep(4)
        raise ValueError("scene judgment did not return one boolean per claim") from last_error


def _strict_bools(raw: str, expected: int) -> Optional[list[bool]]:
    raw = (raw or "").strip()
    if raw.startswith("```"):
        nl = raw.find("\n")
        if nl != -1:
            raw = raw[nl + 1:]
        raw = raw.rsplit("```", 1)[0].strip()
    try:
        v = json.loads(raw)
    except Exception:
        return None
    if isinstance(v, dict):
        for k in ("results", "answers", "supported", "data"):
            if isinstance(v.get(k), list):
                v = v[k]
                break
    if not isinstance(v, list) or len(v) != expected:
        return None
    result = []
    for value in v:
        if isinstance(value, bool):
            result.append(value)
        elif isinstance(value, str) and value.strip().lower() in ("true", "yes", "supported"):
            result.append(True)
        elif isinstance(value, str) and value.strip().lower() in ("false", "no", "unsupported"):
            result.append(False)
        else:
            return None
    return result


class FakeVLM:
    """Returns a fixed alignment score for offline tests."""

    def __init__(self, score: float = 1.0,
                 claims: Optional[list[str]] = None) -> None:
        self._score = score
        self._claims = claims or ["scene matches brief"]

    def score_alignment(self, frame_paths: list[str], brief_text: str,
                        claims: Optional[list[str]] = None) -> AlignResult:
        if not claims:
            raise ValueError("frozen scene claims required")
        cl = claims
        n_true = int(round(self._score * len(cl)))
        supported = [i < n_true for i in range(len(cl))]
        return AlignResult(score=self._score, claims=list(cl),
                           supported=supported, raw="fake")
