"""
Pydantic schema for the VLM computer-use video analysis study.

This is the schema defined in wiki/concepts/video-to-action-schemas.md and
used throughout wiki/runbooks/05-smoke-test.md and 06-harness-execution.md.

Two variants are defined:
- VideoAnalysis (reasoning-first, the default, literature-preferred)
- VideoAnalysisAnswerFirst (answer-first, for the smoke test's ordering variant)

Both produce JSON Schema via .model_json_schema() that's used as the
response_format argument to LiteLLM.

Critical design note: Action.value is flattened to explicit per-type fields
(value_text, value_scroll, value_number) instead of Optional[object] to avoid
the anyOf-with-null landmine flagged in
wiki/concepts/pydantic-schema-cross-engine-compatibility.md.
"""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────────────
# Shared sub-models
# ─────────────────────────────────────────────────────────────────────────────


class Target(BaseModel):
    """What an action is directed at. At least one of `label` or `coordinate`
    should be present (but we can't express "at least one of" cleanly in JSON
    Schema, so we validate this at parse time instead)."""

    kind: Literal["element", "coordinate", "app", "url", "keyboard", "region"] = Field(
        description="The kind of thing being targeted"
    )
    label: Optional[str] = Field(
        default=None,
        description="Human-readable description of the target (Playwright-MCP style)",
    )
    coordinate: Optional[List[int]] = Field(
        default=None,
        description="[x, y] pixel coordinates in the source frame",
        min_items=2,
        max_items=2,
    )


class ScrollValue(BaseModel):
    """Structured value for scroll actions."""

    direction: Literal["up", "down", "left", "right"] = Field(
        description="Scroll direction"
    )
    amount: int = Field(description="Scroll amount (pixels or clicks)")


ACTION_TYPES = Literal[
    "click",
    "double_click",
    "right_click",
    "type",
    "key",
    "scroll",
    "drag",
    "hover",
    "navigate",
    "launch_app",
    "wait",
    "read",
    "verify",
    "other",
]


class Action(BaseModel):
    """A single user action within a step. Value fields are flattened
    (value_text, value_scroll, value_number) to avoid the Optional[object]
    schema landmine — see wiki/concepts/pydantic-schema-cross-engine-compatibility.md."""

    type: ACTION_TYPES = Field(description="The action verb from the controlled vocabulary")
    target: Target = Field(description="What the action is directed at")
    value_text: Optional[str] = Field(
        default=None,
        description="Text typed, URL navigated to, key pressed, or app name. Used for type/key/navigate/launch_app actions.",
    )
    value_scroll: Optional[ScrollValue] = Field(
        default=None, description="Scroll direction and amount. Used for scroll actions."
    )
    value_number: Optional[int] = Field(
        default=None,
        description="Numeric value for actions that need one (e.g. wait duration in ms).",
    )


class Environment(BaseModel):
    """Execution context of the video — OS, application, resolution."""

    os: Optional[str] = Field(
        default=None, description="Operating system (macOS, Windows, Linux, iOS, Android)"
    )
    app: Optional[str] = Field(
        default=None, description="Primary application or browser observed in the video"
    )
    resolution: Optional[List[int]] = Field(
        default=None,
        description="[width, height] of the source video in pixels",
        min_items=2,
        max_items=2,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Step (reasoning-first — the default)
# ─────────────────────────────────────────────────────────────────────────────


class Step(BaseModel):
    """A single step in the video analysis. Fields are ordered so that reasoning
    comes BEFORE the concrete action — per the literature, this ordering
    minimizes format tax (see wiki/concepts/structured-output-quality.md)."""

    id: int = Field(description="1-indexed sequential step number")
    start: str = Field(
        description="Start timestamp in MM:SS or H:MM:SS.sss format (Gemini-native)"
    )
    end: str = Field(description="End timestamp in MM:SS or H:MM:SS.sss format")
    description: str = Field(
        description="One natural-language sentence describing what happened in this step"
    )
    intent: str = Field(description="Why the user took this step — the goal")
    observed_state: Optional[str] = Field(
        default=None, description="What the UI looked like before this step (precondition)"
    )
    expected_outcome: Optional[str] = Field(
        default=None, description="What should happen after this step (postcondition)"
    )
    action: Action = Field(
        description="The concrete action that was performed (target, value, verb)"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Step (answer-first — for smoke test ordering variant)
# ─────────────────────────────────────────────────────────────────────────────


class StepAnswerFirst(BaseModel):
    """Answer-first variant for the smoke test. Action is the first field after
    id/start/end, forcing the model to commit to an action type before
    generating the description. Literature predicts this is WORSE than
    reasoning-first — we measure the delta empirically."""

    id: int = Field(description="1-indexed sequential step number")
    start: str = Field(description="Start timestamp in MM:SS format")
    end: str = Field(description="End timestamp in MM:SS format")
    action: Action = Field(description="The concrete action that was performed")
    description: str = Field(
        description="One natural-language sentence describing what happened"
    )
    intent: str = Field(description="Why the user took this step — the goal")
    observed_state: Optional[str] = Field(
        default=None, description="What the UI looked like before this step"
    )
    expected_outcome: Optional[str] = Field(
        default=None, description="What should happen after this step"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Top-level schema
# ─────────────────────────────────────────────────────────────────────────────


class VideoAnalysis(BaseModel):
    """Top-level schema for the VLM computer-use comparison study.

    Reasoning-first ordering — literature-preferred, the default for the
    main study run."""

    video_id: str = Field(description="Opaque identifier for the clip")
    video_duration: str = Field(description="Total clip duration in MM:SS format")
    overall_goal: str = Field(
        description="What the user was trying to accomplish across all steps"
    )
    environment: Environment = Field(description="OS, app, and resolution context")
    steps: List[Step] = Field(description="Ordered list of steps in the video")


class VideoAnalysisAnswerFirst(BaseModel):
    """Answer-first variant for the smoke test.

    Identical to VideoAnalysis except each step uses StepAnswerFirst, which
    places action before description/intent. Used to isolate the
    reasoning-first-vs-answer-first ordering effect in the smoke test."""

    video_id: str
    video_duration: str
    overall_goal: str
    environment: Environment
    steps: List[StepAnswerFirst]


# ─────────────────────────────────────────────────────────────────────────────
# Free-form parser (for smoke test's free-form baseline)
# ─────────────────────────────────────────────────────────────────────────────


def parse_freeform_to_video_analysis(text: str, video_id: str) -> dict:
    """Deterministic regex-based extraction from free-form model output to
    the VideoAnalysis schema.

    Per dottxt's methodology warning (see wiki/concepts/structured-output-quality.md),
    using an LLM as a parser for free-form baselines under-scores them by ~4 pp.
    This function uses regex instead.

    Returns a dict that can be validated with VideoAnalysis.model_validate().
    Returns an empty skeleton if parsing fails entirely — the judge will score it as 0.
    """
    import re

    # Very rough heuristic — will be iterated on pilot data
    steps = []
    current = {}

    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue

        # Match "Step N:" or "N." to start a step
        m = re.match(r"^(?:Step\s+)?(\d+)[.:]\s*(.*)", line)
        if m:
            if current:
                steps.append(current)
            current = {"id": int(m.group(1)), "description": m.group(2)}
            continue

        # Match timestamps
        m = re.search(r"(\d{1,2}:\d{2})\s*[-–]\s*(\d{1,2}:\d{2})", line)
        if m and "start" not in current:
            current["start"] = m.group(1)
            current["end"] = m.group(2)
            continue

    if current:
        steps.append(current)

    return {
        "video_id": video_id,
        "video_duration": "00:00",  # unknown from free-form
        "overall_goal": "",  # unknown from free-form
        "environment": {"os": None, "app": None, "resolution": None},
        "steps": [
            {
                "id": s.get("id", i + 1),
                "start": s.get("start", "00:00"),
                "end": s.get("end", "00:00"),
                "description": s.get("description", ""),
                "intent": "",
                "action": {
                    "type": "other",
                    "target": {"kind": "region", "label": None, "coordinate": None},
                },
            }
            for i, s in enumerate(steps)
        ],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Schema export (for use in LiteLLM response_format)
# ─────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    import json

    print("=" * 70)
    print("VideoAnalysis (reasoning-first) JSON Schema:")
    print("=" * 70)
    print(json.dumps(VideoAnalysis.model_json_schema(), indent=2))
    print()

    print("=" * 70)
    print("VideoAnalysisAnswerFirst JSON Schema:")
    print("=" * 70)
    print(json.dumps(VideoAnalysisAnswerFirst.model_json_schema(), indent=2))
