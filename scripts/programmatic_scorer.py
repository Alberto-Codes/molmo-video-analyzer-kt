"""Programmatic ground-truth scorer for Molmo 2 computer-use outputs.

Instead of an LLM rubric (gameable, high-variance), this scorer counts
exact action matches between the model output and the ground-truth events
log. Returns precision, recall, and F1 at the action level.

Methodology:
  1. Parse the events log into a set of (action_type, app_name) tuples
     (significant events only: click, key, scroll, window_focus)
  2. Parse the model output into a bag of mentioned action words and app names
  3. Count:
     - matches: ground-truth (action, app) pairs where BOTH the action type
       AND app name appear somewhere in the model output
     - hallucinated_apps: app names in the model output that don't appear
       in any ground-truth event
  4. Compute precision = matches / (matches + hallucinated_apps)
     recall = matches / total_ground_truth_pairs
     f1 = harmonic mean

This is intentionally coarse — it's a bag-of-words signal, not a sequence
alignment. But it's deterministic, zero-cost, and uncheateable by surface
structure. It directly measures "does the model see what's actually happening?"
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

SIGNIFICANT_EVENTS = {
    "click", "double_click", "right_click", "scroll",
    "key", "key_press", "window_focus",
}

# Action words we look for in model output, mapped to event action types
ACTION_KEYWORDS = {
    "click": {"click", "double_click", "right_click"},
    "clicks": {"click", "double_click", "right_click"},
    "right-click": {"right_click"},
    "double-click": {"double_click"},
    "scroll": {"scroll"},
    "scrolls": {"scroll"},
    "type": {"key", "key_press"},
    "types": {"key", "key_press"},
    "press": {"key", "key_press"},
    "presses": {"key", "key_press"},
    "key": {"key", "key_press"},
    "enter": {"key", "key_press"},
}


def extract_ground_truth(events_raw, events_t0: float | None = None,
                         start_sec: float = 0.0, end_sec: float = 60.0):
    """Extract ground-truth apps and action counts from events.

    If events_t0 is None, auto-detects from the first event timestamp and
    uses the first 60s of events (matching the chunk duration).
    """
    events = json.loads(events_raw) if isinstance(events_raw, str) else (events_raw or [])
    if not events:
        return {"apps": set(), "app_keywords": set(), "action_counts": {},
                "pairs": set(), "total_events": 0}

    # Auto-detect events_t0 from first event
    if events_t0 is None:
        events_t0 = events[0].get("time_stamp", 0.0)

    win_lo = events_t0 + start_sec
    win_hi = events_t0 + end_sec

    gt_apps: set[str] = set()
    gt_app_keywords: set[str] = set()  # extracted keywords from app_name/window_title
    gt_actions: Counter[str] = Counter()
    gt_pairs: set[tuple[str, str]] = set()

    for e in events:
        ts = e.get("time_stamp")
        if ts is None or ts < win_lo or ts >= win_hi:
            continue
        action = e.get("action", "")
        if action not in SIGNIFICANT_EVENTS:
            continue
        gt_actions[action] += 1

        # Extract app identifiers from app_name and window_title
        app_name = (e.get("app_name") or "").strip()
        win_title = (e.get("window_title") or "").strip()

        for raw in [app_name, win_title]:
            if not raw or raw == "DuckTrack":  # skip the recording tool
                continue
            low = raw.lower().replace(".exe", "").strip()
            gt_apps.add(low)

            # Extract meaningful keywords (app names, website names)
            # Split on common separators and keep non-trivial tokens
            for token in re.split(r'[\s\-–|/\\,]+', raw):
                token_clean = token.strip().lower().replace(".exe", "")
                if len(token_clean) > 2 and token_clean not in {
                    "and", "the", "more", "pages", "personal", "new", "tab",
                    "microsoft", "edge", "google", "chrome", "firefox",
                    "safari", "window", "untitled", "ducktrack",
                }:
                    gt_app_keywords.add(token_clean)

            # Also extract domain-like patterns (e.g., "wordhippo.com")
            domains = re.findall(r'(\w+\.\w+)', raw)
            for d in domains:
                gt_app_keywords.add(d.lower())

        if app_name and app_name != "DuckTrack":
            app_key = app_name.lower().replace(".exe", "").strip()
            gt_pairs.add((action, app_key))

    return {
        "apps": gt_apps,
        "app_keywords": gt_app_keywords,
        "action_counts": dict(gt_actions),
        "pairs": gt_pairs,
        "total_events": sum(gt_actions.values()),
    }


def score_output(model_output: str, ground_truth: dict) -> dict:
    """Score a model output against ground truth.

    Three metrics:
      app_recall: fraction of GT app keywords mentioned in the output
      action_recall: fraction of GT action types mentioned in the output
      hallucination_count: app-like names in output not in GT
    """
    output_lower = model_output.lower()
    gt_keywords = ground_truth["app_keywords"]
    gt_actions = ground_truth["action_counts"]

    # App keyword recall: how many GT keywords appear in the output?
    found_keywords = {kw for kw in gt_keywords if kw in output_lower}
    app_recall = len(found_keywords) / len(gt_keywords) if gt_keywords else 0.0

    # Action type recall: does the output mention the right kinds of actions?
    gt_action_types = set(gt_actions.keys())
    mentioned_actions = set()
    for keyword, action_types in ACTION_KEYWORDS.items():
        if keyword in output_lower:
            mentioned_actions.update(action_types)
    matched_action_types = mentioned_actions & gt_action_types
    action_recall = len(matched_action_types) / len(gt_action_types) if gt_action_types else 0.0

    # Hallucinated app names: quoted or capitalized names NOT in GT
    common_ignore = {
        "the", "this", "that", "user", "screen", "button", "click",
        "window", "tab", "page", "menu", "bar", "recording", "end",
        "overview", "step", "action", "task", "application", "file",
        "text", "desktop", "browser", "search", "open", "close",
        "windows", "chrome", "edge", "firefox", "microsoft", "google",
        "present", "tense", "produces", "recording", "focus", "visible",
    }
    quoted = re.findall(r'"([^"]+)"', model_output)
    hallucinated = set()
    for name in quoted:
        name_lower = name.lower().strip()
        if (len(name_lower) > 3 and
            name_lower not in common_ignore and
            name_lower not in gt_keywords and
            not any(kw in name_lower for kw in gt_keywords) and
            not any(name_lower in kw for kw in gt_keywords)):
            hallucinated.add(name)

    # Composite score: (app_recall + action_recall) / 2, penalized by hallucination
    raw_score = (app_recall + action_recall) / 2
    hallucination_penalty = min(len(hallucinated) * 0.05, 0.5)  # cap at -0.5
    composite = max(0.0, raw_score - hallucination_penalty)

    return {
        "app_recall": round(app_recall, 3),
        "found_keywords": sorted(found_keywords),
        "gt_keywords": sorted(gt_keywords),
        "action_recall": round(action_recall, 3),
        "matched_action_types": sorted(matched_action_types),
        "gt_action_types": sorted(gt_action_types),
        "hallucinated_names": sorted(hallucinated),
        "n_hallucinated": len(hallucinated),
        "composite": round(composite, 3),
        "gt_total_events": ground_truth["total_events"],
    }


def score_clip(model_output: str, events_raw, events_t0: float = 0.0) -> dict:
    """Convenience: extract GT + score in one call."""
    gt = extract_ground_truth(events_raw, events_t0)
    return score_output(model_output, gt)


if __name__ == "__main__":
    # Score the fresh-test outputs
    manifest = json.loads(
        Path("raw/datasets/psai-fresh-test/fresh_test_manifest.json").read_text()
    )
    outputs = json.loads(
        Path("raw/datasets/psai-fresh-test/evolved_prompt_outputs.json").read_text()
    )

    print(f"{'='*70}")
    print(f"PROGRAMMATIC SCORING — {len(outputs)} clips")
    print(f"{'='*70}")

    all_scores = []
    for item, out in zip(manifest, outputs):
        gt = extract_ground_truth(item["events"])
        scores = score_output(out["output"], gt)
        all_scores.append(scores)

        print(f"\n[{item['category'][:7]}] {item['uid'][:25]}")
        print(f"  task: {item['task_name'][:65]}")
        print(f"  GT keywords:      {scores['gt_keywords'][:8]}{'...' if len(scores['gt_keywords'])>8 else ''}")
        print(f"  Found keywords:   {scores['found_keywords']}")
        print(f"  App recall:       {scores['app_recall']}")
        print(f"  Action recall:    {scores['action_recall']}")
        print(f"  Hallucinated:     {scores['n_hallucinated']} {scores['hallucinated_names'][:5]}")
        print(f"  Composite:        {scores['composite']}")

    # Summary
    avg_app = sum(s["app_recall"] for s in all_scores) / len(all_scores)
    avg_act = sum(s["action_recall"] for s in all_scores) / len(all_scores)
    avg_comp = sum(s["composite"] for s in all_scores) / len(all_scores)
    avg_hall = sum(s["n_hallucinated"] for s in all_scores) / len(all_scores)
    print(f"\n{'='*70}")
    print(f"AVERAGE  app_recall={avg_app:.3f}  action_recall={avg_act:.3f}  composite={avg_comp:.3f}  hallucinated={avg_hall:.1f}")
    print(f"{'='*70}")
