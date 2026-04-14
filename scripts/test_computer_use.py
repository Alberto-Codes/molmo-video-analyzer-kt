"""DeepEval test suite for computer-use VLM evaluation.

Run with: deepeval test run scripts/test_computer_use.py
Or:       pytest scripts/test_computer_use.py -v

Tests the saved outputs from each model/pipeline against the programmatic
scorer. No inference needed — uses cached outputs from previous experiments.

To add a new model's outputs:
  1. Save outputs as JSON: [{"uid": ..., "task_name": ..., "output": ...}, ...]
  2. Add a fixture that loads them
  3. Add test functions that evaluate each clip
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_metrics import (
    AppRecallMetric,
    ComputerUseCompositeMetric,
    HallucinationCountMetric,
)

FRESH_TEST = Path(__file__).resolve().parents[1] / "raw/datasets/psai-fresh-test"
MANIFEST = json.loads((FRESH_TEST / "fresh_test_manifest.json").read_text())


def _load_outputs(filename: str) -> list[dict]:
    path = FRESH_TEST / filename
    if not path.exists():
        pytest.skip(f"{filename} not found")
    return json.loads(path.read_text())


def _make_test_cases(outputs_file: str) -> list[tuple[dict, dict, str]]:
    """Returns list of (manifest_item, output_item, label) tuples."""
    outputs = _load_outputs(outputs_file)
    cases = []
    for item, out in zip(MANIFEST, outputs):
        label = f"{item['category'][:7]}_{item['uid'][:15]}"
        cases.append((item, out, label))
    return cases


# ---- Molmo 2-4B best config (t=0, app_focused + 15-step) ----

@pytest.mark.parametrize(
    "item,output,label",
    _make_test_cases("best_config_outputs.json"),
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_molmo2_4b_composite(item, output, label):
    metric = ComputerUseCompositeMetric(
        events_json=item["events"], threshold=0.2
    )
    test_case = LLMTestCase(
        input=f"Describe: {item['task_name'][:60]}",
        actual_output=output["output"],
    )
    assert_test(test_case, [metric])


# ---- Gemma 4 best config (t=0.7, app_focused) ----

@pytest.mark.parametrize(
    "item,output,label",
    _make_test_cases("gemma4_best_outputs.json"),
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_gemma4_composite(item, output, label):
    metric = ComputerUseCompositeMetric(
        events_json=item["events"], threshold=0.2
    )
    test_case = LLMTestCase(
        input=f"Describe: {item['task_name'][:60]}",
        actual_output=output["output"],
    )
    assert_test(test_case, [metric])


# ---- Summary test: average composite across all clips ----

def test_molmo2_average_composite():
    outputs = _load_outputs("best_config_outputs.json")
    from scripts.programmatic_scorer import extract_ground_truth, score_output

    composites = []
    for item, out in zip(MANIFEST, outputs):
        gt = extract_ground_truth(item["events"])
        sc = score_output(out["output"], gt)
        composites.append(sc["composite"])

    avg = sum(composites) / len(composites)
    assert avg >= 0.15, f"Molmo 2-4B average composite {avg:.3f} below threshold 0.15"


def test_gemma4_average_composite():
    outputs = _load_outputs("gemma4_best_outputs.json")
    from scripts.programmatic_scorer import extract_ground_truth, score_output

    composites = []
    for item, out in zip(MANIFEST, outputs):
        gt = extract_ground_truth(item["events"])
        sc = score_output(out["output"], gt)
        composites.append(sc["composite"])

    avg = sum(composites) / len(composites)
    assert avg >= 0.20, f"Gemma 4 average composite {avg:.3f} below threshold 0.20"
