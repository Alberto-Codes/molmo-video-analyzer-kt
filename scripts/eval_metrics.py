"""DeepEval custom metrics wrapping the programmatic scorer.

Provides two metrics:
  - ComputerUseCompositeMetric: the full composite (app_recall + action_recall - hallucination penalty)
  - AppRecallMetric: app keyword recall only

Usage in tests:
    from scripts.eval_metrics import ComputerUseCompositeMetric
    metric = ComputerUseCompositeMetric(events_json="[...]")
    test_case = LLMTestCase(input="Describe...", actual_output="The user...")
    metric.measure(test_case)
    print(metric.score, metric.reason)

Usage in deepeval CLI:
    deepeval test run scripts/test_computer_use.py
"""
from __future__ import annotations

import json
from typing import Any

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase

from scripts.programmatic_scorer import extract_ground_truth, score_output


class ComputerUseCompositeMetric(BaseMetric):
    """Deterministic composite scorer for computer-use video descriptions.

    Measures app_recall (from GT events), action_recall, and hallucination
    count. Composite = (app_recall + action_recall) / 2 - hallucination_penalty.
    """

    def __init__(self, events_json: str, threshold: float = 0.3):
        self.events_json = events_json
        self.threshold = threshold

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        gt = extract_ground_truth(self.events_json)
        scores = score_output(test_case.actual_output, gt)

        self.score = scores["composite"]
        self.reason = (
            f"app_recall={scores['app_recall']:.3f} "
            f"action_recall={scores['action_recall']:.3f} "
            f"hallucinated={scores['n_hallucinated']} "
            f"found_keywords={scores['found_keywords'][:5]}"
        )
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return self.success

    @property
    def __name__(self):
        return "ComputerUseComposite"


class AppRecallMetric(BaseMetric):
    """App/website keyword recall against ground-truth events."""

    def __init__(self, events_json: str, threshold: float = 0.3):
        self.events_json = events_json
        self.threshold = threshold

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        gt = extract_ground_truth(self.events_json)
        scores = score_output(test_case.actual_output, gt)

        self.score = scores["app_recall"]
        self.reason = f"found={scores['found_keywords'][:6]} gt={scores['gt_keywords'][:6]}"
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return self.success

    @property
    def __name__(self):
        return "AppRecall"


class HallucinationCountMetric(BaseMetric):
    """Count of hallucinated app/entity names. Lower is better."""

    def __init__(self, events_json: str, threshold: float = 3.0):
        self.events_json = events_json
        self.threshold = threshold  # max acceptable hallucinations

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        gt = extract_ground_truth(self.events_json)
        scores = score_output(test_case.actual_output, gt)

        self.score = float(scores["n_hallucinated"])
        self.reason = f"hallucinated_names={scores['hallucinated_names'][:5]}"
        self.success = self.score <= self.threshold
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return self.success

    @property
    def __name__(self):
        return "HallucinationCount"
