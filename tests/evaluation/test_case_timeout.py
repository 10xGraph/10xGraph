"""Per-case deadline enforcement in AgentEvaluator."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import MagicMock

import pytest

from tenxgraph.qa.evaluation import EvalCase, Invocation, MessageContent
from tenxgraph.qa.evaluation.collectors.trajectory_collector import TrajectoryCollector
from tenxgraph.qa.evaluation.config.eval_config import CriteriaConfig, EvalConfig
from tenxgraph.qa.evaluation.config.reporter_config import ReporterConfig
from tenxgraph.qa.evaluation.dataset.eval_set import EvalSet
from tenxgraph.qa.evaluation.evaluator import AgentEvaluator


TIMEOUT = 0.05
SLOW = 0.5


def _config(timeout: float = TIMEOUT) -> EvalConfig:
    """Config with no criteria and no reporters, so only the deadline is exercised."""
    return EvalConfig(
        criteria=CriteriaConfig(),
        timeout=timeout,
        reporter=ReporterConfig(enabled=False),
    )


class _StubGraph:
    """Graph stand-in that sleeps for the eval ids named in ``delays``."""

    def __init__(self, delays: dict[str, float] | None = None) -> None:
        self.delays = delays or {}
        self.calls: list[str] = []
        self._state_graph = MagicMock()

    async def ainvoke(self, state, config=None):
        thread_id = (config or {}).get("thread_id", "")
        self.calls.append(thread_id)
        for eval_id, delay in self.delays.items():
            if thread_id.endswith(eval_id):
                await asyncio.sleep(delay)
                break
        return {}


def _evaluator(graph: _StubGraph, timeout: float = TIMEOUT) -> AgentEvaluator:
    return AgentEvaluator(graph, TrajectoryCollector(), config=_config(timeout))


@pytest.mark.asyncio
async def test_evaluate_case_times_out_a_stalled_graph():
    evaluator = _evaluator(_StubGraph({"c1": SLOW}))

    started = time.perf_counter()
    result = await evaluator.evaluate_case(EvalCase.single_turn("c1", "hello", "hi"))
    elapsed = time.perf_counter() - started

    assert result.passed is False
    assert result.is_error
    assert "timed out" in result.error
    assert elapsed < SLOW


@pytest.mark.asyncio
async def test_evaluate_case_returns_a_result_when_under_the_deadline():
    evaluator = _evaluator(_StubGraph())

    result = await evaluator.evaluate_case(EvalCase.single_turn("c1", "hello", "hi"))

    assert result.passed is True
    assert result.error is None


@pytest.mark.asyncio
async def test_sequential_batch_keeps_evaluating_after_a_timeout():
    graph = _StubGraph({"c2": SLOW})
    evaluator = _evaluator(graph)
    cases = [
        EvalCase.single_turn("c1", "first", "a"),
        EvalCase.single_turn("c2", "stalled", "a"),
        EvalCase.single_turn("c3", "last", "a"),
    ]

    report = await evaluator.evaluate(
        EvalSet(eval_set_id="s", eval_cases=cases),
        parallel=False,
    )

    by_id = {r.eval_id: r for r in report.results}
    assert [r.eval_id for r in report.results] == ["c1", "c2", "c3"]
    assert by_id["c1"].passed is True
    assert by_id["c3"].passed is True
    assert by_id["c2"].is_error
    assert "timed out" in by_id["c2"].error
    assert report.summary.passed_cases == 2
    assert report.summary.error_cases == 1


@pytest.mark.asyncio
async def test_parallel_batch_keeps_evaluating_after_a_timeout():
    graph = _StubGraph({"c2": SLOW})
    evaluator = _evaluator(graph)
    cases = [
        EvalCase.single_turn("c1", "first", "a"),
        EvalCase.single_turn("c2", "stalled", "a"),
        EvalCase.single_turn("c3", "last", "a"),
    ]

    report = await evaluator.evaluate(
        EvalSet(eval_set_id="s", eval_cases=cases),
        parallel=True,
        max_concurrency=2,
    )

    by_id = {r.eval_id: r for r in report.results}
    assert [r.eval_id for r in report.results] == ["c1", "c2", "c3"]
    assert by_id["c1"].passed is True
    assert by_id["c3"].passed is True
    assert by_id["c2"].is_error
    assert "timed out" in by_id["c2"].error


@pytest.mark.asyncio
async def test_deadline_covers_the_whole_conversation():
    """Three turns that each fit inside the deadline but not together time out."""
    per_turn = TIMEOUT * 0.6
    case = EvalCase(
        eval_id="c1",
        conversation=[
            Invocation(user_content=MessageContent.user(f"turn {i}")) for i in range(3)
        ],
    )
    evaluator = _evaluator(_StubGraph({"c1": per_turn}))

    result = await evaluator.evaluate_case(case)

    assert result.is_error
    assert "timed out" in result.error
