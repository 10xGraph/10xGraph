"""EvalConfig timeout, parallel and max_concurrency are honored.

evaluate_file binds the collector.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tenxgraph.qa.evaluation import AgentEvaluator, EvalCase, EvalConfig, EvalSet
from tenxgraph.qa.evaluation.collectors import TrajectoryCollector


def _set(n=1):
    return EvalSet(
        eval_set_id="s",
        eval_cases=[EvalCase.single_turn(f"c{i}", "hi", "hello") for i in range(n)],
    )


@pytest.mark.asyncio
async def test_timeout_fails_a_slow_case():
    graph = MagicMock()

    async def hang(*a, **k):
        await asyncio.sleep(10)

    graph.ainvoke = hang
    config = EvalConfig(timeout=0.05, reporter={"enabled": False})
    report = await AgentEvaluator(graph, TrajectoryCollector(), config).evaluate(_set())
    result = report.results[0]
    assert not result.passed
    assert "timed out" in (result.error or "")


@pytest.mark.asyncio
async def test_config_parallel_and_max_concurrency_are_used():
    config = EvalConfig(parallel=True, max_concurrency=2, reporter={"enabled": False})
    evaluator = AgentEvaluator(MagicMock(), TrajectoryCollector(), config)
    with patch.object(evaluator, "_evaluate_parallel", AsyncMock(return_value=[])) as par:
        await evaluator.evaluate(_set(3))
    assert par.call_args.args[1] == 2


@pytest.mark.asyncio
async def test_evaluate_file_leaves_the_shared_container_alone():
    graph = MagicMock()
    with (
        patch.object(AgentEvaluator, "_load_graph", return_value=graph),
        patch.object(AgentEvaluator, "evaluate", new_callable=AsyncMock),
    ):
        await AgentEvaluator.evaluate_file("x.module", "set.json")
    # Callbacks are scoped to the task that runs a case, not bound into the graph's container,
    # where every parallel case would overwrite the previous one.
    graph._state_graph._container.bind_instance.assert_not_called()
