# ruff: noqa: SLF001

import numpy as np

from openpi.shared.normalize import NormStats
from scripts import eval_lift2_dataset as evaluator


def test_mae_uses_pooled_valid_elements_for_all_metrics():
    error = np.ones((2, 2, evaluator.ACTION_DIM), dtype=np.float32)
    error[0, 1] = 100.0
    valid = np.array([[True, False], [True, True]])

    full_chunk = evaluator.MaeAccumulator()
    first_action = evaluator.MaeAccumulator()
    full_chunk.update(error, valid)
    first_action.update(error[:, 0], valid[:, 0])

    metrics = evaluator._metrics_summary(full_chunk, first_action)
    assert metrics["global_mae"] == 1.0
    assert metrics["first_action_mae"] == 1.0
    assert metrics["grouped_mae"] == dict.fromkeys(evaluator.GROUPS, 1.0)
    assert metrics["valid_action_steps"] == 3
    assert metrics["first_actions"] == 2


def test_denormalize_actions_supports_zscore_and_quantile_stats():
    actions = np.array([[[0.0, 1.0] + [0.0] * 12]], dtype=np.float32)
    stats = NormStats(
        mean=np.arange(evaluator.ACTION_DIM, dtype=np.float32),
        std=np.full(evaluator.ACTION_DIM, 2.0, dtype=np.float32),
        q01=np.zeros(evaluator.ACTION_DIM, dtype=np.float32),
        q99=np.full(evaluator.ACTION_DIM, 10.0, dtype=np.float32),
    )

    zscore = evaluator._denormalize_actions(actions, {"actions": stats}, use_quantiles=False)
    quantile = evaluator._denormalize_actions(actions, {"actions": stats}, use_quantiles=True)

    np.testing.assert_allclose(zscore[0, 0, :2], [0.0, 3.000001], rtol=1e-6)
    np.testing.assert_allclose(quantile[0, 0, :2], [5.0000005, 10.000001], rtol=1e-6)


def test_per_task_sampling_is_balanced_deterministic_and_without_replacement():
    task_indices = np.repeat(np.arange(4), 10)

    first = evaluator._sample_indices_per_task(task_indices, samples_per_task=5, seed=7)
    second = evaluator._sample_indices_per_task(task_indices, samples_per_task=5, seed=7)

    assert first == second
    assert set(first) == {0, 1, 2, 3}
    for task_index, indices in first.items():
        assert len(indices) == len(set(indices)) == 5
        assert np.all(task_indices[indices] == task_index)
