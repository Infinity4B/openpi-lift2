"""Evaluate LIFT2 policies on a fixed, balanced sample of a LeRobot dataset.

By default, 100 frame-level action chunks are sampled without replacement from each
task. Use ``--sample-manifest`` to reuse exactly the same dataset indices across
models. Reports contain only global chunk MAE, first-action MAE, and six grouped
chunk MAEs. Raw/denormalized action units are always reported; normalized model
units are additionally reported when action normalization is configured.

Example:
    CUDA_VISIBLE_DEVICES=0 uv run scripts/eval_lift2_dataset.py \
        --checkpoint checkpoints/pi05_lift2_df_image/lift2_df_image_full/99999 \
        --samples-per-task 100 \\
        --sample-manifest logs/lift2_eval_samples.json \\
        --latency-warmup 3 \\
        --latency-repeats 20
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import dataclasses
import hashlib
import json
import logging
import pathlib
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import torch

import openpi.models.model as _model
import openpi.policies.policy_config as _policy_config
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.transforms as _transforms

ACTION_DIM = 14
GROUPS = {
    "Left XYZ": slice(0, 3),
    "Left RPY": slice(3, 6),
    "Left Gripper": slice(6, 7),
    "Right XYZ": slice(7, 10),
    "Right RPY": slice(10, 13),
    "Right Gripper": slice(13, 14),
}


class EvalDataset(torch.utils.data.Dataset):
    """Apply training transforms while retaining the action padding mask."""

    def __init__(self, dataset: _data_loader.Dataset, data_config: _config.DataConfig):
        self._dataset = dataset
        self._transform = _transforms.compose(
            [
                *data_config.repack_transforms.inputs,
                *data_config.data_transforms.inputs,
                _transforms.Normalize(data_config.norm_stats, use_quantiles=data_config.use_quantile_norm),
                *data_config.model_transforms.inputs,
            ]
        )

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self._dataset[index]
        action_is_pad = np.asarray(sample.pop("action_is_pad"), dtype=bool)
        transformed = self._transform(sample)
        return {
            "model": transformed,
            "action_is_pad": action_is_pad,
            "episode_index": int(np.asarray(sample["episode_index"]).item()),
            "task_index": int(np.asarray(sample["task_index"]).item()),
        }


def collate_eval(items: list[dict[str, Any]]) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    models = [item["model"] for item in items]
    return (
        jax.tree.map(
            lambda *values: np.stack([np.asarray(value) for value in values], axis=0),
            *models,
        ),
        np.stack([item["action_is_pad"] for item in items], axis=0),
        np.asarray([item["episode_index"] for item in items], dtype=np.int64),
        np.asarray([item["task_index"] for item in items], dtype=np.int64),
    )


@dataclasses.dataclass
class MaeAccumulator:
    """Accumulate pooled MAE with one shared valid-action mask."""

    sum_abs: float = 0.0
    valid_elements: int = 0
    valid_action_steps: int = 0
    group_sum_abs: dict[str, float] = dataclasses.field(default_factory=lambda: dict.fromkeys(GROUPS, 0.0))
    group_valid_elements: dict[str, int] = dataclasses.field(default_factory=lambda: dict.fromkeys(GROUPS, 0))

    def update(self, error: np.ndarray, valid: np.ndarray) -> None:
        error = np.asarray(error, dtype=np.float64)
        valid = np.asarray(valid, dtype=bool)
        if error.shape[:-1] != valid.shape or error.shape[-1] < ACTION_DIM:
            raise ValueError(f"Incompatible error/mask shapes: {error.shape} and {valid.shape}")

        selected = np.abs(error[..., :ACTION_DIM])[valid]
        if selected.size == 0:
            return
        self.sum_abs += float(selected.sum())
        self.valid_elements += int(selected.size)
        self.valid_action_steps += int(valid.sum())
        for name, indices in GROUPS.items():
            values = selected[:, indices]
            self.group_sum_abs[name] += float(values.sum())
            self.group_valid_elements[name] += int(values.size)

    def global_mae(self) -> float:
        if self.valid_elements == 0:
            raise ValueError("No valid action elements were accumulated")
        return self.sum_abs / self.valid_elements

    def grouped_mae(self) -> dict[str, float]:
        return {name: self.group_sum_abs[name] / self.group_valid_elements[name] for name in GROUPS}


def _metrics_summary(full_chunk: MaeAccumulator, first_action: MaeAccumulator) -> dict[str, Any]:
    return {
        "aggregation": "pooled mean over valid elements (sum(abs(error)) / valid element count)",
        "global_mae": full_chunk.global_mae(),
        "first_action_mae": first_action.global_mae(),
        "grouped_mae": full_chunk.grouped_mae(),
        "valid_action_steps": full_chunk.valid_action_steps,
        "first_actions": first_action.valid_action_steps,
    }


def _make_observation(model_batch: Mapping[str, Any]) -> _model.Observation:
    observation = _model.Observation.from_dict({key: value for key, value in model_batch.items() if key != "actions"})
    return jax.tree.map(jnp.asarray, observation)


def _slice_batch(model_batch: Mapping[str, Any], count: int) -> dict[str, Any]:
    return jax.tree.map(lambda value: np.asarray(value)[:count], model_batch)


def _denormalize_actions(
    actions: np.ndarray,
    norm_stats: Mapping[str, _transforms.NormStats] | None,
    *,
    use_quantiles: bool,
) -> np.ndarray:
    actions = np.asarray(actions)[..., :ACTION_DIM]
    if norm_stats is None or "actions" not in norm_stats:
        return actions

    stats = norm_stats["actions"]
    if use_quantiles:
        if stats.q01 is None or stats.q99 is None:
            raise ValueError("Action quantile normalization requires q01 and q99 statistics")
        q01 = np.asarray(stats.q01)[..., :ACTION_DIM]
        q99 = np.asarray(stats.q99)[..., :ACTION_DIM]
        return (actions + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01

    mean = np.asarray(stats.mean)[..., :ACTION_DIM]
    std = np.asarray(stats.std)[..., :ACTION_DIM]
    return actions * (std + 1e-6) + mean


def _unwrap_lerobot_dataset(dataset: Any) -> Any:
    """Unwrap local transform wrappers to reach the LeRobot dataset metadata."""
    while not hasattr(dataset, "hf_dataset") and hasattr(dataset, "_dataset"):
        dataset = dataset._dataset  # noqa: SLF001
    if not hasattr(dataset, "hf_dataset") or not hasattr(dataset, "meta"):
        raise TypeError("Per-task sampling requires a map-style LeRobot dataset")
    return dataset


def _dataset_task_metadata(raw_dataset: _data_loader.Dataset) -> tuple[np.ndarray, dict[int, str]]:
    lerobot_dataset = _unwrap_lerobot_dataset(raw_dataset)
    task_indices = np.asarray(lerobot_dataset.hf_dataset["task_index"], dtype=np.int64)
    task_names = {int(index): str(name) for index, name in lerobot_dataset.meta.tasks.items()}
    if task_indices.ndim != 1 or len(task_indices) != len(raw_dataset):
        raise ValueError(
            f"Expected one task_index per dataset sample, got {task_indices.shape} for {len(raw_dataset)} samples"
        )
    return task_indices, task_names


def _sample_indices_per_task(task_indices: np.ndarray, samples_per_task: int, seed: int) -> dict[int, list[int]]:
    rng = np.random.default_rng(seed)
    selected = {}
    for task_index in np.unique(task_indices):
        candidates = np.flatnonzero(task_indices == task_index)
        if len(candidates) < samples_per_task:
            raise ValueError(
                f"Task {int(task_index)} has {len(candidates)} samples, fewer than --samples-per-task={samples_per_task}"
            )
        indices = rng.choice(candidates, size=samples_per_task, replace=False)
        selected[int(task_index)] = sorted(int(index) for index in indices)
    return selected


def _selection_checksum(indices_by_task: Mapping[int, list[int]]) -> str:
    flat_indices = [index for task_index in sorted(indices_by_task) for index in indices_by_task[task_index]]
    payload = json.dumps(flat_indices, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _load_or_create_sample_manifest(
    path: pathlib.Path | None,
    *,
    dataset: str,
    dataset_size: int,
    task_indices: np.ndarray,
    task_names: Mapping[int, str],
    samples_per_task: int,
    seed: int,
) -> tuple[dict[int, list[int]], dict[str, Any]]:
    if path is not None and path.exists():
        manifest = json.loads(path.read_text())
        if manifest.get("dataset") != dataset or manifest.get("dataset_size") != dataset_size:
            raise ValueError(f"Sample manifest {path} does not match dataset {dataset!r} with size {dataset_size}")
        if manifest.get("samples_per_task") != samples_per_task:
            raise ValueError(
                f"Sample manifest uses samples_per_task={manifest.get('samples_per_task')}, expected {samples_per_task}"
            )
        indices_by_task = {
            int(task_index): [int(index) for index in indices]
            for task_index, indices in manifest["indices_by_task"].items()
        }
    else:
        indices_by_task = _sample_indices_per_task(task_indices, samples_per_task, seed)
        manifest = {
            "dataset": dataset,
            "dataset_size": dataset_size,
            "samples_per_task": samples_per_task,
            "seed": seed,
            "task_names": {str(index): task_names.get(index, f"task_{index}") for index in sorted(indices_by_task)},
            "indices_by_task": {str(index): indices_by_task[index] for index in sorted(indices_by_task)},
        }

    expected_tasks = {int(index) for index in np.unique(task_indices)}
    if set(indices_by_task) != expected_tasks:
        raise ValueError(
            f"Sample manifest tasks {sorted(indices_by_task)} do not match dataset tasks {sorted(expected_tasks)}"
        )
    for task_index, indices in indices_by_task.items():
        if len(indices) != samples_per_task or len(set(indices)) != samples_per_task:
            raise ValueError(f"Task {task_index} must contain {samples_per_task} unique sample indices")
        invalid = [
            index for index in indices if index < 0 or index >= dataset_size or task_indices[index] != task_index
        ]
        if invalid:
            raise ValueError(f"Sample manifest has invalid indices for task {task_index}: {invalid[:5]}")

    manifest["selection_sha256"] = _selection_checksum(indices_by_task)
    if path is not None and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        logging.info("Saved sample manifest to %s", path)
    return indices_by_task, manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="pi05_lift2_df_image")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/pi05_lift2_df_image/lift2_df_image_full/99999",
    )
    parser.add_argument("--dataset", default="lerobot_lift2_df_image")
    parser.add_argument("--samples-per-task", type=int, default=100)
    parser.add_argument(
        "--sample-manifest",
        type=pathlib.Path,
        default=None,
        help="Optional JSON path used to save/reuse the exact per-task sample indices",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--latency-warmup", type=int, default=3)
    parser.add_argument("--latency-repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=pathlib.Path, default=None)
    return parser.parse_args()


def _prepare_model_observation(policy: Any, model_batch: Mapping[str, Any]) -> Any:
    inputs = {key: value for key, value in model_batch.items() if key != "actions"}
    if policy._is_pytorch_model:  # noqa: SLF001
        device = policy._pytorch_device  # noqa: SLF001
        torch_inputs = jax.tree.map(lambda value: torch.from_numpy(np.asarray(value)).to(device), inputs)
        return _model.Observation.from_dict(torch_inputs)
    return _make_observation(model_batch)


def _run_model_sampler(policy: Any, rng: jax.Array, observation: Any, *, num_steps: int) -> Any:
    if policy._is_pytorch_model:  # noqa: SLF001
        device = policy._pytorch_device  # noqa: SLF001
        prediction = policy._sample_actions(device, observation, num_steps=num_steps)  # noqa: SLF001
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        return prediction

    prediction = policy._sample_actions(rng, observation, num_steps=num_steps)  # noqa: SLF001
    return jax.block_until_ready(prediction)


def _sample_actions(
    policy: Any,
    rng: jax.Array,
    model_batch: Mapping[str, Any],
    *,
    num_steps: int,
) -> np.ndarray:
    """Run the policy's model-space sampler for either a JAX or PyTorch checkpoint."""
    observation = _prepare_model_observation(policy, model_batch)
    prediction = _run_model_sampler(policy, rng, observation, num_steps=num_steps)
    if policy._is_pytorch_model:  # noqa: SLF001
        return np.asarray(prediction.detach().cpu())
    return np.asarray(prediction)


def _latency_summary(
    latency_ms: list[float],
    *,
    warmup_runs: int,
    batch_size: int,
    num_steps: int,
    device: str,
) -> dict[str, Any]:
    if not latency_ms:
        raise ValueError("No latency measurements were collected")
    values = np.asarray(latency_ms, dtype=np.float64)
    return {
        "scope": "model sampler only; model inputs prepared once; device synchronization included",
        "device": device,
        "batch_size": batch_size,
        "diffusion_steps": num_steps,
        "warmup_runs": warmup_runs,
        "timed_runs": len(values),
        "unit": "ms",
        "mean_ms": float(values.mean()),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
        "std_ms": float(values.std()),
        "samples_per_second": float(batch_size * 1000.0 / values.mean()),
    }


def _measure_inference_latency(
    policy: Any,
    model_batch: Mapping[str, Any],
    rng: jax.Array,
    *,
    warmup_runs: int,
    timed_runs: int,
    num_steps: int,
) -> dict[str, Any]:
    observation = _prepare_model_observation(policy, _slice_batch(model_batch, 1))
    for _ in range(warmup_runs):
        rng, call_rng = jax.random.split(rng)
        _run_model_sampler(policy, call_rng, observation, num_steps=num_steps)

    latency_ms = []
    for _ in range(timed_runs):
        rng, call_rng = jax.random.split(rng)
        start = time.perf_counter()
        _run_model_sampler(policy, call_rng, observation, num_steps=num_steps)
        latency_ms.append((time.perf_counter() - start) * 1000.0)

    device = (
        str(policy._pytorch_device)  # noqa: SLF001
        if policy._is_pytorch_model  # noqa: SLF001
        else f"jax/{jax.default_backend()}"
    )
    return _latency_summary(
        latency_ms,
        warmup_runs=warmup_runs,
        batch_size=1,
        num_steps=num_steps,
        device=device,
    )


def main() -> None:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    if args.samples_per_task < 1:
        raise ValueError("--samples-per-task must be positive")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")
    if args.num_steps < 1:
        raise ValueError("--num-steps must be positive")
    if args.latency_warmup < 0:
        raise ValueError("--latency-warmup must be non-negative")
    if args.latency_repeats < 1:
        raise ValueError("--latency-repeats must be positive")

    checkpoint = pathlib.Path(args.checkpoint).resolve()
    base_config = _config.get_config(args.config)
    config = dataclasses.replace(base_config, batch_size=args.batch_size, num_workers=args.num_workers)
    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.asset_id is None:
        raise ValueError("The data config must define an asset id")
    norm_stats = _checkpoints.load_norm_stats(str(checkpoint / "assets"), data_config.asset_id)
    data_config = dataclasses.replace(data_config, norm_stats=norm_stats)

    logging.info("Loading policy from %s", checkpoint)
    policy = _policy_config.create_trained_policy(
        config,
        checkpoint,
        default_prompt=None,
        norm_stats=norm_stats,
    )

    logging.info("Creating dataset %s", args.dataset)
    dataset_config = dataclasses.replace(data_config, repo_id=args.dataset)
    raw_dataset = _data_loader.create_torch_dataset(dataset_config, config.model.action_horizon, config.model)
    task_indices, task_names = _dataset_task_metadata(raw_dataset)
    indices_by_task, manifest = _load_or_create_sample_manifest(
        args.sample_manifest,
        dataset=args.dataset,
        dataset_size=len(raw_dataset),
        task_indices=task_indices,
        task_names=task_names,
        samples_per_task=args.samples_per_task,
        seed=args.seed,
    )
    selected_indices = [index for task_index in sorted(indices_by_task) for index in indices_by_task[task_index]]
    eval_dataset = EvalDataset(raw_dataset, dataset_config)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(eval_dataset, selected_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        multiprocessing_context="spawn" if args.num_workers > 0 else None,
        collate_fn=collate_eval,
        drop_last=False,
    )

    logging.info(
        "Evaluating %d tasks x %d samples = %d chunks; horizon=%d, batch=%d",
        len(indices_by_task),
        args.samples_per_task,
        len(selected_indices),
        config.model.action_horizon,
        args.batch_size,
    )

    latency_model_batch = None
    raw_full = MaeAccumulator()
    raw_first = MaeAccumulator()
    normalized_full = MaeAccumulator()
    normalized_first = MaeAccumulator()
    raw_by_task = {task_index: (MaeAccumulator(), MaeAccumulator()) for task_index in indices_by_task}
    normalized_by_task = {task_index: (MaeAccumulator(), MaeAccumulator()) for task_index in indices_by_task}
    has_action_normalization = norm_stats is not None and "actions" in norm_stats
    rng = jax.random.key(args.seed)
    processed_samples = 0

    for model_batch, action_is_pad, _episode_indices, batch_task_indices in loader:
        if latency_model_batch is None:
            latency_model_batch = model_batch
        rng, sample_rng = jax.random.split(rng)
        predictions_normalized = _sample_actions(
            policy,
            sample_rng,
            model_batch,
            num_steps=args.num_steps,
        )[..., :ACTION_DIM]
        targets_normalized = np.asarray(model_batch["actions"])[..., :ACTION_DIM]
        valid = ~np.asarray(action_is_pad, dtype=bool)
        if predictions_normalized.shape != targets_normalized.shape:
            raise ValueError(
                f"Prediction and target chunk shapes differ: {predictions_normalized.shape} vs {targets_normalized.shape}"
            )
        if valid.shape != targets_normalized.shape[:-1]:
            raise ValueError(f"Padding mask shape {valid.shape} does not match chunks {targets_normalized.shape}")

        predictions_raw = _denormalize_actions(
            predictions_normalized,
            norm_stats,
            use_quantiles=dataset_config.use_quantile_norm,
        )
        targets_raw = _denormalize_actions(
            targets_normalized,
            norm_stats,
            use_quantiles=dataset_config.use_quantile_norm,
        )
        raw_error = predictions_raw - targets_raw
        normalized_error = predictions_normalized - targets_normalized

        raw_full.update(raw_error, valid)
        raw_first.update(raw_error[:, 0], valid[:, 0])
        if has_action_normalization:
            normalized_full.update(normalized_error, valid)
            normalized_first.update(normalized_error[:, 0], valid[:, 0])

        for task_index in np.unique(batch_task_indices):
            task_mask = batch_task_indices == task_index
            task_raw_full, task_raw_first = raw_by_task[int(task_index)]
            task_raw_full.update(raw_error[task_mask], valid[task_mask])
            task_raw_first.update(raw_error[task_mask, 0], valid[task_mask, 0])
            if has_action_normalization:
                task_norm_full, task_norm_first = normalized_by_task[int(task_index)]
                task_norm_full.update(normalized_error[task_mask], valid[task_mask])
                task_norm_first.update(normalized_error[task_mask, 0], valid[task_mask, 0])

        processed_samples += len(batch_task_indices)
        logging.info("progress: %d/%d chunks", processed_samples, len(selected_indices))

    if latency_model_batch is None:
        raise RuntimeError("No evaluation samples were loaded")
    logging.info("Measuring batch-1 model inference latency")
    latency = _measure_inference_latency(
        policy,
        latency_model_batch,
        rng,
        warmup_runs=args.latency_warmup,
        timed_runs=args.latency_repeats,
        num_steps=args.num_steps,
    )

    raw_metrics = {
        "units": "denormalized/raw dataset action units (XYZ meters, RPY radians, gripper dataset units)",
        "overall": _metrics_summary(raw_full, raw_first),
        "by_task": {
            str(task_index): {
                "task": task_names.get(task_index, f"task_{task_index}"),
                "samples": len(indices_by_task[task_index]),
                "metrics": _metrics_summary(*raw_by_task[task_index]),
            }
            for task_index in sorted(raw_by_task)
        },
    }
    result: dict[str, Any] = {
        "config": args.config,
        "checkpoint": str(checkpoint),
        "dataset": args.dataset,
        "dataset_samples": len(raw_dataset),
        "evaluated_samples": processed_samples,
        "samples_per_task": args.samples_per_task,
        "task_count": len(indices_by_task),
        "action_horizon": config.model.action_horizon,
        "diffusion_steps": args.num_steps,
        "inference_latency_model_only": latency,
        "sample_selection": {
            "seed": manifest["seed"],
            "selection_sha256": manifest["selection_sha256"],
            "manifest_path": str(args.sample_manifest) if args.sample_manifest is not None else None,
            "indices_by_task": manifest["indices_by_task"],
        },
        "metrics_raw_action_units": raw_metrics,
    }
    if has_action_normalization:
        result["metrics_normalized_model_units"] = {
            "units": "normalized model action units (reference only)",
            "overall": _metrics_summary(normalized_full, normalized_first),
            "by_task": {
                str(task_index): {
                    "task": task_names.get(task_index, f"task_{task_index}"),
                    "samples": len(indices_by_task[task_index]),
                    "metrics": _metrics_summary(*normalized_by_task[task_index]),
                }
                for task_index in sorted(normalized_by_task)
            },
        }

    output = args.output or pathlib.Path("logs") / "lift2_balanced_dataset_eval.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    logging.info("Saved evaluation result to %s", output)


if __name__ == "__main__":
    main()
