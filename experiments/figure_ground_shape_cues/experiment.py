"""Run the probe training for a single model."""

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Literal

import pandas as pd
import torch
from baselines import Baseline, iter_baselines, iter_batches
from torch.utils.data import Dataset

from mlvbench.datasets import (
    FigureGroundConvexityDataset,
    FigureGroundParallelismDataset,
    FigureGroundSurroundednessDataset,
    FigureGroundSymmetryDataset,
    PrecomputedMSRA10KDataset,
    TexturizedMSRA10KDataset,
)
from mlvbench.infrastructure import resolve_layers, save_metadata, save_model_info
from mlvbench.models import Model, build_model
from mlvbench.tasks import BinarySegmentationTask
from mlvbench.trainer import ProbeTrainer

LOGGER = logging.getLogger(__name__)


Condition = Literal[
    "natural", "texturized", "surroundedness", "convexity", "symmetry", "parallelism"
]
_DATASETS = {
    "natural": PrecomputedMSRA10KDataset,
    "texturized": TexturizedMSRA10KDataset,
    "surroundedness": FigureGroundSurroundednessDataset,
    "convexity": FigureGroundConvexityDataset,
    "symmetry": FigureGroundSymmetryDataset,
    "parallelism": FigureGroundParallelismDataset,
}


@dataclass
class Config:
    """Experiment configuration."""

    condition: Condition
    model: str
    pretrained: bool = True
    model_seed: int = 0
    layers: str | None = None
    batch_size: int = 256
    effective_batch_size: int = 256
    lr: float | list[float] = 0.001
    weight_decay: float | list[float] = 0.0
    max_steps: int = 2000
    num_workers: int = 0
    val_every_n_steps: int = 200
    early_stopping_patience: int | None = None
    precision: Literal["auto", "float32", "bfloat16"] = "auto"
    save_predictions: int = 8


def warmup(config: Config) -> None:
    """Prepare the model and data for the experiment."""
    model = build_model(
        config.model, pretrained=config.pretrained, seed=config.model_seed
    )

    # We always evaluate on all conditions, so we need to prepare all datasets.
    for dataset_cls in _DATASETS.values():
        dataset_cls.prepare_data(image_size=model.input_size)


def run_model(config: Config, output_path: Path) -> None:
    """Train and evaluate the probe for a single configuration.

    Args:
        config: The configuration to run.
        output_path: The directory that holds all outputs of this job. Probe training
            outputs and the validation results are written to `output_path / "probe"`,
            evaluations on the test sets are save in `output_path / "evaluations" .
    """
    probe_path = output_path / "probe"
    probe_path.mkdir(parents=True, exist_ok=True)
    save_metadata(probe_path, asdict(config))

    model = build_model(
        config.model,
        pretrained=config.pretrained,
        seed=config.model_seed,
        precision=config.precision,
        compile=True,
    )
    save_model_info(output_path, model)

    val_dataset = _build_dataset(config.condition, "val", model)
    trainer = ProbeTrainer(
        train_dataset=_build_dataset(config.condition, "train", model),
        val_dataset=val_dataset,
        task="binary_segmentation",
        probe="linear",
        batch_size=config.batch_size,
        optimizer="adamw",
        lr=config.lr,
        weight_decay=config.weight_decay,
        max_steps=config.max_steps,
        val_every_n_steps=config.val_every_n_steps,
        early_stopping_patience=config.early_stopping_patience,
        effective_batch_size=config.effective_batch_size,
        num_workers=config.num_workers,
    )
    layers = resolve_layers(model.layer_names, config.layers)
    throughput = trainer.fit(model, layers=layers)
    model.save(probe_path / "model.pt")
    with open(probe_path / "throughput.json", "w") as file:
        json.dump(throughput, file)

    LOGGER.info(f"Evaluating '{config.condition}/val' ....")
    trainer.evaluate(model, val_dataset, probe_path, config.save_predictions)

    for condition in _DATASETS.keys():
        for subset in _test_subsets(condition):
            LOGGER.info(f"Evaluating '{condition}/{subset}' ....")
            subset_path = output_path / "evaluations" / f"{condition}_{subset}"
            subset_path.mkdir(parents=True, exist_ok=True)
            trainer.evaluate(
                model,
                _build_dataset(condition, subset, model),
                subset_path,
                config.save_predictions,
            )

    LOGGER.info("Done.")


def run_baselines(config: Config, results_path: Path) -> None:
    """Evaluate all baselines for a single configuration.

    Args:
        config: The configuration to run. All baselines will use the same input size and
            patch size as the specified model.
        results_path: The root directory for results (`<workspace>/results`).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_model(config.model, pretrained=False, seed=config.model_seed)

    for baseline in iter_baselines(model.input_size, model.patch_size):
        # Roughly mirror the naming pattern of timm checkpoints.
        name = f"baseline_{baseline.name}_patch{model.patch_size}_{model.input_size}"
        output_path = results_path / name / config.condition

        if (output_path / "done").exists():
            LOGGER.info(
                "Skipping baseline '%s' (%s): already done", name, config.condition
            )
            continue

        LOGGER.info("Evaluating baseline '%s' (%s) ...", name, config.condition)

        task = BinarySegmentationTask()
        task.configure(baseline)
        baseline.fit(_build_dataset(config.condition, "train", baseline))

        for eval_condition in list(_DATASETS):
            for subset in _test_subsets(eval_condition):
                LOGGER.info("  '%s/%s' ...", eval_condition, subset)
                subset_path = output_path / "evaluations" / f"{eval_condition}_{subset}"
                test_loader = iter_batches(
                    _build_dataset(eval_condition, subset, baseline),
                    batch_size=config.batch_size,
                    device=device,
                )
                _evaluate_baseline_on_subset(
                    baseline, task, test_loader, subset_path, config.save_predictions
                )

        output_path.mkdir(parents=True, exist_ok=True)
        with open(output_path / "done", "w") as file:
            file.write("completed\n")


# TODO Reduce duplicated evaluation code (also in ProbeTrainer). Baselines and models...
#      are different, so the evaluation code is not 100% the same. But it should be
#      possible to substantially reduce duplication.
def _evaluate_baseline_on_subset(
    baseline: Baseline,
    task: BinarySegmentationTask,
    dataloader: Iterable[dict],
    output_path: Path,
    save_predictions: int,
) -> None:
    """Evaluate a baseline on a single subset and write the result files.

    Writes the output in the same format as
    [`ProbeTrainer.evaluate`][mlvbench.trainer.ProbeTrainer.evaluate], but with a
    `baseline` column instead of `layer` and probe metadata.
    """
    evaluator = task.get_evaluator(save_predictions=save_predictions)

    for batch in dataloader:
        target, weight = task.prepare_target(batch)
        prediction = baseline.predict(batch, target)
        evaluator.update(batch, prediction, target, weight)

    summary, results, predictions = evaluator.finalize()

    results["baseline"] = baseline.name

    nested: dict[str, dict] = {}
    for record in predictions:
        key = record["__key__"]
        nested[key] = {k: v for k, v in record.items() if k != "prediction"}
        nested[key]["predictions"] = [
            {"baseline": baseline.name, "prediction": record["prediction"]}
        ]

    output_path.mkdir(parents=True, exist_ok=True)
    results.to_parquet(output_path / "results.parquet")
    pd.DataFrame([{"baseline": baseline.name, **summary}]).to_csv(
        output_path / "summary.csv", index=False
    )
    torch.save(nested, output_path / "predictions.pt")


def _build_dataset(
    condition: Condition,
    subset: str,
    model_or_baseline: Model | Baseline,
) -> Dataset:
    # Constructing a dataset is cheap once the data is prepared.
    return _DATASETS[condition](subset, image_size=model_or_baseline.input_size)


def _test_subsets(condition: Condition) -> list[str]:
    subsets = _DATASETS[condition].subsets()
    return [subset for subset in subsets if subset.startswith("test")]


if __name__ == "__main__":
    import coloredlogs
    import tyro

    coloredlogs.install(fmt="%(asctime)s %(name)s %(levelname)s %(message)s")

    # Extend the config with a default output path for the auto-generated CLI. Calling
    # this script directly is intended for debugging, run manual experiments in a
    # workspace through `launch.py`.
    @dataclass
    class _ExtendedConfig(Config):
        output_path: Path = Path(__file__).parent / "output" / "debug"

    config = tyro.cli(_ExtendedConfig)
    output_path = config.output_path
    config = Config(**{k: v for k, v in asdict(config).items() if k != "output_path"})

    run_model(config, output_path)
