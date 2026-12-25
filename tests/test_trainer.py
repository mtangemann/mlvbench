"""Tests for the probe trainer."""

import math
import os
from types import SimpleNamespace

import pytest
import torch

from mlvbench.models import Features, TokenLayout
from mlvbench.probes import Probe
from mlvbench.trainer import ProbeTrainer, _OnDeviceDataLoader


def _build_trainer(**kwargs) -> ProbeTrainer:
    kwargs = {"probe": "linear", "batch_size": 2, "max_steps": 10, **kwargs}
    return ProbeTrainer(
        train_dataset=None,
        val_dataset=None,
        task="binary_segmentation",
        **kwargs,
    )


def _record_lrs(trainer: ProbeTrainer) -> list[list[float]]:
    """Return the learning rates used at each optimizer step, one list per probe."""
    return [[group["lr"] for group in groups] for groups in _record_groups(trainer)]


def _record_groups(trainer: ProbeTrainer) -> list[list[dict]]:
    """Return the optimizer settings at each optimizer step, one list per probe."""
    model = SimpleNamespace(embed_dim=4, device=torch.device("cpu"))
    layout = TokenLayout(grid_size=(3, 3))
    features = Features({"block.0": torch.randn(2, 9, 4)}, layout)
    target = torch.ones(2, 9, 1)

    groups = []
    for probe in trainer._setup_probes(model, ["block.0"]):
        probe_groups = []
        probe.optimizer.register_step_pre_hook(
            lambda optimizer, args, kwargs, records=probe_groups: records.append(
                dict(optimizer.param_groups[0])
            )
        )
        accumulation_steps = trainer.gradient_accumulation_steps
        for batch_index in range(trainer.max_steps * accumulation_steps):
            step_optimizer = (batch_index + 1) % accumulation_steps == 0
            probe.update(features, target, None, step_optimizer)
        groups.append(probe_groups)
    return groups


def test_lr_is_constant_by_default():
    """Without further options, the learning rate does not change."""
    (lrs,) = _record_lrs(_build_trainer(lr=0.1))
    assert lrs == [0.1] * 10


def test_warmup_with_constant_schedule():
    """The learning rate increases linearly and stays at the base value."""
    (lrs,) = _record_lrs(_build_trainer(lr=0.1, warmup_steps=4))
    assert lrs == pytest.approx([0.025, 0.05, 0.075] + [0.1] * 7)


def test_cosine_schedule():
    """The learning rate follows a half cosine over all training steps."""
    (lrs,) = _record_lrs(_build_trainer(lr=0.1, lr_schedule="cosine"))
    expected = [0.05 * (1 + math.cos(math.pi * step / 10)) for step in range(10)]
    assert lrs == pytest.approx(expected)


def test_cosine_schedule_with_warmup():
    """The cosine decay starts after the warmup and ends at max_steps."""
    trainer = _build_trainer(lr=0.1, lr_schedule="cosine", warmup_steps=2)
    (lrs,) = _record_lrs(trainer)
    decay = [0.05 * (1 + math.cos(math.pi * step / 8)) for step in range(8)]
    assert lrs == pytest.approx([0.05, 0.1] + decay)


def test_schedule_counts_optimizer_steps():
    """Gradient accumulation does not affect the schedule."""
    options = {"lr": 0.1, "lr_schedule": "cosine", "warmup_steps": 2}
    expected = _record_lrs(_build_trainer(**options))
    actual = _record_lrs(_build_trainer(**options, effective_batch_size=6))
    assert actual == expected


def test_schedule_scales_base_lr_of_each_probe():
    """Each probe of a sweep is scheduled relative to its own learning rate."""
    trainer = _build_trainer(lr=[0.1, 0.01], lr_schedule="cosine", warmup_steps=2)
    first, second = _record_lrs(trainer)
    assert first == pytest.approx([10 * lr for lr in second])


def test_onecycle_schedule():
    """The onecycle schedule uses the PyTorch defaults for each base learning rate."""
    trainer = _build_trainer(
        lr=[0.1, 0.01], lr_schedule="onecycle", max_steps=30, betas=(0.9, 0.99)
    )
    for max_lr, groups in zip([0.1, 0.01], _record_groups(trainer), strict=True):
        lrs = [group["lr"] for group in groups]
        assert len(lrs) == 30
        assert lrs[0] == pytest.approx(max_lr / 25)
        assert lrs[8] == pytest.approx(max(lrs)) == pytest.approx(max_lr)
        assert lrs[-1] == pytest.approx(max_lr / 25 / 1e4)

        beta1, beta2 = zip(*[group["betas"] for group in groups], strict=True)
        assert [beta1[0], beta1[8], beta1[-1]] == pytest.approx([0.95, 0.85, 0.95])
        assert set(beta2) == {0.99}


@pytest.mark.parametrize("schedule", ["constant", "cosine", "onecycle"])
@pytest.mark.parametrize("warmup_steps", [2, 5, 9])
def test_warmup_ends_at_same_step_for_all_schedules(schedule, warmup_steps):
    """The base learning rate is first reached at the last warmup step."""
    trainer = _build_trainer(lr=0.1, lr_schedule=schedule, warmup_steps=warmup_steps)
    (lrs,) = _record_lrs(trainer)
    assert lrs[warmup_steps - 1] == pytest.approx(0.1)
    assert all(lr < 0.099 for lr in lrs[: warmup_steps - 1])


def test_onecycle_schedule_without_warmup():
    """Setting warmup_steps to 0 leaves only the decay phase."""
    trainer = _build_trainer(lr=0.1, lr_schedule="onecycle", warmup_steps=0)
    (lrs,) = _record_lrs(trainer)
    assert lrs[0] == pytest.approx(0.1, rel=0.05)
    assert lrs == sorted(lrs, reverse=True)


def test_onecycle_schedule_rejects_single_warmup_step():
    """OneCycleLR does not support a warmup phase with a single step."""
    with pytest.raises(ValueError, match="at least 2 warmup steps"):
        _build_trainer(lr_schedule="onecycle", warmup_steps=1)


@pytest.mark.parametrize("max_steps", [1, 2, 3, 4, 5])
def test_onecycle_schedule_supports_short_training(max_steps):
    """The onecycle schedule works for very short (debug) runs."""
    trainer = _build_trainer(lr_schedule="onecycle", max_steps=max_steps)
    (lrs,) = _record_lrs(trainer)
    assert len(lrs) == max_steps


@pytest.mark.parametrize("warmup_steps", [-1, 10, 11])
def test_invalid_warmup_steps(warmup_steps):
    """The warmup must be shorter than the training."""
    with pytest.raises(ValueError, match="warmup_steps"):
        _build_trainer(warmup_steps=warmup_steps)


def test_unknown_lr_schedule():
    """Unknown schedules are rejected when creating the trainer."""
    with pytest.raises(ValueError, match="schedule"):
        _build_trainer(lr_schedule="unknown")


class _ProbeWithoutBias(Probe):
    """Custom probe that does not accept a `bias` argument."""

    name = "without_bias"

    def __init__(self, layer, input_dim, scale=1.0, metadata=None):
        super().__init__(layer, input_dim, metadata=metadata)
        self.scale = scale
        self.projection = torch.nn.Linear(input_dim, 1, bias=False)

    def forward(self, features):
        return self.scale * self.projection(self.select_features(features))

    def serialize(self):
        raise NotImplementedError


def _setup_probes(**kwargs) -> list[Probe]:
    """Return the probes set up by a trainer with the given options."""
    model = SimpleNamespace(embed_dim=4, device=torch.device("cpu"))
    probes = _build_trainer(**kwargs)._setup_probes(model, ["block.0"])
    return [probe.probe for probe in probes]


def test_linear_probe_uses_scalar_bias_by_default():
    """Without `probe_kwargs`, the defaults of the probe type are used."""
    (probe,) = _setup_probes()
    assert probe.bias_type == "scalar"


def test_probe_kwargs_are_passed_to_probe():
    """The probe can be configured via `probe_kwargs`."""
    (probe,) = _setup_probes(probe_kwargs={"bias": "spatial", "num_patches": 9})
    assert probe.bias_type == "spatial"
    assert probe.bias.shape == (9, 1)


@pytest.mark.parametrize(
    ("probe_kwargs", "scale"), [(None, 1.0), ({"scale": 2.0}, 2.0)]
)
def test_custom_probe_without_bias_argument(probe_kwargs, scale):
    """Custom probes only receive the arguments given by the user."""
    (probe,) = _setup_probes(
        probe="custom",
        probe_types={"custom": _ProbeWithoutBias},
        probe_kwargs=probe_kwargs,
    )
    assert isinstance(probe, _ProbeWithoutBias)
    assert probe.scale == scale


def test_probes_do_not_share_bias_tensor():
    """Each probe trains its own copy of a bias given as tensor."""
    bias = torch.zeros(9, 1)
    first, second = _setup_probes(lr=[0.1, 0.01], probe_kwargs={"bias": bias})
    with torch.no_grad():
        first.bias.add_(1.0)
    assert torch.equal(second.bias, torch.zeros(9, 1))
    assert torch.equal(bias, torch.zeros(9, 1))


def test_probe_seed_determines_initialization():
    """The initial weights are reproducible given the seed."""
    (first,) = _setup_probes(probe_seed=1)
    (second,) = _setup_probes(probe_seed=1)
    (other,) = _setup_probes(probe_seed=2)
    assert torch.equal(first.projection.weight, second.projection.weight)
    assert torch.equal(first.projection.bias, second.projection.bias)
    assert not torch.equal(first.projection.weight, other.projection.weight)


def test_all_probes_have_same_initialization():
    """The initialization does not depend on the other probes that are fitted."""
    first, second = _setup_probes(lr=[0.1, 0.01], probe_seed=0)
    assert torch.equal(first.projection.weight, second.projection.weight)


def test_probe_seed_does_not_affect_global_rng():
    """Setting up probes leaves the global random state untouched."""
    state = torch.get_rng_state()
    _setup_probes(probe_seed=0, data_seed=0)
    assert torch.equal(torch.get_rng_state(), state)


def test_random_probe_seed_is_reported(caplog):
    """Without a seed, the warning allows reproducing the initialization."""
    trainer = _build_trainer(data_seed=0)
    (record,) = caplog.records
    assert record.levelname == "WARNING"
    assert f"probe_seed given, using the randomly chosen seed {trainer.probe_seed}" in (
        record.getMessage()
    )

    model = SimpleNamespace(embed_dim=4, device=torch.device("cpu"))
    (actual,) = trainer._setup_probes(model, ["block.0"])
    (expected,) = _setup_probes(probe_seed=trainer.probe_seed)
    assert torch.equal(actual.probe.projection.weight, expected.projection.weight)


def test_random_data_seed_is_reported(caplog):
    """Without a seed, the warning allows reproducing the data stream."""
    trainer = _build_trainer(probe_seed=0)
    (record,) = caplog.records
    assert record.levelname == "WARNING"
    assert f"data_seed given, using the randomly chosen seed {trainer.data_seed}" in (
        record.getMessage()
    )


@pytest.mark.parametrize("seed", [0, 1])
def test_no_warning_with_explicit_seeds(caplog, seed):
    """Explicit seeds are used as given."""
    trainer = _build_trainer(probe_seed=seed, data_seed=seed)
    assert trainer.probe_seed == trainer.data_seed == seed
    assert not caplog.records


class _ParentProcessDataset(torch.utils.data.Dataset):
    """Return the id of the parent of the process that loads the sample."""

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> dict:
        return {"parent": torch.tensor(os.getppid())}


def test_dataloader_workers_are_children_of_main_process():
    """Otherwise workers keep running when the main process is killed."""
    dataloader = ProbeTrainer._build_dataloader(
        _ParentProcessDataset(), batch_size=1, num_workers=1
    )
    assert [batch["parent"].item() for batch in dataloader] == [os.getpid()] * 2


def test_dataloader_without_workers():
    """Data can be loaded in the main process."""
    dataloader = ProbeTrainer._build_dataloader(_ParentProcessDataset(), batch_size=1)
    assert len(list(dataloader)) == 2


class _RandomDataset(torch.utils.data.Dataset):
    """Return the index of each sample along with a random number."""

    def __len__(self) -> int:
        return 16

    def __getitem__(self, index: int) -> dict:
        return {"index": torch.tensor(index), "noise": torch.rand(())}


def _load_epochs(seed, num_workers=0, epochs=3) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the indices and noise for each epoch, with shape `(epochs, samples)`."""
    dataloader = ProbeTrainer._build_dataloader(
        _RandomDataset(), batch_size=4, shuffle=True, num_workers=num_workers, seed=seed
    )
    batches = [batch for _ in range(epochs) for batch in dataloader]
    return tuple(
        torch.cat([batch[key] for batch in batches]).reshape(epochs, -1)
        for key in ("index", "noise")
    )


def test_data_seed_determines_order():
    """The order is reproducible given the seed, but differs between epochs."""
    first, _ = _load_epochs(seed=0)
    second, _ = _load_epochs(seed=0)
    other, _ = _load_epochs(seed=1)
    assert torch.equal(first, second)
    assert not torch.equal(first, other)
    assert not torch.equal(first[0], first[1])
    assert torch.equal(first.sort(dim=1).values, torch.arange(16).expand(3, -1))


def test_data_order_does_not_depend_on_num_workers():
    """The number of workers can be changed without affecting the order."""
    expected, _ = _load_epochs(seed=0)
    actual, _ = _load_epochs(seed=0, num_workers=2)
    assert torch.equal(actual, expected)


def test_data_seed_determines_augmentations_in_workers():
    """Random operations in the data loading workers are reproducible."""
    _, first = _load_epochs(seed=0, num_workers=2)
    _, second = _load_epochs(seed=0, num_workers=2)
    _, other = _load_epochs(seed=1, num_workers=2)
    assert torch.equal(first, second)
    assert not torch.equal(first, other)


def test_on_device_dataloader_uses_same_order():
    """Precomputed datasets on the GPU are loaded in the same order."""
    class _Dataset(SimpleNamespace):
        def __len__(self) -> int:
            return 16

    dataset = _Dataset(
        buffers={"index": torch.arange(16)},
        feature_buffers={"index": "index"},
        keys=[str(i) for i in range(16)],
    )
    dataloader = _OnDeviceDataLoader(
        dataset,
        device=torch.device("cpu"),
        batch_size=4,
        shuffle=True,
        generator=torch.Generator().manual_seed(0),
    )
    batches = [batch["index"] for _ in range(3) for batch in dataloader]
    expected, _ = _load_epochs(seed=0)
    assert torch.equal(torch.cat(batches).reshape(3, -1), expected)


def test_fit_uses_data_seed(monkeypatch):
    """Only the training data loader is seeded, using the seed of the trainer."""
    calls = []

    def build_dataloader(*args, **kwargs):
        calls.append(kwargs)
        return []

    trainer = _build_trainer(probe_seed=0, data_seed=3)
    monkeypatch.setattr(trainer, "_build_dataloader", build_dataloader)
    model = SimpleNamespace(
        embed_dim=4, device=torch.device("cpu"), eval=lambda: None
    )
    trainer._fit_probes(model, ["block.0"])
    assert [(call["shuffle"], call.get("seed")) for call in calls] == [
        (True, 3),
        (False, None),
    ]
