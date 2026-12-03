"""Unit tests of gates/training/optimizers.py (CPU, seconds): the Muon optimizer, the division of
a model's parameters between Muon and AdamW, and the learning-rate schedule."""

import copy
import math

import numpy as np
import pytest
import torch

from gates.training.optimizers import (
    Muon, OptimizerSet, build_optimizers, lr_factor, orthogonalise, resolve_optimizer_settings,
    split_parameters_for_muon,
)


def _mlp(seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.ReLU(), torch.nn.Linear(16, 16), torch.nn.ReLU(),
                               torch.nn.LayerNorm(16), torch.nn.Linear(16, 2))


@pytest.mark.parametrize("shape", [(16, 128), (64, 16), (8, 288)])
def test_orthogonalise_keeps_singular_vectors_and_sets_singular_values_near_one(shape):
    torch.manual_seed(1)
    g = torch.randn(shape, dtype=torch.float64) * 37.0
    o = orthogonalise(g)
    assert o.shape == g.shape
    values = torch.linalg.svdvals(o)
    # five quintic iterations do not converge to exactly 1 (measured: 0.68 to 1.14 for such matrices)
    assert 0.6 < float(values.min()) and float(values.max()) < 1.2
    # same singular vectors: U^T O V is diagonal and positive
    u, _, vh = torch.linalg.svd(g, full_matrices=False)
    core = u.T @ o @ vh.T
    assert torch.allclose(core, torch.diag(torch.diagonal(core)), atol=1e-8)
    assert (torch.diagonal(core) > 0).all()
    # the size of the gradient does not matter (as long as its norm is far above eps = 1e-7)
    assert torch.allclose(orthogonalise(g * 1e3), o, atol=1e-8)


def test_orthogonalise_raises_small_singular_values_only_part_of_the_way():
    """A nearly rank-one matrix: the small singular values grow a lot but do not reach 1."""
    torch.manual_seed(7)
    g = torch.outer(torch.randn(16, dtype=torch.float64), torch.randn(128, dtype=torch.float64))
    g = g + 1e-3 * torch.randn(16, 128, dtype=torch.float64)
    before = torch.linalg.svdvals(g / g.norm())
    after = torch.linalg.svdvals(orthogonalise(g))
    assert 0.6 < float(after[0]) < 1.2
    assert float(after[1:].max()) < 0.5                          # not orthogonal after five steps
    assert float((after[1:] / before[1:]).min()) > 50.0          # but far closer to it than the input


def test_orthogonalise_of_a_stack_is_the_stack_of_the_results():
    torch.manual_seed(2)
    stack = torch.randn(5, 16, 48)
    together = orthogonalise(stack)
    for k in range(5):
        assert torch.allclose(together[k], orthogonalise(stack[k]), atol=1e-6)
    with pytest.raises(ValueError):
        orthogonalise(torch.randn(7))


@pytest.mark.parametrize("shape", [(16, 48), (64, 16), (8, 4, 3, 3)])
def test_first_muon_step_is_the_orthogonalised_gradient(shape):
    torch.manual_seed(3)
    weight = torch.nn.Parameter(torch.randn(shape))
    before = weight.detach().clone()
    weight.grad = torch.randn(shape)
    lr = 0.05
    Muon([weight], lr=lr).step()
    rows, cols = shape[0], int(np.prod(shape[1:]))
    # first step: the Nesterov update is a multiple of the gradient, and the scale drops out
    expected = orthogonalise(weight.grad.reshape(rows, cols)).reshape(shape) * lr * max(1.0, rows / cols) ** 0.5
    assert torch.allclose(before - weight.detach(), expected, atol=1e-6)


def test_muon_momentum_weight_decay_and_missing_gradients():
    torch.manual_seed(4)
    a = torch.nn.Parameter(torch.randn(8, 8))
    b = torch.nn.Parameter(torch.randn(8, 8))
    b_before = b.detach().clone()
    optimizer = Muon([a, b], lr=0.1, momentum=0.9, nesterov=False, weight_decay=0.5)
    g1, g2 = torch.randn(8, 8), torch.randn(8, 8)
    start = a.detach().clone()
    a.grad = g1.clone()
    optimizer.step()
    after_one = start * (1 - 0.1 * 0.5) - 0.1 * orthogonalise(0.1 * g1)
    assert torch.allclose(a.detach(), after_one, atol=1e-6)
    a.grad = g2.clone()
    optimizer.step()
    buffer = 0.9 * (0.1 * g1) + 0.1 * g2
    assert torch.allclose(a.detach(), after_one * (1 - 0.1 * 0.5) - 0.1 * orthogonalise(buffer), atol=1e-6)
    assert torch.equal(b.detach(), b_before)        # no gradient: not touched, not decayed
    with pytest.raises(ValueError, match="weight matrices"):
        Muon([torch.nn.Parameter(torch.zeros(4))])


def test_muon_with_adamw_fits_a_small_regression():
    model = _mlp()
    parameters = {"learning_rate": 1e-2, "optimizer": {"name": "muon", "muon_lr": 0.03},
                  "lr_schedule": {"name": "cosine", "warmup_epochs": 1}}
    optimizer = build_optimizers(parameters, model, steps_per_epoch=10, n_epochs=20,
                                 muon_adamw_parameters=[r"0\.weight", r"5\.weight"])
    assert set(optimizer.optimizers) == {"muon", "adamw"}
    assert optimizer.parameter_names["muon"] == ["2.weight"]
    torch.manual_seed(5)
    x = torch.randn(256, 6)
    y = torch.stack([x[:, 0] * x[:, 1], torch.sin(x[:, 2])], dim=1)
    first = None
    for _ in range(200):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
        first = float(loss.detach()) if first is None else first
    assert float(loss.detach()) < 0.2 * first
    assert optimizer.n_steps == 200
    assert optimizer.learning_rates()["muon"] == pytest.approx(0.0, abs=1e-12)   # the schedule has ended


def test_split_parameters_for_muon():
    model = _mlp()
    muon, adamw = split_parameters_for_muon(model, [r"0\.weight", r"5\.weight"])
    assert [n for n, _ in muon] == ["2.weight"]
    assert [n for n, _ in adamw] == ["0.weight", "0.bias", "2.bias", "4.weight", "4.bias", "5.weight", "5.bias"]
    assert len(split_parameters_for_muon(model)[0]) == 3
    with pytest.raises(ValueError, match="no parameter"):
        split_parameters_for_muon(model, [r"7\.weight"])            # no such layer
    with pytest.raises(ValueError, match="no parameter"):
        split_parameters_for_muon(model, [r"0\.wei"])               # the whole name has to match
    with pytest.raises(ValueError, match="no weight matrix"):
        split_parameters_for_muon(model, [r".*weight"])
    model[2].weight.requires_grad_(False)
    assert [n for n, _ in split_parameters_for_muon(model)[0]] == ["0.weight", "5.weight"]


def test_background_model_parameters_kept_on_adamw():
    """The names of MUON_ADAMW_PARAMETERS exist in the real model, for both decoders."""
    from gates.training.training_boundary_split import MUON_ADAMW_PARAMETERS
    from model.forecast import GraphSatelliteBackgroundPredictor

    side = 8
    mg = np.meshgrid(np.linspace(-5.0, 5.0, side), np.linspace(-65.0, -55.0, side))
    grid = [(mg[0][i, j], mg[1][i, j]) for i in range(side) for j in range(side)]
    for decoder in ("conv", "dense"):
        model = GraphSatelliteBackgroundPredictor(
            grid, whole_world=False, feature_dim=5, aux_dim=4, num_classes=4, input_height=side, input_width=side,
            node_dim=16, edge_dim=16, num_blocks=2, hidden_dim_processor_node=16, hidden_dim_processor_edge=16,
            hidden_dim_decoder=16, hidden_layers_decoder=1, output_dim=8, resolution=4, decoder_type=decoder)
        muon, adamw = split_parameters_for_muon(model, MUON_ADAMW_PARAMETERS)
        muon_names, adamw_names = [n for n, _ in muon], [n for n, _ in adamw]
        assert {"encoder.h3_nodes", "encoder.node_encoder.model.0.weight", "encoder.mesh_edge_encoder.model.0.weight",
                "decoder.linear_class.weight"} <= set(adamw_names)
        assert all(p.ndim >= 2 for _, p in muon) and len(muon) >= 10
        assert any(n.startswith("processor.") for n in muon_names)
        assert sorted(muon_names + adamw_names) == sorted(n for n, _ in model.named_parameters())


def test_lr_factor():
    total = 100
    assert all(lr_factor(s, total) == 1.0 for s in (0, 50, 99))
    assert [lr_factor(s, total, warmup_steps=4) for s in range(5)] == [0.25, 0.5, 0.75, 1.0, 1.0]
    assert lr_factor(10, total, 10, "cosine") == pytest.approx(1.0)
    assert lr_factor(99, total, 10, "cosine") == pytest.approx(0.0, abs=1e-12)
    assert lr_factor(99, total, 10, "cosine", final_factor=0.1) == pytest.approx(0.1)
    middle = 10 + (99 - 10) / 2
    assert lr_factor(middle, total, 10, "cosine", final_factor=0.1) == pytest.approx(0.55)
    assert lr_factor(middle, total, 10, "linear") == pytest.approx(0.5)
    factors = [lr_factor(s, total, 10, "cosine") for s in range(10, total)]
    assert all(a >= b for a, b in zip(factors, factors[1:]))
    with pytest.raises(ValueError):
        lr_factor(0, total, name="step")


def test_default_settings_are_plain_adamw_at_a_constant_learning_rate():
    """No "optimizer" / "lr_schedule" block: the steps of torch.optim.AdamW(model.parameters(), lr)."""
    model, reference = _mlp(), _mlp()
    parameters = {"learning_rate": 3e-3}
    optimizer = build_optimizers(parameters, model, steps_per_epoch=7, n_epochs=3)
    plain = torch.optim.AdamW(reference.parameters(), lr=3e-3)
    assert list(optimizer.optimizers) == ["adamw"] and optimizer.schedule is None
    assert parameters["optimizer"]["name"] == "adamw" and parameters["lr_schedule"]["name"] == "constant"
    torch.manual_seed(6)
    x, y = torch.randn(32, 6), torch.randn(32, 2)
    for _ in range(5):
        for m, o in ((model, optimizer), (reference, plain)):
            o.zero_grad()
            torch.nn.functional.mse_loss(m(x), y).backward()
            o.step()
    for p, q in zip(model.parameters(), reference.parameters()):
        assert torch.equal(p, q)
    assert optimizer.learning_rates() == {"adamw": 3e-3}


def test_settings_are_validated():
    with pytest.raises(ValueError, match="unknown keys"):
        resolve_optimizer_settings({"optimizer": {"name": "adamw", "lr": 1e-3}})
    with pytest.raises(ValueError, match="optimizer.name"):
        resolve_optimizer_settings({"optimizer": {"name": "sgd"}})
    with pytest.raises(ValueError, match="lr_schedule.name"):
        resolve_optimizer_settings({"lr_schedule": {"name": "step"}})
    with pytest.raises(ValueError, match="warm-up"):
        build_optimizers({"learning_rate": 1e-3, "lr_schedule": {"name": "cosine", "warmup_epochs": 3}},
                         _mlp(), steps_per_epoch=5, n_epochs=3)


def test_schedule_scales_every_optimizer_and_state_round_trips():
    model = _mlp()
    parameters = {"learning_rate": 1e-3, "optimizer": {"name": "muon", "muon_lr": 0.02},
                  "lr_schedule": {"name": "linear", "warmup_epochs": 1, "final_factor": 0.5}}
    optimizer = build_optimizers(parameters, model, steps_per_epoch=4, n_epochs=5)
    assert optimizer.learning_rates() == {"muon": pytest.approx(0.02 / 4), "adamw": pytest.approx(1e-3 / 4)}
    x, y = torch.randn(8, 6), torch.randn(8, 2)
    for _ in range(9):
        optimizer.zero_grad()
        torch.nn.functional.mse_loss(model(x), y).backward()
        optimizer.step()
    rates = optimizer.learning_rates()
    assert rates["muon"] / 0.02 == pytest.approx(rates["adamw"] / 1e-3)
    assert rates["muon"] / 0.02 == pytest.approx(lr_factor(9, 20, 4, "linear", 0.5))
    assert math.isclose(optimizer.base_lrs["muon"][0], 0.02)

    state = copy.deepcopy(optimizer.state_dict())
    other = build_optimizers(parameters, model, steps_per_epoch=4, n_epochs=5)
    other.load_state_dict(state)
    assert other.n_steps == 9 and other.learning_rates() == rates
    assert isinstance(other, OptimizerSet)
    adamw_only = build_optimizers({"learning_rate": 1e-3}, model, steps_per_epoch=4, n_epochs=5)
    with pytest.raises(ValueError, match="optimizers"):
        adamw_only.load_state_dict(state)
