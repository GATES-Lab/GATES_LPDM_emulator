"""Optimizers and learning-rate schedules that a parameter file can choose.

Used by the background-only trainer with a validation year
(``gates/training/training_boundary_split.py``)::

    "learning_rate": 1e-3,
    "optimizer": {"name": "muon", "muon_lr": 0.02},
    "lr_schedule": {"name": "cosine", "warmup_epochs": 5}

Without the two blocks the optimizer is ``torch.optim.AdamW(model.parameters(), lr=learning_rate)``
at a constant learning rate, which is what that trainer did before this module existed.

Muon
----
Muon (Jordan et al., 2024, https://github.com/KellerJordan/Muon) is an optimizer for the weight
MATRICES of hidden layers. Its step replaces the (Nesterov) momentum of a matrix by a matrix with
the same singular vectors whose singular values have been pushed towards 1 (approximately
orthogonal; see :func:`orthogonalise` for how close)::

    M <- momentum * M + (1 - momentum) * G                  (G: gradient)
    U  = (1 - momentum) * G + momentum * M                  (Nesterov; U = M without)
    O  = orthogonalise(U)                                   (Newton-Schulz, see below)
    W <- W * (1 - lr * weight_decay) - lr * sqrt(max(1, rows / cols)) * O

The size of a step therefore does not depend on the size of the gradient: it is set by the
learning rate alone, so the learning rate has to fall during training (``lr_schedule``) for the
weights to settle. Convolution weights are treated as matrices of shape (out, in x kh x kw).

Everything that is not a hidden weight matrix (biases, normalisation gains, the layers that read
the inputs, the output layer) is left to AdamW, as the reference recommends. Which parameters
those are is model-specific: the trainer passes their names (``muon_adamw_parameters``).

Differences from the reference implementation (``muon.py`` of the repository above):

* the Newton-Schulz iteration runs in the precision of the weights (float32), not in bfloat16:
  the matrices of the background model are small (at most 32 x 576), so there is nothing to gain;
* matrices of the same shape are stacked and orthogonalised in one call (the same arithmetic,
  fewer kernel launches: the processor blocks share their shapes);
* a parameter without a gradient is skipped, as the ``torch.optim`` optimizers do (the reference
  treats a missing gradient as zero and keeps applying momentum).

The other parameters use ``torch.optim.AdamW`` itself, with its defaults unless the parameter file
says otherwise, so a Muon run and an AdamW run treat them identically.
"""

import math
import re

import torch

# quintic Newton-Schulz coefficients of the Muon reference implementation
NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)

_OPTIMIZER_DEFAULTS = {
    "name": "adamw",
    "weight_decay": 0.01,           # AdamW (the default of torch.optim.AdamW)
    "betas": [0.9, 0.999],          # AdamW (the default of torch.optim.AdamW)
    "muon_lr": 0.02,
    "muon_momentum": 0.95,
    "muon_nesterov": True,
    "muon_ns_steps": 5,
    "muon_weight_decay": 0.0,
    "muon_adamw_parameters": None,  # names (regular expressions) of >= 2-D parameters kept on AdamW
}
_SCHEDULE_DEFAULTS = {"name": "constant", "warmup_epochs": 0, "final_factor": 0.0}
OPTIMIZERS = ("adamw", "muon")
SCHEDULES = ("constant", "cosine", "linear")


# ---------------------------------------------------------------
# Muon
# ---------------------------------------------------------------

def orthogonalise(matrices, steps=5, eps=1e-7):
    """Approximately orthogonalise matrices with the Newton-Schulz iteration of Muon.

    For a matrix with the singular value decomposition ``U S V^T`` the result is ``U S' V^T``
    with the singular values ``S'`` pushed towards 1, an approximation of ``U V^T``. Five steps
    do not converge: measured on random rectangular matrices of the shapes of the background
    model, ``S'`` lies between 0.68 and 1.14. Singular values that are very small compared with
    the largest are raised but stay well below 1 (to about 0.14 for a rank-one matrix plus noise
    of relative size 1e-3; the smallest of a random square 16 x 16 matrix can stay below 0.1).

    Args:
        matrices (torch.Tensor): Shape (..., rows, cols).
        steps (int): Number of iterations (5 in the reference).
        eps (float): Added to the Frobenius norm the matrices are first divided by.

    Returns:
        torch.Tensor: Same shape and dtype as ``matrices``.
    """
    if matrices.ndim < 2:
        raise ValueError(f"expected matrices (..., rows, cols), got shape {tuple(matrices.shape)}")
    a, b, c = NS_COEFFICIENTS
    tall = matrices.size(-2) > matrices.size(-1)
    x = matrices.mT if tall else matrices
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)   # spectral norm <= Frobenius norm = 1
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.mT if tall else x


class Muon(torch.optim.Optimizer):
    """Muon for parameters with two or more dimensions (see the module docstring).

    Args:
        params: Parameters (or parameter groups) with ``ndim >= 2``.
        lr (float): Size of a step in spectral norm (before the shape factor).
        momentum (float): Momentum coefficient.
        nesterov (bool): Use Nesterov momentum.
        ns_steps (int): Newton-Schulz iterations.
        weight_decay (float): Decoupled weight decay (``W <- W * (1 - lr * weight_decay)``).
    """

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0):
        if lr < 0 or not 0 <= momentum < 1 or ns_steps < 1 or weight_decay < 0:
            raise ValueError(f"invalid Muon settings: lr={lr}, momentum={momentum}, ns_steps={ns_steps}, "
                             f"weight_decay={weight_decay}")
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                                      weight_decay=weight_decay))
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim < 2:
                    raise ValueError(f"Muon is for weight matrices; got a parameter of shape {tuple(p.shape)}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, beta, decay = group["lr"], group["momentum"], group["weight_decay"]
            by_shape = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buffer = state["momentum_buffer"]
                buffer.lerp_(p.grad, 1 - beta)
                update = p.grad.lerp(buffer, beta) if group["nesterov"] else buffer
                rows = p.shape[0]
                by_shape.setdefault((rows, p.numel() // rows), []).append((p, update.reshape(rows, -1)))
            for (rows, cols), items in by_shape.items():
                orthogonal = orthogonalise(torch.stack([update for _, update in items]), group["ns_steps"])
                step_size = lr * max(1.0, rows / cols) ** 0.5
                for (p, _), direction in zip(items, orthogonal):
                    if decay:
                        p.mul_(1 - lr * decay)
                    p.add_(direction.reshape(p.shape), alpha=-step_size)
        return loss


def split_parameters_for_muon(model, adamw_patterns=()):
    """Divide the trainable parameters of ``model`` between Muon and AdamW.

    Muon gets every parameter with two or more dimensions whose name matches none of
    ``adamw_patterns``; AdamW gets the rest (biases, gains and the named parameters).

    Args:
        model (torch.nn.Module): The model.
        adamw_patterns (iterable[str]): Regular expressions, matched against the WHOLE name of a
            parameter (``re.fullmatch``), of >= 2-D parameters to keep on AdamW.

    Returns:
        tuple: ``(muon, adamw)``, two lists of ``(name, parameter)``.

    Raises:
        ValueError: If a pattern matches no parameter with two or more dimensions (a typing error,
            or a model whose layers are named differently), or nothing is left for Muon.
    """
    patterns = [re.compile(p) for p in adamw_patterns]
    used = [False] * len(patterns)
    muon, adamw = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2:
            adamw.append((name, p))
            continue
        hits = [i for i, pattern in enumerate(patterns) if pattern.fullmatch(name)]
        for i in hits:
            used[i] = True
        (adamw if hits else muon).append((name, p))
    unused = [pattern.pattern for pattern, hit in zip(patterns, used) if not hit]
    if unused:
        raise ValueError(f"muon_adamw_parameters: no parameter with two or more dimensions is named {unused}")
    if not muon:
        raise ValueError("no weight matrix is left for Muon")
    return muon, adamw


# ---------------------------------------------------------------
# Learning-rate schedule
# ---------------------------------------------------------------

def lr_factor(step, total_steps, warmup_steps=0, name="constant", final_factor=0.0):
    """Factor on the learning rates at optimizer step ``step`` (counted from 0).

    The factor rises linearly to 1 over the first ``warmup_steps`` steps (``(step + 1) /
    warmup_steps``), then stays at 1 (``"constant"``) or falls to ``final_factor`` at the last
    step, along half a cosine (``"cosine"``) or a straight line (``"linear"``).
    """
    if name not in SCHEDULES:
        raise ValueError(f"lr_schedule.name must be one of {list(SCHEDULES)}, got {name!r}")
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    if name == "constant":
        return 1.0
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - 1 - warmup_steps)))
    shape = 0.5 * (1.0 + math.cos(math.pi * progress)) if name == "cosine" else 1.0 - progress
    return final_factor + (1.0 - final_factor) * shape


# ---------------------------------------------------------------
# From the parameter file
# ---------------------------------------------------------------

def resolve_optimizer_settings(parameters):
    """Fill the defaults of ``parameters["optimizer"]`` and ``parameters["lr_schedule"]`` in place
    (so that they are saved with the run) and return the two blocks."""
    optimizer = {**_OPTIMIZER_DEFAULTS, **(parameters.get("optimizer", None) or {})}
    schedule = {**_SCHEDULE_DEFAULTS, **(parameters.get("lr_schedule", None) or {})}
    for block, values, defaults in (("optimizer", optimizer, _OPTIMIZER_DEFAULTS),
                                    ("lr_schedule", schedule, _SCHEDULE_DEFAULTS)):
        unknown = set(values) - set(defaults)
        if unknown:
            raise ValueError(f"{block}: unknown keys {sorted(unknown)}; allowed: {sorted(defaults)}")
    if optimizer["name"] not in OPTIMIZERS:
        raise ValueError(f"optimizer.name must be one of {list(OPTIMIZERS)}, got {optimizer['name']!r}")
    if schedule["name"] not in SCHEDULES:
        raise ValueError(f"lr_schedule.name must be one of {list(SCHEDULES)}, got {schedule['name']!r}")
    if schedule["warmup_epochs"] < 0 or not 0.0 <= schedule["final_factor"] <= 1.0:
        raise ValueError("lr_schedule: need warmup_epochs >= 0 and 0 <= final_factor <= 1")
    parameters["optimizer"], parameters["lr_schedule"] = optimizer, schedule
    return optimizer, schedule


class OptimizerSet:
    """The optimizer(s) of a run, stepped together under one learning-rate schedule.

    Attributes:
        optimizers (dict): ``{"adamw": torch.optim.AdamW}`` or, with Muon, also ``{"muon": Muon}``.
        parameter_names (dict): Names of the parameters each optimizer updates.
        n_steps (int): Optimizer steps taken so far.
    """

    def __init__(self, optimizers, parameter_names, schedule=None):
        self.optimizers = dict(optimizers)
        self.parameter_names = {name: list(names) for name, names in parameter_names.items()}
        self.schedule = schedule    # callable: step -> factor on the learning rates, or None
        self.base_lrs = {name: [group["lr"] for group in optimizer.param_groups]
                         for name, optimizer in self.optimizers.items()}
        self.n_steps = 0
        self._apply_schedule()

    def _apply_schedule(self):
        factor = 1.0 if self.schedule is None else self.schedule(self.n_steps)
        for name, optimizer in self.optimizers.items():
            for group, base in zip(optimizer.param_groups, self.base_lrs[name]):
                group["lr"] = base * factor

    def zero_grad(self, set_to_none=True):
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=set_to_none)

    def step(self):
        """One step of every optimizer at the scheduled learning rates, then advance the schedule."""
        for optimizer in self.optimizers.values():
            optimizer.step()
        self.n_steps += 1
        self._apply_schedule()

    def learning_rates(self):
        """``{optimizer name: learning rate of its next step}``."""
        return {name: optimizer.param_groups[0]["lr"] for name, optimizer in self.optimizers.items()}

    def state_dict(self):
        return {"n_steps": self.n_steps,
                "optimizers": {name: optimizer.state_dict() for name, optimizer in self.optimizers.items()}}

    def load_state_dict(self, state):
        if set(state["optimizers"]) != set(self.optimizers):
            raise ValueError(f"the saved state is of the optimizers {sorted(state['optimizers'])}, "
                             f"this run uses {sorted(self.optimizers)}")
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][name])
        self.n_steps = int(state["n_steps"])
        self._apply_schedule()


def build_optimizers(parameters, model, steps_per_epoch, n_epochs, muon_adamw_parameters=()):
    """The optimizer(s) and schedule of ``parameters`` for ``model``.

    Args:
        parameters (dict): Parameter file, with ``learning_rate`` (AdamW) and, after
            :func:`resolve_optimizer_settings`, the ``optimizer`` and ``lr_schedule`` blocks.
        model (torch.nn.Module): The model to optimise.
        steps_per_epoch (int): Optimizer steps in an epoch.
        n_epochs (int): Epochs the schedule spans (``epochs.training``).
        muon_adamw_parameters (iterable[str]): The model's input and output layers (regular
            expressions of parameter names), which Muon is not meant for. Used unless the
            parameter file gives ``optimizer.muon_adamw_parameters``.

    Returns:
        OptimizerSet
    """
    settings, schedule = resolve_optimizer_settings(parameters)
    adamw_args = {"lr": float(parameters["learning_rate"]), "weight_decay": float(settings["weight_decay"]),
                  "betas": tuple(float(b) for b in settings["betas"])}
    if settings["name"] == "adamw":
        named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        optimizers = {"adamw": torch.optim.AdamW([p for _, p in named], **adamw_args)}
        names = {"adamw": [name for name, _ in named]}
    else:
        patterns = settings["muon_adamw_parameters"]
        if patterns is None:
            patterns = list(muon_adamw_parameters)
        muon, adamw = split_parameters_for_muon(model, patterns)
        optimizers = {
            "muon": Muon([p for _, p in muon], lr=float(settings["muon_lr"]),
                         momentum=float(settings["muon_momentum"]), nesterov=bool(settings["muon_nesterov"]),
                         ns_steps=int(settings["muon_ns_steps"]), weight_decay=float(settings["muon_weight_decay"])),
            "adamw": torch.optim.AdamW([p for _, p in adamw], **adamw_args),
        }
        names = {"muon": [name for name, _ in muon], "adamw": [name for name, _ in adamw]}

    total_steps = int(steps_per_epoch) * int(n_epochs)
    warmup_steps = int(round(float(schedule["warmup_epochs"]) * steps_per_epoch))
    if warmup_steps >= total_steps and schedule["name"] != "constant":
        raise ValueError(f"lr_schedule: the warm-up ({warmup_steps} steps) leaves no steps of the {total_steps} to decay over")

    def factor(step):
        return lr_factor(step, total_steps, warmup_steps, schedule["name"], float(schedule["final_factor"]))

    constant = schedule["name"] == "constant" and warmup_steps == 0
    return OptimizerSet(optimizers, names, schedule=None if constant else factor)


__all__ = ["Muon", "OptimizerSet", "build_optimizers", "lr_factor", "orthogonalise",
           "resolve_optimizer_settings", "split_parameters_for_muon"]
