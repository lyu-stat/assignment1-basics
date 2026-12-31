import math
import os
import time
from collections.abc import Iterable
from os import PathLike
from typing import IO, Any, BinaryIO, Self

import numpy as np
import torch
from torch import nn

from cs336_basics.optimizer import compute_cross_entropy


def data_loading(
    x: np.ndarray, batch_size: int, context_length: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Loads data into batches for training.

    Args:
        x (np.ndarray): the integer array with token IDs.
        batch_size (int): batch size.
        context_length (int): sequence length.
        device (torch.device): the device that where you plan to train the model.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: a pair of tensors (inputs, targets).
    """
    device = torch.device(device)
    # Valid starts are 0..len(x)-context_length-1 (the target needs one extra token);
    # randint's upper bound is exclusive.
    starts = np.random.randint(0, len(x) - context_length, size=batch_size)
    # One fancy-indexed read of (batch_size, context_length + 1) windows; inputs and
    # targets are the same window shifted by one token.
    windows = x[starts[:, None] + np.arange(context_length + 1)]
    windows = torch.from_numpy(windows.astype(np.int64))  # np.int64 corresponds to torch.long
    if device.type == "cuda":
        windows = windows.pin_memory().to(device, non_blocking=True)
    else:
        windows = windows.to(device)
    return windows[:, :-1], windows[:, 1:]


def _get_rng_state() -> dict[str, Any]:
    """Return the NumPy and torch RNG states, in a form torch.load(weights_only=True) accepts."""
    state = np.random.get_state(legacy=True)
    assert isinstance(state, tuple)  # legacy=True gives (name, keys, pos, has_gauss, cached_gaussian)
    name, keys, pos, has_gauss, cached_gaussian = state
    rng_state: dict[str, Any] = {
        "numpy": (name, keys.tolist(), int(pos), int(has_gauss), float(cached_gaussian)),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        rng_state["cuda"] = torch.cuda.get_rng_state_all()
    return rng_state


def _set_rng_state(rng_state: dict[str, Any]) -> None:
    """Restore RNG states saved by `_get_rng_state`."""
    name, keys, pos, has_gauss, cached_gaussian = rng_state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached_gaussian))
    torch.set_rng_state(rng_state["torch"].cpu())
    if "cuda" in rng_state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in rng_state["cuda"]])


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    run_id: str,
    out: str | PathLike | BinaryIO | IO[bytes],
    elapsed_time: float = 0.0,
) -> None:
    """Saves a model checkpoint, including the RNG states so a resumed run samples
    the same batches as an uninterrupted one, and the model's constructor arguments
    (`model.config`) when it has them.

    Args:
        model (nn.Module): the model to save.
        optimizer (torch.optim.Optimizer): the optimizer to save.
        iteration (int): the current training iteration.
        run_id (str): the wandb run id.
        out (str): the output file path.
        elapsed_time (float): training wall-clock seconds so far, so a resumed run
            keeps counting toward its time limit.
    """
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iteration": iteration,
        "run_id": run_id,
        "rng_state": _get_rng_state(),
        "elapsed_time": elapsed_time,
    }
    model_config = getattr(model, "config", None)
    if isinstance(model_config, dict):  # e.g. TransformerLM.config, so generation can rebuild the model
        checkpoint["model_config"] = model_config
    torch.save(checkpoint, out)
    print(f"Checkpoint saved to {out} at iteration {iteration}.")


def _load_optimizer_state(optimizer: torch.optim.Optimizer, model: nn.Module, state_dict: dict) -> None:
    """Load an optimizer state dict, also accepting one saved with a different
    split of param groups (e.g. a single group from before weight-decay groups).

    Per-parameter state is keyed by position in the flattened list of saved
    groups. A single saved group was built from model.parameters(), so position i
    is the i-th model parameter.
    """
    if len(state_dict["param_groups"]) == len(optimizer.param_groups):
        optimizer.load_state_dict(state_dict)
        return
    if len(state_dict["param_groups"]) != 1:
        raise ValueError(
            f"Cannot map {len(state_dict['param_groups'])} saved param groups onto "
            f"{len(optimizer.param_groups)} optimizer param groups."
        )
    params = list(model.parameters())
    saved_ids = state_dict["param_groups"][0]["params"]
    if len(saved_ids) != len(params):
        raise ValueError(
            f"Saved optimizer state has {len(saved_ids)} parameters but the model has {len(params)}; "
            "the checkpoint was saved from a different model architecture."
        )
    for i, saved in state_dict["state"].items():
        p = params[int(i)]
        optimizer.state[p] = {k: (v.to(p.device) if torch.is_tensor(v) else v) for k, v in saved.items()}


def load_checkpoint(
    src: str | PathLike | BinaryIO | IO[bytes],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> tuple[int, str]:
    """Loads a model checkpoint onto the model's device, whatever device it was saved on.

    Args:
        src (str): the source file path.
        model (nn.Module): the model to load.
        optimizer (torch.optim.Optimizer): the optimizer to load.

    Returns:
        tuple[int, str]: a tuple containing the iteration and wandb run id.
    """
    iteration, run_id, _elapsed_time = load_training_state(src, model, optimizer)
    return iteration, run_id


def load_training_state(
    src: str | PathLike | BinaryIO | IO[bytes],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> tuple[int, str, float]:
    """Like load_checkpoint, but also returns the training wall-clock seconds saved
    with the checkpoint (0.0 for checkpoints saved without it).

    Returns:
        tuple[int, str, float]: the iteration, wandb run id and elapsed training seconds.
    """
    # Map to CPU first: load_state_dict copies into the model's (and the optimizer's
    # parameters') device, so a CUDA checkpoint also loads on MPS or CPU.
    checkpoint = torch.load(src, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    _load_optimizer_state(optimizer, model, checkpoint["optimizer_state_dict"])
    if "rng_state" in checkpoint:  # Older checkpoints have none
        _set_rng_state(checkpoint["rng_state"])
    print(f"Checkpoint loaded from {src} at iteration {checkpoint['iteration']}.")
    return checkpoint["iteration"], checkpoint["run_id"], float(checkpoint.get("elapsed_time", 0.0))


def make_checkpoint_dir(run, model_name: str, dataset: str, base_dir: str) -> str:
    """Creates a directory for saving checkpoints.

    Args:
        run: the wandb run object.
        model_name (str): the name of the model.
        dataset (str): the name of the dataset.
        base_dir (str): the base directory to save checkpoints.

    Returns:
        str: the path to the checkpoint directory.
    """
    date = time.strftime("%Y%m%d")
    checkpoint_dir = os.path.join(base_dir, f"{date}_{model_name}_{dataset}_{run.id}")
    os.makedirs(checkpoint_dir, exist_ok=True)
    return checkpoint_dir


def estimate_val_loss(
    eval_iters: int,
    val_dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    model: nn.Module,
    device: torch.device,
    perplexity: bool,
) -> tuple[float, float]:
    """Estimate the validation loss over a number of iterations.
    Args:
        eval_iters (int): number of iterations to average the validation loss over.
        val_dataset (np.ndarray): the validation dataset.
        batch_size (int): batch size for evaluation.
        context_length (int): context length for evaluation.
        model (nn.Module): the model to evaluate.
        device (torch.device): device to perform evaluation on.
        perplexity (bool): whether or not to calculate perplexity.
    Returns:
        tuple[float, float]: a tuple containing the average validation loss and perplexity.
    """
    was_training = model.training
    model.eval()
    total_loss = torch.zeros((), device=device)
    try:
        with torch.no_grad():  # Ask PyTorch not to create computation graphs
            for _ in range(eval_iters):
                val_inputs, val_targets = data_loading(val_dataset, batch_size, context_length, device)
                val_logits = model(val_inputs)
                total_loss += compute_cross_entropy(val_logits, val_targets)  # Stays on device: no sync
    finally:
        model.train(was_training)
    mean_loss = total_loss.item() / eval_iters  # Single sync
    if perplexity:
        return mean_loss, math.exp(mean_loss)
    return mean_loss, 0.0


def _sum_of_squares(tensors: Iterable[torch.Tensor]) -> tuple[torch.Tensor, int]:
    """Sum of squares of all elements of the tensors, kept on device (no sync).

    Args:
        tensors (Iterable[torch.Tensor]): the tensors (all on one device).

    Returns:
        tuple[torch.Tensor, int]: float32 scalar tensor with the total sum of
            squares, and the total number of elements.
    """
    sums = []
    total_numel = 0
    for tensor in tensors:
        sums.append(tensor.detach().to(torch.float32).square().sum())
        total_numel += tensor.numel()
    if not sums:
        return torch.zeros(()), 0
    return torch.stack(sums).sum(), total_numel


def gradient_clipping(params: Iterable[nn.Parameter], max_norm: float) -> torch.Tensor:
    """Clip the gradients of the given parameters to have a maximum norm of max_norm.

    Runs entirely on device: the scale factor is min(1, max_norm / norm), so there
    is no `if` on the norm and no CPU-GPU sync.

    Args:
        params (Iterable[nn.Parameter]): the model parameters
        max_norm (float): maximum allowed norm for the gradients

    Returns:
        torch.Tensor: the total L2 norm of the gradients before clipping (scalar).
    """
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return torch.zeros(())
    tss, _ = _sum_of_squares(grads)
    total_norm = tss.sqrt()
    clip_coef = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    for g in grads:
        g.mul_(clip_coef.to(g.dtype))
    return total_norm


def _l2_norm_and_rms(tensors: Iterable[torch.Tensor]) -> tuple[float, float]:
    """Compute the L2 norm and RMS of all elements of the tensors combined.

    Args:
        tensors (Iterable[torch.Tensor]): the tensors (all on one device).

    Returns:
        tuple[float, float]: a tuple containing the L2 norm and RMS.
    """
    tss, total_numel = _sum_of_squares(tensors)
    tss_value = tss.item()  # Single sync
    rms = math.sqrt(tss_value / total_numel) if total_numel > 0 else 0.0
    return math.sqrt(tss_value), rms


def compute_weight_norms(weights: Iterable[torch.Tensor]) -> tuple[float, float]:
    """Compute L2 norm and RMS for all model weights combined.

    Args:
        weights (Iterable[torch.Tensor]): weights of the model.

    Returns:
        tuple[float, float]: a tuple containing the L2 norm and RMS.
    """
    return _l2_norm_and_rms(weights)


def compute_gradient_norms(parameters: Iterable[nn.Parameter]) -> tuple[float, float]:
    """Compute L2 norm and RMS for all gradients combined.

    Args:
        parameters (Iterable[nn.Parameter]): parameters of the model.

    Returns:
        tuple[float, float]: a tuple containing the L2 norm and RMS of the gradients.
    """
    return _l2_norm_and_rms(p.grad for p in parameters if p.grad is not None)


def _output_tensors(output: object) -> list[torch.Tensor]:
    """Flatten the tensors in a module output (a tensor, or a tuple/list/dict of them)."""
    if torch.is_tensor(output):
        return [output]
    if isinstance(output, tuple | list):
        return [t for item in output for t in _output_tensors(item)]
    if isinstance(output, dict):
        return [t for item in output.values() for t in _output_tensors(item)]
    return []


class ActivationNorms:
    """Measure activation RMS during one forward pass.

    Use it as a context manager around the forward pass of a step whose norms
    you want to log, then read the results:

        with ActivationNorms(model) as activation_norms:
            logits = model(inputs)
        total_rms, per_module_rms = activation_norms.rms()

    Hooks exist only inside the `with` block, so ordinary steps and validation
    pay nothing. Sums of squares stay on device, and `rms` reads them all
    with a single sync.
    """

    def __init__(self, model: nn.Module) -> None:
        """Initialize the activation norm measurement.

        Args:
            model (nn.Module): model to measure activations for.
        """
        self._model = model
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._sums: dict[str, list[torch.Tensor]] = {}
        self._numels: dict[str, int] = {}
        self._leaf_names: set[str] = set()

    def __enter__(self) -> Self:
        for name, module in self._model.named_modules():
            if not name:
                continue  # Skip the top-level module
            self._sums[name] = []
            self._numels[name] = 0
            if len(list(module.children())) == 0:
                self._leaf_names.add(name)
            self._handles.append(module.register_forward_hook(self._make_hook(name)))
        return self

    def __exit__(self, *exc_info: object) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def _make_hook(self, module_name: str):
        """Make the forward hook that records the output of the given module."""

        def _hook(module: nn.Module, input: tuple, output: object) -> None:
            tss, numel = _sum_of_squares(_output_tensors(output))
            if numel:
                self._sums[module_name].append(tss)
                self._numels[module_name] += numel

        return _hook

    def rms(self) -> tuple[float, dict[str, float]]:
        """Return the RMS of all leaf-module activations combined, and the RMS
        of each module's activations.

        Returns:
            tuple[float, dict[str, float]]: (combined leaf RMS, {module name: RMS}).
        """
        names = [n for n in self._sums if self._numels[n] > 0]
        if not names:
            return 0.0, {n: 0.0 for n in self._sums}
        # One stack and one .tolist(): a single sync for every module
        tss_values = torch.stack([torch.stack(self._sums[n]).sum() for n in names]).tolist()
        tss_by_name = dict(zip(names, tss_values))
        per_module = {n: math.sqrt(tss_by_name[n] / self._numels[n]) if n in tss_by_name else 0.0 for n in self._sums}
        leaf_tss = sum(tss_by_name.get(n, 0.0) for n in self._leaf_names)
        leaf_numel = sum(self._numels[n] for n in self._leaf_names)
        total = math.sqrt(leaf_tss / leaf_numel) if leaf_numel > 0 else 0.0
        return total, per_module
