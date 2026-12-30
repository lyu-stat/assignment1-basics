import math
from collections.abc import Callable

import torch
from torch.optim.optimizer import ParamsT

from cs336_basics.transformer import Embedding


def compute_cross_entropy(logits: torch.Tensor, target_index: torch.Tensor) -> torch.Tensor:
    """Compute the cross-entropy loss given logits and target index.

    Args:
        logits (torch.Tensor): logits tensor of shape (..., vocab_size).
            "..." can be any number of leading dimensions, aka batch-like dimensions.
        target_index (torch.Tensor): target index tensor of shape (...,).
            "..." must match the leading dimensions of logits.

    Returns:
        torch.Tensor: cross-entropy loss (scalar).
    """
    # loss = -log softmax(logits)[target] = logsumexp(logits) - logits[target];
    # logsumexp subtracts the max internally, so it is numerically stable.
    target_logits = logits.gather(dim=-1, index=target_index.unsqueeze(-1)).squeeze(-1)
    loss = torch.logsumexp(logits, dim=-1) - target_logits
    return torch.mean(loss)  # Return the mean loss over all examples


class AdamW(torch.optim.Optimizer):
    """Implementation of the AdamW optimizer."""

    def __init__(
        self,
        params: ParamsT,
        lr: float,
        weight_decay: float,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        """Initialize the AdamW optimizer.

        Args:
            params (ParamsT): the parameters to optimize, or param groups (dicts)
                such as make_param_groups returns.
            lr (float): learning rate.
            weight_decay (float): weight decay coefficient.
            betas (tuple[float, float]): (first moment coefficient,
                second moment coefficient). Defaults to (0.9, 0.999).
            eps (float): small value used to improve numerical stability.
                Defaults to 1e-8.
        """
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "betas": betas,
            "eps": eps,
        }
        super().__init__(params, defaults)
        # optimizer.param_groups = [
        #   {"params": list(model.parameters()), "lr": 3e-4, ...}
        # ]

    @torch.no_grad()
    def step(self, closure: Callable | None = None) -> float | None:
        """Performs a single optimization step.
        Args:
            closure (Callable, optional): A closure that reevaluates the model
                and returns the loss. Defaults to None.
        Returns:
            float | None: loss value if closure is provided, else None.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if not state:  # Lazy init on the first step
                    state["step"] = 1
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                t = state["step"]
                m, v = state["m"], state["v"]
                # Update the moments in place (no new tensors each step)
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                lr_t = lr * math.sqrt(1 - beta2**t) / (1 - beta1**t)  # Bias correction
                # Decoupled weight decay uses the pre-update parameter, as in the spec
                if weight_decay != 0:
                    p.mul_(1 - lr * weight_decay)
                p.addcdiv_(m, v.sqrt().add_(eps), value=-lr_t)
                state["step"] = t + 1

        return loss


def learning_rate_schedule(t: int, lr_max: float, lr_min: float, w_step: int, c_step: int) -> float:
    """Compute the learning rate at step t using cosine annealing schedule.

    Args:
        t (int): current step of training
        lr_max (float): maximum learning rate
        lr_min (float): minimum (final) learning rate
        w_step (int): warm-up steps from the first step to w_step-1
        c_step (int): cosine annealing steps from w_step to c_step

    Returns:
        float: learning rate at step t
    """
    if t < w_step:
        return lr_max * t / w_step
    if t < c_step:
        cos_inner = math.pi * (t - w_step) / (c_step - w_step)
        return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(cos_inner))
    return lr_min


def make_param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """Split the model parameters into a group with weight decay and one without.

    Weight decay is applied to the weight matrices only. 1-D parameters (RMSNorm
    gains) and embedding weights (including an embedding tied to the LM head) get
    no decay.

    Args:
        model (torch.nn.Module): the model whose parameters are optimized.
        weight_decay (float): weight decay coefficient for the decayed group.

    Returns:
        list[dict]: param groups to pass to the optimizer, decayed group first.
    """
    embedding_params = {
        id(p)
        for m in model.modules()
        if isinstance(m, Embedding | torch.nn.Embedding)
        for p in m.parameters(recurse=False)
    }
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.dim() < 2 or id(p) in embedding_params:
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
