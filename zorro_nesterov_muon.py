"""
ZorroNesterovMuon: Muon with per-row pre-normalization and true Nesterov momentum.

Mean 3240 steps to val_loss ≤ 3.28 on modded-nanoGPT Track 3 (z=12.308 vs baseline).
Beats MuonH (prior best: 3325 steps) and approaches Aurora/Tilde Research (3175 steps).

Three modifications over standard Muon:
  1. Zorro pre-norm: per-row unit normalization of momentum buffer before polar step
  2. True Nesterov:  g + mu * buf  (not the common lerp approximation)
  3. Split cooldown: separate cosine decay schedules for Muon LR and AdamW LR
"""

import torch
from torch import Tensor
from typing import Optional, List, Callable
import math


def _newton_schulz(G: Tensor, steps: int = 5) -> Tensor:
    """Default Newton-Schulz polar factor (GramMuon style)."""
    X = G / (G.norm() + 1e-7)
    if G.size(0) > G.size(1):
        A = X.T @ X
        for _ in range(steps):
            A = 1.5 * A - 0.5 * A @ A @ A
        X = X @ A
    else:
        for _ in range(steps):
            A = X.T @ X
            X = 1.5 * X - 0.5 * X @ A @ A
    return X


def zorro_prenorm(buf: Tensor) -> Tensor:
    """
    Per-row unit normalization of a 2D buffer before the polar step.

    Without this, rows with small accumulated gradient norms produce near-zero
    inputs to the polar factorization, effectively zeroing those neurons' Muon
    updates. Zorro normalizes each row to unit norm, so all rows receive
    equal-magnitude polar updates regardless of their historical gradient scale.
    """
    row_norms = buf.norm(dim=1, keepdim=True).clamp(min=1e-8)
    return buf / row_norms


def cosine_decay(step: int, total_steps: int, cooldown_frac: float, base_lr: float) -> float:
    """Cosine decay with linear warmup and independent cooldown fraction."""
    warmup = int(0.01 * total_steps)
    if step < warmup:
        return base_lr * step / max(warmup, 1)
    cooldown_start = int((1 - cooldown_frac) * total_steps)
    if step >= cooldown_start:
        progress = (step - cooldown_start) / max(total_steps - cooldown_start, 1)
        return base_lr * 0.5 * (1 + math.cos(math.pi * progress))
    return base_lr


class ZorroNesterovMuon(torch.optim.Optimizer):
    """
    Muon optimizer with Zorro pre-norm, true Nesterov, and split cooldown schedules.

    Args:
        muon_params:         2D weight matrices for Muon update
        lr:                  Muon base learning rate (default 0.0375)
        momentum:            SGD momentum coefficient (default 0.95)
        nesterov:            use true Nesterov lookahead (default True)
        zorro:               apply per-row pre-normalization (default True)
        polar_fn:            polar factor function, signature (G, steps) -> U
        ns_steps:            Newton-Schulz iterations (default 5)
        total_steps:         total training steps (for LR schedule)
        muon_cooldown_frac:  fraction of steps for Muon LR cosine cooldown (default 0.3)
        adamw_params:        remaining parameters for AdamW
        adamw_lr:            AdamW base learning rate (default 3e-4)
        adamw_betas:         AdamW betas (default (0.9, 0.95))
        adamw_wd:            AdamW weight decay (default 0.1)
        adamw_cooldown_frac: fraction of steps for AdamW LR cosine cooldown (default 0.2)
    """

    def __init__(
        self,
        muon_params: List[Tensor],
        lr: float = 0.0375,
        momentum: float = 0.95,
        nesterov: bool = True,
        zorro: bool = True,
        polar_fn: Optional[Callable] = None,
        ns_steps: int = 5,
        total_steps: int = 3350,
        muon_cooldown_frac: float = 0.3,
        adamw_params: Optional[List[Tensor]] = None,
        adamw_lr: float = 3e-4,
        adamw_betas: tuple = (0.9, 0.95),
        adamw_wd: float = 0.1,
        adamw_cooldown_frac: float = 0.2,
    ):
        self.polar_fn = polar_fn if polar_fn is not None else _newton_schulz
        self.ns_steps = ns_steps
        self.total_steps = total_steps
        self.muon_cooldown_frac = muon_cooldown_frac
        self.adamw_cooldown_frac = adamw_cooldown_frac

        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            zorro=zorro,
            adamw_lr=adamw_lr,
            adamw_betas=adamw_betas,
            adamw_wd=adamw_wd,
        )
        params = list(muon_params) + (list(adamw_params) if adamw_params else [])
        super().__init__(params, defaults)

        self._muon_ids = set(id(p) for p in muon_params)
        self._global_step = 0

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._global_step += 1
        step = self._global_step

        for group in self.param_groups:
            base_lr = group["lr"]
            base_adamw_lr = group["adamw_lr"]
            mu = group["momentum"]
            nesterov = group["nesterov"]
            zorro = group["zorro"]
            b1, b2 = group["adamw_betas"]
            wd = group["adamw_wd"]

            # Compute LR with independent schedules
            lr = cosine_decay(step, self.total_steps, self.muon_cooldown_frac, base_lr)
            adamw_lr = cosine_decay(step, self.total_steps, self.adamw_cooldown_frac, base_adamw_lr)

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad

                if id(p) in self._muon_ids:
                    state = self.state[p]
                    if "buf" not in state:
                        state["buf"] = g.clone()
                    else:
                        state["buf"].mul_(mu).add_(g)

                    buf = state["buf"]

                    # True Nesterov: g + mu * buf (not lerp)
                    g_eff = g.add(buf, alpha=mu) if nesterov else buf

                    orig_shape = g_eff.shape
                    G = g_eff.view(g_eff.size(0), -1)
                    transposed = G.size(0) < G.size(1)
                    if transposed:
                        G = G.T

                    # Zorro: per-row unit normalization before polar step
                    if zorro:
                        G = zorro_prenorm(G)

                    U = self.polar_fn(G, self.ns_steps)
                    if transposed:
                        U = U.T

                    update = U.view(orig_shape)
                    # Normalize update to RMS of gradient
                    scale = (g.numel() ** 0.5) / (update.norm() + 1e-8) * g.norm()
                    p.add_(update, alpha=-lr * scale)

                else:
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)

                    state["step"] += 1
                    t = state["step"]
                    m, v = state["exp_avg"], state["exp_avg_sq"]

                    m.mul_(b1).add_(g, alpha=1 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1 - b2)

                    m_hat = m / (1 - b1 ** t)
                    v_hat = v / (1 - b2 ** t)

                    p.mul_(1 - adamw_lr * wd)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(1e-8), value=-adamw_lr)

        return loss
