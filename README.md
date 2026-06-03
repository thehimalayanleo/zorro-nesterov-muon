# ZorroNesterovMuon

Muon optimizer variant achieving **mean 3240 steps** to val_loss ≤ 3.28 on the [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt) Track 3 benchmark (z=12.308 vs baseline).

GPT-2 124M on FineWeb, single A100-SXM4-80GB.

## Results

| Method | Mean steps to val 3.28 ↓ | z-score |
|---|---|---|
| **ZorroNesterovMuon** | **3240** | **12.308** |
| MuonH (prior best) | 3325 | — |
| Aurora (Tilde Research) | 3175 | — |
| Baseline (Muon) | ~3500 | 0 |

## What is ZorroNesterovMuon?

Three modifications on top of standard Muon:

### 1. Zorro pre-norm

Per-row unit normalization of the momentum buffer before the Newton-Schulz polar step.

Without Zorro, rows with small accumulated gradient norms produce near-zero inputs to the polar factorization, effectively zeroing those neurons' Muon updates. Zorro normalizes each row to unit norm before the NS step, so all rows receive equal-magnitude polar updates throughout training.

```python
def zorro_prenorm(buf):
    row_norms = buf.norm(dim=1, keepdim=True).clamp(min=1e-8)
    return buf / row_norms
```

### 2. True Nesterov extrapolation

Uses `g + mu * buf` (correct lookahead), not the common `lerp(g, buf, mu)` approximation. The difference matters: true Nesterov evaluates the gradient at the projected next iterate.

```python
# True Nesterov (this repo)
g_eff = g + mu * buf

# Common approximation (incorrect)
g_eff = (1 - mu) * g + mu * buf
```

### 3. Split cooldown schedules

Muon LR and AdamW LR have separate independent cosine decay schedules (`muon_cooldown_frac` and `adamw_cooldown_frac`). Muon benefits from a longer cooldown period than AdamW since the polar step interacts differently with LR decay.

## Installation

```bash
git clone https://github.com/thehimalayanleo/zorro-nesterov-muon
cd zorro-nesterov-muon
pip install torch
```

## Usage

```python
from zorro_nesterov_muon import ZorroNesterovMuon

# Standard split: 2D weights get Muon, everything else gets AdamW
muon_params  = [p for n, p in model.named_parameters()
                if p.ndim == 2 and "embed" not in n]
adamw_params = [p for n, p in model.named_parameters()
                if p.ndim != 2 or "embed" in n]

optimizer = ZorroNesterovMuon(
    muon_params=muon_params,
    lr=0.0375,
    momentum=0.95,
    nesterov=True,
    zorro=True,
    adamw_params=adamw_params,
    adamw_lr=3e-4,
    adamw_wd=0.1,
    total_steps=3350,
    muon_cooldown_frac=0.3,
    adamw_cooldown_frac=0.2,
)
```

## Hyperparameters (benchmark config)

```
lr                  = 0.0375
momentum            = 0.95
nesterov            = True
zorro               = True
grad_accum          = 2
muon_cooldown_frac  = 0.3
adamw_cooldown_frac = 0.2
adamw_lr            = 3e-4
adamw_wd            = 0.1
total_steps         = 3350
```

## Plug in HalleyMuon polar step

`ZorroNesterovMuon` accepts a custom `polar_fn`. To combine Zorro + Nesterov with the Halley polar decomposition:

```python
from halley_muon import halley_polar
from zorro_nesterov_muon import ZorroNesterovMuon

optimizer = ZorroNesterovMuon(
    muon_params=muon_params,
    lr=0.0375,
    polar_fn=halley_polar,   # swap in Halley polar factor
    # ...
)
```

## Related

- [HalleyMuon](https://github.com/thehimalayanleo/halleymuon) — degree-5 rational polar decomposition, beats GramMuon T=5
- [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt) — benchmark repository
- [PURSUIT](https://thepursuits.xyz) — sparse recovery methods for optimizer design and mechanistic interpretability

## Citation

```bibtex
@misc{mulay2026zorronesterovmuon,
  title   = {ZorroNesterovMuon: Per-Row Pre-Normalization and True Nesterov for Muon},
  author  = {Mulay, Ajinkya},
  year    = {2026},
  url     = {https://github.com/thehimalayanleo/zorro-nesterov-muon}
}
```
