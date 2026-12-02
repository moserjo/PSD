# PSD

Code and data to reproduce the figures of the paper "Resolving positive-semidefiniteness in physics-informed kernels for scientific machine learning". Each experiment folder
computes kernels and eigenvalues with the PCGP package and stores them in
`results/*.npz`; `make_graphs.ipynb` turns those into the figures in `graphs/`.

## Requirements

Python 3, `torch`, `gpytorch`, `numpy`, `scipy`, `sympy`, `einops`, `matplotlib`,
and the [PCGP](../PCGP) package (https://github.com/moserjo/PCGP)

## Layout

| Path | Contents |
|---|---|
| `Schroedinger_Well/`, `Diffusion/`, `Waves/` | One PDE example each. `problem_setup.py` writes `data.npz`; `writing_kernel.py` generates the kernel module (`Schroedinger.py`, `Diffusion.py`, `Waves.py`); `main.py` (float64) and `main_lessprecise.py` (float32) write `results/result_l<ℓ>[_lp].npz` for each lengthscale ℓ. |
| `Bessel/` | Bessel-function example. `main.py` writes `vanilla.npz`, `prior.npz`, `posterior.npz`; `bessel_noiseless.py` writes `noiseless.npz`. `Bessel.py`/`Vanilla.py` are generated kernel modules. |
| `training.py` | Shared training loop (used by `Bessel/main.py`). |
| `make_graphs.ipynb` | Produces every figure in `graphs/` from the `results/` files. Run from the repository root. |

## Reproducing

```bash
python Diffusion/problem_setup.py     # only if data.npz should be regenerated
python Diffusion/main.py              # and main_lessprecise.py
# same for Schroedinger_Well/ and Waves/
python Bessel/main.py
python Bessel/bessel_noiseless.py
jupyter notebook make_graphs.ipynb
```

Scripts are run from the repository root or their own folder (paths are relative to the file).
