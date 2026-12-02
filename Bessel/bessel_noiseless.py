import os
import numpy as np
import torch
import scipy.special
import scipy.linalg
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)

n, amplitude, lengthscale, sigma2 = 1, 1.0, 1.0, 1e-6


def kernel(X1, X2, a=amplitude, l=lengthscale):
    x, y = X1[:, None, 0], X2[None, :, 0]
    i, j = X1[:, None, 1], X2[None, :, 1]
    d = x - y
    e = torch.exp(-d**2 / (2 * l))
    k00 = a * e
    k01 = -a * (l**2 * (n**2 - y**2) - l * d * y + (l - d**2) * y**2) * e / l**2
    k10 = -a * (l**2 * (n**2 - x**2) + l * d * x + (l - d**2) * x**2) * e / l**2
    k11 = a * (l**4 * (n**4 - n**2 * x**2 - n**2 * y**2 + x**2 * y**2)
               + l**3 * d * (n**2 * x - n**2 * y + x**2 * y - x * y**2)
               + l**2 * (l - d**2) * (n**2 * x**2 + n**2 * y**2 - 2 * x**2 * y**2 + x * y)
               - l * (3 * l - d**2) * d**2 * x * y
               + (2 * l**2 - 4 * l * d**2 + (l - d**2)**2) * x**2 * y**2) * e / l**4
    return torch.where(i == 0, torch.where(j == 0, k00, k01), torch.where(j == 0, k10, k11))


def condition(X, Y, Xs):
    K = kernel(X, X) #+ sigma2 * torch.eye(len(X))
    rank = torch.linalg.matrix_rank(K)
    print("rank = ", rank, "shape = ", K.shape)
    keep = torch.arange(len(K))
    if rank < len(K):  # keep only `rank` linearly independent training points
        keep = torch.tensor(scipy.linalg.qr(K.numpy(), pivoting=True)[2][:rank]).sort().values
        X, Y, K = X[keep], Y[keep], K[keep][:, keep]
    Ks = kernel(Xs, X)
    mean = Ks @ torch.linalg.solve(K, Y)
    cov = kernel(Xs, Xs) - Ks @ torch.linalg.solve(K, Ks.T)
    return mean, cov, keep


# training data
train_x_0 = torch.tensor([0, 5.])
train_x_1 = torch.linspace(0, 5, 20)
train_x = torch.cat([train_x_0, train_x_1])
train_i = torch.cat([torch.zeros_like(train_x_0), torch.ones_like(train_x_1)])
X = torch.stack([train_x, train_i], dim=-1)
Y = torch.cat([torch.tensor(scipy.special.jv(n, train_x_0.numpy())), torch.zeros_like(train_x_1)])

# test data
plot_x = torch.linspace(0, 5, 100)
Xs = torch.stack([torch.cat([plot_x, plot_x]),
                  torch.cat([torch.zeros_like(plot_x), torch.ones_like(plot_x)])], dim=-1)

mean, cov, keep = condition(X, Y, Xs)
std = cov.diag().clamp(min=0).sqrt()
N = len(plot_x)
rmse_0 = ((mean[:N] - torch.tensor(scipy.special.jv(n, plot_x.numpy()))) ** 2).mean().sqrt()
rmse_1 = (mean[N:] ** 2).mean().sqrt()
print(f"RMSE task 0 (vs J_{n}): {rmse_0:.3e}, task 1 (vs 0): {rmse_1:.3e}")
piv = X[keep]
piv_0, piv_1 = piv[piv[:, 1] == 0], piv[piv[:, 1] == 1]

gap = 5
log_K = torch.log(abs(cov))
log_K_gap = torch.full((2 * N + gap, 2 * N + gap), torch.nan)
for i in range(2):
    for j in range(2):
        log_K_gap[i * (N + gap):i * (N + gap) + N, j * (N + gap):j * (N + gap) + N] = log_K[i * N:(i + 1) * N, j * N:(j + 1) * N]

lower, upper = mean - 2 * std, mean + 2 * std
test_y_0 = torch.tensor(scipy.special.jv(n, plot_x.numpy()))
Y_piv = Y[keep]
os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)
np.savez_compressed(os.path.join(os.path.dirname(__file__), "results", "noiseless.npz"),
                    K=log_K_gap.numpy(),
                    mean=torch.stack([mean[:N], mean[N:]], dim=-1).numpy(),
                    lower=torch.stack([lower[:N], lower[N:]], dim=-1).numpy(),
                    upper=torch.stack([upper[:N], upper[N:]], dim=-1).numpy(),
                    train_x_0=train_x_0.numpy(),
                    train_y_0=Y[:len(train_x_0)].numpy(),
                    train_x_1=train_x_1.numpy(),
                    train_y_1=Y[len(train_x_0):].numpy(),
                    pivot_x_0=piv_0[:, 0].numpy(),
                    pivot_y_0=Y_piv[piv[:, 1] == 0].numpy(),
                    pivot_x_1=piv_1[:, 0].numpy(),
                    pivot_y_1=Y_piv[piv[:, 1] == 1].numpy(),
                    test_y_0=test_y_0.numpy(),
                    test_y_1=torch.zeros_like(plot_x).numpy(),
                    plot_x=plot_x.numpy())
print("noiseless saved")
