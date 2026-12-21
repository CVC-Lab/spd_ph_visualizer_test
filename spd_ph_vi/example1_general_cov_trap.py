"""
Walkthrough 1 (Conjecture 1): Escaping the General-Covariance Trap Without d Restarts.
"""

import argparse
import time
from typing import Tuple
import numpy as np
from .spd_ph_vi_core import MetriplecticStiefelSolver, subspace_sin2_error, top_r_threshold


def generate_general_cov_data(d: int = 2000, n: int = 1800, s: int = 4, seed: int = 42):
    rng = np.random.default_rng(seed)
    v_true = np.zeros(d, dtype=float)
    v_true[:s] = 1.0 / np.sqrt(float(s))

    z_sig = rng.standard_normal((n, 1))
    X = np.zeros((n, d), dtype=float)
    X[:, :s] = z_sig * (1.0 / np.sqrt(float(s)))

    n_dist = min(496, d - s)
    X[:, s : s + n_dist] = np.sqrt(0.75) * rng.standard_normal((n, n_dist))
    if s + n_dist < d:
        X[:, s + n_dist :] = np.sqrt(0.20) * rng.standard_normal((n, d - s - n_dist))

    return X, v_true


def run_diagonal_thresholding(X: np.ndarray, s: int) -> np.ndarray:
    diag_var = np.mean(X ** 2, axis=0)
    s_hat = np.argsort(diag_var)[-s:]
    X_sub = X[:, s_hat]
    cov_sub = (X_sub.T @ X_sub) / float(X.shape[0])
    _, eigvecs = np.linalg.eigh(cov_sub)
    v_hat = np.zeros(X.shape[1], dtype=float)
    v_hat[s_hat] = eigvecs[:, -1]
    return v_hat


def run_thresholded_oja(X: np.ndarray, s: int, eta: float = 0.04, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n, d = X.shape
    w = rng.standard_normal(d)
    w /= np.linalg.norm(w)
    half = n // 2
    for t in range(half):
        xt = X[t]
        w = w + eta * xt * float(xt @ w)
        w /= np.linalg.norm(w)
    s_hat = np.argsort(np.abs(w))[-s:]
    w_sub = rng.standard_normal(s)
    w_sub /= np.linalg.norm(w_sub)
    for t in range(half, n):
        xt_sub = X[t, s_hat]
        w_sub = w_sub + eta * xt_sub * float(xt_sub @ w_sub)
        w_sub /= np.linalg.norm(w_sub)
    v_hat = np.zeros(d, dtype=float)
    v_hat[s_hat] = w_sub
    return v_hat


def run_rtpm_subset(X_batches, s: int, r_over: int, max_restarts: int = None) -> Tuple[np.ndarray, int]:
    d = X_batches[0].shape[1]
    n_restarts = d if max_restarts is None else min(d, max_restarts)
    candidates = np.eye(d, n_restarts, dtype=float)
    for X_b in X_batches:
        proj = X_b @ candidates
        Y = (X_b.T @ proj) / float(X_b.shape[0])
        candidates = top_r_threshold(Y, r_over, normalize=True)
    # Truncate each candidate to s before full-sample Rayleigh selection (KSTZ26 Alg. 1)
    cand_s = top_r_threshold(candidates, s, normalize=True)
    X_all = np.vstack(X_batches)
    scores = np.sum((X_all @ cand_s) ** 2, axis=0) / float(X_all.shape[0])
    best_u = cand_s[:, int(np.argmax(scores))]
    return best_u, n_restarts


def main():
    parser = argparse.ArgumentParser(description="Walkthrough 1: General-Covariance Trap Benchmark")
    parser.add_argument("--d", type=int, default=2000, help="Ambient dimension d")
    parser.add_argument("--s", type=int, default=4, help="True sparsity s")
    parser.add_argument("--n", type=int, default=1800, help="Total sample count n")
    parser.add_argument("--batches", type=int, default=6, help="Number of fresh mini-batches")
    args = parser.parse_args()

    print("=" * 78)
    print(f"Walkthrough 1 (Conjecture 1): General-Covariance Trap (d={args.d}, s={args.s}, n={args.n})")
    print("True Support Marginal Var = 0.25 (Coupled lambda_1 = 1.0) vs Distractor Var = 0.75 (3x higher than true marginal 0.25)")
    print("=" * 78)

    X, v_true = generate_general_cov_data(d=args.d, n=args.n, s=args.s, seed=7)
    X_batches = np.array_split(X, args.batches)
    r_over = max(20, args.s ** 2 + 4)

    t0 = time.perf_counter()
    v_dt = run_diagonal_thresholding(X, args.s)
    t_dt = time.perf_counter() - t0
    err_dt = subspace_sin2_error(v_dt, v_true)

    t0 = time.perf_counter()
    v_oja = run_thresholded_oja(X, args.s, seed=7)
    t_oja = time.perf_counter() - t0
    err_oja = subspace_sin2_error(v_oja, v_true)

    t0 = time.perf_counter()
    v_rtpm, n_rest = run_rtpm_subset(X_batches, args.s, r_over=r_over)
    t_rtpm = time.perf_counter() - t0
    err_rtpm = subspace_sin2_error(v_rtpm, v_true)

    t0 = time.perf_counter()
    solver = MetriplecticStiefelSolver(
        d=args.d,
        k=1,
        s_target=args.s,
        r_oversample=r_over,
        gamma_on=0.48,
        gamma_off=5.0,
        dt=0.42,
        seed=7,
    )
    v_ph_mat, v_std = solver.fit(X_batches, V_true=v_true[:, None], use_active_port=True)
    t_ph = time.perf_counter() - t0
    v_ph = v_ph_mat[:, 0]
    err_ph = subspace_sin2_error(v_ph, v_true)

    supp_true = set(range(args.s))
    supp_ph = set(np.where(np.abs(v_ph) > 1e-6)[0].tolist())

    print(f"{'Method':<34} | {'sin^2 Error':>12} | {'Runtime (s)':>11} | {'Recovered Support'}")
    print("-" * 78)
    print(f"{'1. Diagonal Thresholding':<34} | {err_dt:12.4f} | {t_dt:11.4f} | {sorted(np.where(np.abs(v_dt)>1e-6)[0].tolist())}")
    print(f"{'2. Thresholded Streaming Oja':<34} | {err_oja:12.4f} | {t_oja:11.4f} | {sorted(np.where(np.abs(v_oja)>1e-6)[0].tolist())}")
    print(f"{f'3. RTPM ({n_rest} coord restarts)':<34} | {err_rtpm:12.4f} | {t_rtpm:11.4f} | {sorted(np.where(np.abs(v_rtpm)>1e-6)[0].tolist())}")
    print(f"{'4. SPD-pH-VI (Active Port + J-R_F)':<34} | {err_ph:12.4f} | {t_ph:11.4f} | {sorted(list(supp_ph))}")
    print("-" * 78)
    print(f"Exact Support Match (SPD-pH-VI): {supp_ph == supp_true}  |  Speedup vs RTPM: {t_rtpm / max(t_ph, 1e-6):.1f}x (at d={args.d})")
    print(f"Entrywise Posterior Std on True Support: {np.round(v_std[:args.s, 0], 4)}")


if __name__ == "__main__":
    main()
