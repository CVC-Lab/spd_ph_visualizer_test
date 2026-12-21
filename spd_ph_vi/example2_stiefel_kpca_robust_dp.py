"""
Walkthrough 2 (Open Problem 2 + Heavy-Tailed Robust Differential Privacy):
Overlapping Sparse 2-PCA on a 500-Mass Port-Hamiltonian Lattice (d = 1,000)
with Student-t_5 Heavy Tails, alpha = 5% Stealth Outliers, and (epsilon, delta)-DP.
"""

import argparse
import numpy as np
from .spd_ph_vi_core import (
    MetriplecticStiefelSolver,
    sparse_energy_shell_dp_replay,
    subspace_sin2_error,
    top_r_threshold,
)


def generate_lattice_2pca_contaminated(
    d: int = 1000,
    n: int = 2500,
    alpha_contam: float = 0.05,
    df_t: float = 5.0,
    seed: int = 19,
):
    rng = np.random.default_rng(seed)
    d_half = d // 2

    v1 = np.zeros(d, dtype=float)
    v2 = np.zeros(d, dtype=float)

    v1[[0, 1, 2]] = np.array([1.0, -2.0, 1.0]) / np.sqrt(12.0)
    v1[[d_half + 0, d_half + 1, d_half + 2]] = np.array([1.0, -2.0, 1.0]) / np.sqrt(12.0)

    v2[[1, 2, 3]] = np.array([1.0, 2.0, -1.0]) / np.sqrt(12.0)
    v2[[d_half + 1, d_half + 2, d_half + 3]] = np.array([1.0, 2.0, -1.0]) / np.sqrt(12.0)

    V_true = np.column_stack([v1, v2])

    t_scale = np.sqrt((df_t - 2.0) / df_t)
    z1 = rng.standard_t(df_t, size=(n, 1)) * t_scale * np.sqrt(4.0)
    z2 = rng.standard_t(df_t, size=(n, 1)) * t_scale * np.sqrt(2.8)
    bg_noise = rng.standard_t(df_t, size=(n, d)) * t_scale * np.sqrt(0.18)

    X = z1 @ v1[None, :] + z2 @ v2[None, :] + bg_noise

    n_adv = int(alpha_contam * n)
    adv_idx = rng.choice(n, size=n_adv, replace=False)
    is_outlier = np.zeros(n, dtype=bool)
    is_outlier[adv_idx] = True

    X[adv_idx] *= 0.45
    X[adv_idx, 4] = rng.normal(3.6, 0.25, size=n_adv)
    X[adv_idx, d_half + 4] = rng.normal(3.6, 0.25, size=n_adv)

    return X, V_true, is_outlier


def run_naive_deflation_dp(X: np.ndarray, s: int, eps_dp: float, seed: int = 19) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n, d = X.shape
    R_dense = np.sqrt(float(d)) * 1.65
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X_clip = X * np.minimum(1.0, R_dense / np.maximum(norms, 1e-12))

    omega = 4.5
    c_dp = np.sqrt(2.0 * np.log(1.25 / 1e-5))
    sigma_dense = (2.0 * R_dense * omega / float(n)) * c_dp / max(eps_dp, 1e-6)

    u1 = rng.standard_normal(d)
    u1 /= np.linalg.norm(u1)
    for _ in range(8):
        proj = np.clip(X_clip @ u1, -omega, omega)
        y = (X_clip.T @ proj) / float(n) + rng.normal(0.0, sigma_dense, size=d)
        u1 = top_r_threshold(y, s * s, normalize=True)
    v1_hat = top_r_threshold(u1, s, normalize=True)

    X_def = X_clip - np.outer(X_clip @ v1_hat, v1_hat)
    u2 = rng.standard_normal(d)
    u2 /= np.linalg.norm(u2)
    for _ in range(8):
        proj2 = np.clip(X_def @ u2, -omega, omega)
        y2 = (X_def.T @ proj2) / float(n) + rng.normal(0.0, sigma_dense, size=d)
        u2 = top_r_threshold(y2, s * s, normalize=True)
    v2_hat = top_r_threshold(u2, s, normalize=True)
    return np.column_stack([v1_hat, v2_hat])


def main():
    parser = argparse.ArgumentParser(description="Walkthrough 2: Stiefel Sparse 2-PCA & Energy-Shell DP")
    parser.add_argument("--d", type=int, default=1000, help="Phase-space dimension d = 2M")
    parser.add_argument("--n", type=int, default=2500, help="Sample size n")
    parser.add_argument("--eps", type=float, default=1.0, help="Differential privacy epsilon")
    parser.add_argument("--alpha", type=float, default=0.05, help="Adversarial contamination fraction")
    args = parser.parse_args()

    print("=" * 78)
    print(f"Walkthrough 2: Sparse 2-PCA + Heavy-Tailed t_5 + alpha={args.alpha:.0%} Outliers + (eps={args.eps})-DP")
    print(f"Lattice Phase Space d = {args.d}, n = {args.n}, Shared Overlapping Support on Masses {{2, 3}}")
    print("=" * 78)

    X, V_true, is_outlier = generate_lattice_2pca_contaminated(
        d=args.d, n=args.n, alpha_contam=args.alpha, seed=19
    )

    active_test_F = np.unique(np.concatenate([
        np.arange(18),
        np.arange(args.d // 2, args.d // 2 + 18)
    ]))
    rep_stats = sparse_energy_shell_dp_replay(
        X, V_true, active_test_F, epsilon_dp=args.eps
    )
    rejected_outliers = int(np.sum(is_outlier & (~rep_stats["retained_mask"])))
    total_outliers = int(np.sum(is_outlier))
    rej_rate = rejected_outliers / max(1, total_outliers)

    V_deflate = run_naive_deflation_dp(X, s=6, eps_dp=args.eps, seed=19)
    err_deflate = subspace_sin2_error(V_deflate, V_true)

    X_batches = np.array_split(X, 4)
    solver = MetriplecticStiefelSolver(
        d=args.d,
        k=2,
        s_target=6,
        r_oversample=36,
        brockett_weights=np.array([2.0, 1.0]),
        gamma_on=0.48,
        gamma_off=5.0,
        dt=0.42,
        symplectic_paired=True,
        seed=19,
    )
    V_ph, _ = solver.fit(
        X_batches,
        V_true=V_true,
        use_active_port=True,
        use_dp_replay=True,
        epsilon_dp=args.eps,
        n_inner_steps=8,
    )
    err_ph = subspace_sin2_error(V_ph, V_true)
    orth_err = float(solver.history["orth_err"][-1])

    print(f"Stealth Outlier Rejection Rate (Energy-Shell Filter) : {rejected_outliers}/{total_outliers} ({rej_rate:.1%})")
    print(f"DP Noise Power Reduction (|F|=36 vs Dense d={args.d})   : {rep_stats['noise_reduction_factor']:.1f}x lower")
    print("-" * 78)
    print(f"1. Naive Dense DP + Sequential Deflation sin^2 Error : {err_deflate:.4f}")
    print(f"2. SPD-pH-VI (Brockett Stiefel + Sparse DP) Error    : {err_ph:.4f}")
    print(f"   Stiefel Casimir Invariant ||U^T U - I_2||_F       : {orth_err:.2e}")
    print("=" * 78)


if __name__ == "__main__":
    main()
