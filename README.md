# SPD-pH-VI: Sparse Primal-Dual Port-Hamiltonian Variational Inference

Complete Python & WebGL/GLSL source package accompanying the theoretical and algorithmic synthesis of **physics-informed primal-dual / inverse Poisson & port-Hamiltonian manifold optimization** (Chandrajit Bajaj: PILOT, PHAST, C-PHAST) with **high-dimensional sparse, streaming, and differentially private/robust statistical estimation** (Syamantak Kumar).

---

## Package Index & Directory Structure

```text
spd_ph_vi_package/
├── README.md                                    # Package overview, index, quickstart & theory map
├── requirements.txt                             # Python dependencies (numpy, scipy, matplotlib)
├── pyproject.toml                               # Standard Python package configuration
├── figures/
│   ├── SPD_pH_VI_Writeup_Figure.pdf             # Pre-rendered vector writeup figure (4 panels)
│   └── SPD_pH_VI_Writeup_Figure.png             # Pre-rendered 300-DPI raster writeup figure
├── spd_ph_vi/
│   ├── __init__.py                              # Package exports
│   ├── spd_ph_vi_core.py                        # Core SPD-pH-VI solver, Stiefel Cayley integrator,
│   │                                            #   anisotropic R_F damping, PILOT active port & DP replay
│   ├── example1_general_cov_trap.py             # Walkthrough 1 (Conjecture 1): General-covariance trap
│   │                                            #   comparing Diagonal Thresholding, Oja, RTPM & SPD-pH-VI
│   ├── example2_stiefel_kpca_robust_dp.py       # Walkthrough 2 (Open Problem 2 + Heavy-Tailed Robust DP):
│   │                                            #   Overlapping sparse 2-PCA on Stiefel manifold + energy-shell DP
│   ├── generate_writeup_figures.py              # Standalone script generating the 4-panel publication figure
│   └── run_all_benchmarks.py                    # Master CLI test & benchmark runner
└── webgl_studio/
    ├── index.html                               # Self-contained interactive WebGL + Canvas2D Explorer
    ├── css/
    │   └── studio.css                           # Scientific dark-theme responsive layout & HUD styling
    ├── lib/
    │   ├── mini_gl_math.js                      # Zero-dependency 3D matrix, camera, PRNG & Stiefel math library
    │   └── gl_shader_utils.js                   # Zero-dependency WebGL shader compiler, buffer & PNG exporter
    ├── shaders/
    │   └── hamiltonian_field.glsl.js            # GLSL vertex/fragment shaders for Hamiltonian iso-contours,
    │                                            #   3D Brockett-Poisson surface & GPU phase-space particles
    └── js/
        ├── sim_engine.js                        # Real-time metriplectic physics & statistical simulation engine
        └── app.js                               # Interactive UI controller, telemetry charts & figure export
```

---

## Quickstart Guide

### 1. Interactive WebGL Visualization Studio (Zero External Dependencies)
The WebGL studio includes its own supporting matrix/camera and WebGL shader utility libraries in `webgl_studio/lib/`, requiring no internet connection or npm build step.

Run a local static HTTP server from the root of the unzipped folder (or open `webgl_studio/index.html` directly in any modern browser supporting WebGL):

```bash
python3 -m http.server 8080
```
Then open **`http://localhost:8080/webgl_studio/`** in Chrome, Firefox, Edge, or Safari.

**Interactive Capabilities:**
* **Tab 1 — Conjecture 1 (Escaping the General-Covariance Trap):** GPU-rendered particle swarm and live subspace error chart showing how closed-loop PILOT active port probing (`(+,+,+,+)` vs. `(+,-,+,-)`) detects off-diagonal cross-covariance (`0.25` coupled block) amidst `0.90`-variance uncoupled distractors without `d` coordinate restarts, accelerated by anisotropic dissipation `R_F` and oversampled dual hard-thresholding (`r >= s^2`).
* **Tab 2 — Open Problem 2 (Deflation-Free Sparse k-PCA):** Interactive WebGL 3D Brockett-Poisson potential landscape `V(U) = -0.5 Tr(N U^T Sigma U)` over the Stiefel manifold `St(d, k)` alongside an animated coupled mass-spring chain with overlapping normal modes on shared masses `{2, 3}`. Adjust `mu_1 / mu_2` down to `1.00` to observe Grassmannian rotational degeneracy and column support inflation (`6 -> 8`).
* **Tab 3 — Robust & Private Phase-Space Replay:** WebGL GLSL Hamiltonian energy-field shader illustrating how stealth anti-symplectic `alpha`-contamination hides inside the naive Euclidean ball `||x||_2 <= R` while being rejected by the symplectic energy shell `|H(x) - E_bar| <= tau_H`, paired with a live sparse-fiber `(epsilon, delta)`-DP noise power meter (`193x` to `771x` variance reduction).
* **Hi-DPI Figure Export:** Click **Export Writeup PNG (2x DPI)** in the top bar at any frame to save a publication-ready composite figure of the WebGL viewport and telemetry plot.

---

### 2. Python Reference Solvers & Reproducible Benchmarks

Install the scientific Python stack:

```bash
pip install -r requirements.txt
```

Run individual walkthroughs or the complete suite:

```bash
# Run all benchmarks + verify mathematical invariants + regenerate figures
python3 -m spd_ph_vi.run_all_benchmarks

# Run Example 1: General-covariance trap (Conjecture 1)
python3 -m spd_ph_vi.example1_general_cov_trap --d 2000 --s 4 --n 1800

# Run Example 2: Overlapping sparse 2-PCA + heavy-tailed t_5 + alpha-outliers + DP
python3 -m spd_ph_vi.example2_stiefel_kpca_robust_dp --d 1000 --n 2500 --eps 1.0

# Regenerate 4-panel publication PDF & PNG figures
python3 -m spd_ph_vi.generate_writeup_figures --outdir figures
```

---

## Theoretical Mapping to Open Problems

| Module / Shader | Mathematical Mechanism | Open Problem Addressed |
| :--- | :--- | :--- |
| `spd_ph_vi_core.py :: discover_coupled_sparse_fiber` | Closed-loop PILOT off-diagonal cross-covariance contrast (`Delta H_port > 0` on coupled blocks) | **Conjecture 1:** Avoids `O(d)` coordinate restarts (`O(nd^2) -> ~O(nd)` time) |
| `spd_ph_vi_core.py :: MetriplecticStiefelSolver` | Symplectic phase-space momentum `J`, anisotropic damping `R_F`, Cayley retraction `U^T U = I_k`, Brockett weights `N` | **Open Problem 2:** Deflation-free sparse `k`-PCA preserving overlapping sparse supports |
| `spd_ph_vi_core.py :: sparse_energy_shell_dp_replay` | Transcript-fixed JL sketches on sparse fiber `F_t` + symplectic energy-shell outlier filter + FDT dual port noise | **Robust & Private PCA Gap:** Cuts DP noise power by `(r/d)^2` and filters stealth `alpha`-outliers |
