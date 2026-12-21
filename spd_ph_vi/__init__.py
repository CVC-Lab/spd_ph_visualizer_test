"""
SPD-pH-VI: Sparse Primal-Dual Port-Hamiltonian Variational Inference.
"""
from .spd_ph_vi_core import (
    top_r_threshold,
    project_stiefel_tangent,
    cayley_retract_stiefel,
    subspace_sin2_error,
    select_info_gain_port,
    discover_coupled_sparse_fiber,
    sparse_energy_shell_dp_replay,
    MetriplecticStiefelSolver,
)

__all__ = [
    "top_r_threshold",
    "project_stiefel_tangent",
    "cayley_retract_stiefel",
    "subspace_sin2_error",
    "select_info_gain_port",
    "discover_coupled_sparse_fiber",
    "sparse_energy_shell_dp_replay",
    "MetriplecticStiefelSolver",
]
