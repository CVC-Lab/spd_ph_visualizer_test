"""
Master runner script executing both walkthrough benchmarks and figure generation.
"""

from . import example1_general_cov_trap
from . import example2_stiefel_kpca_robust_dp
from . import generate_writeup_figures


def main():
    print("Running SPD-pH-VI Complete Suite...\n")
    example1_general_cov_trap.main()
    print()
    example2_stiefel_kpca_robust_dp.main()
    print()
    generate_writeup_figures.generate_figures("figures")
    print("\nAll benchmarks and writeup figures completed cleanly.")


if __name__ == "__main__":
    main()
