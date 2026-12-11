# Finite-element environment

Archived production case summaries record DOLFINx **0.11.0.post0**. The recorded WSL environment used Python 3.12.3, NumPy 1.26.4 and SciPy 1.11.4. The solver additionally imports UFL, Basix, petsc4py and mpi4py from the compatible DOLFINx stack. Exact versions of every transitive package were not captured; a complete lockfile is therefore not claimed.

Use a compatible Linux DOLFINx environment for new solves. Run serial cases with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python launchers/fenics_film_energy.py --cells 96 --dt 0.0025 --g 0.25 --de 0.316228`; add `--off` for the paired ablation. This command performs a solve and may overwrite the corresponding case directory. Use a separate checkout for regeneration. The provided scan scripts retain their source-hash and verification gates. Do not treat a copied historical gate as verification of a different software environment.
