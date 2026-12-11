# Verification inventory

- `results/clo4_dynamic_pilot/checks.json`: cosine-decay and homogeneous-relaxation reduced-limit results; source is `launchers/clo4_dynamic_pilot.py`.
- `results/fenics_clo4_film/`: independent FEM/FVM comparison and exact saved fields.
- `results/clo4_film_accuracy/`: finite-volume resolution and tolerance checks.
- `results/fenics_film_energy/checks.json`: original seven-run verification gate (historical scope).
- `results/fenics_film_energy/n24*/history.csv`: mass, energy, diffusion and viscous dissipation histories.
- `data/mechanism_refinement.csv`: common-coordinate state-swap comparison at 96 and 192 cells.
- `data/all_case_summaries.json`: all archived summaries, including exploratory verification runs; this is NOT the 481-point training table.

Run `python verification/check_archive.py` for integrity, paired-case count, holdout metrics and decomposition closure checks. These checks do not launch a simulation.
