# Chemo-viscoelastic constrained film

Research archive for **Viscoelastic memory offsets stress relief from ion redistribution in a constrained swelling film**. Manuscript status: prepared for submission; not a published article. This is a PPy-inspired, substrate-constrained film model with a prescribed insertion–rest protocol.

## Scientific scope

The finite-deformation model combines concentration-dependent swelling, an equilibrium elastic branch, a relaxing branch and mechanical chemical-potential feedback. Paired feedback-on/off calculations use the same constitutive laws and loading; only the mechanical chemical-potential term in transport is disabled in the off calculation. Their computed fields may differ.

The archive contains 481 distinct paired base parameter locations. The concentration-contrast reduction is 1.24–4.52%, while the insertion-window peak-stress reduction is 0.103–1.115%. At fixed g = 0.25, the intermediate sampled De = 0.316228 case shows about 88.6% local cancellation of concentration-associated stress relief by viscous memory. These are conditional simulation results, not experimental calibration.

## Reproduce without launching a PDE solve

```bash
conda env create -f environment.yml
conda activate chemo-viscoelastic-analysis
python verification/check_archive.py
python figures/reproduce.py
python machine_learning/reproduce.py
```

Run the integrity check before regeneration: output files are expected to change when rerunning plotting or fitting in a different environment. Training and verification are small computations; the full FEM scan is not launched by these commands. See `environment_fem.md` before new finite-element solves.

## Contents

| Path | Contents |
|---|---|
| `launchers/` | Production solver, independent FVM code, scan design and analysis |
| `data/` | 481 paired responses, refinement data, field snapshots and provenance |
| `results/` | Selected numerical fields, verification records and original analysis tables |
| `verification/` | Read-only archive checks and verification inventory |
| `machine_learning/` | Refit entry point and split documentation |
| `figures/` | Quantitative paper figures and a reproduction entry point |
| `manuscript_20261211/` | Legacy analysis output path retained for script compatibility; no manuscript |

Six production histories at g = 0.25 and De = 0.1, 0.316228, 1 (both feedback states) are included without temporal reduction. Six refined cases supply exact insertion-endpoint field frames and complete scalar histories. The endpoint selection is documented with original and published hashes in `data/field_selection_provenance.json`. Cross-solver reference fields are also included. The approximately 13.8 GB complete field archive for all cases is **not** included. This repository contains the fields and tables needed for the displayed quantitative figures; it is not the entire development workspace.

The supplied FigureLabs explanatory schematic, unpublished manuscript, author forms, third-party publications, personal paths and failed development experiments are excluded. A DOI has not been assigned; no journal acceptance or Zenodo deposit is claimed.

## License and citation

Code: MIT (`LICENSE`). Numerical data and quantitative figures: CC BY 4.0 (`LICENSE-DATA.md`). Cite the repository using `CITATION.cff` and record the exact commit. The account identifier in that citation identifies this archive's maintainer and does not establish manuscript authorship. Third-party dependencies retain their own licenses.
