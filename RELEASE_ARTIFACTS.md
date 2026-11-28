# Files archived with the code on Zenodo (not in git)

The trained weights, prediction arrays (with the test labels) and result files below are archived on **Zenodo**, not committed to the GitHub repository (the repository holds the code, tests, reference data and Table 9 provenance). The Zenodo archive also contains the code at the release tag. Release tag: `v5.0-revision5`; DOI: `10.5281/zenodo.24636137`.

These files let every number, table and figure be recomputed without retraining (`REPRODUCE.md`). Each run folder contains a `manifest.json` with SHA-256 hashes of its files; the archive has a `SHA256SUMS.txt` for every file and a `CODE_SHA256SUMS.txt` for the code files.

| Folder | Purpose | Files | Weights (MB) | Other (MB) | Total (MB) |
|---|---|---|---|---|---|
| `runs/sweep_a/` | 10-seed sweep, run a (reported results: Tables 2-5, Figure 3) | 92 | 137.9 | 0.6 | 138.5 |
| `runs/sweep_b/` | 10-seed sweep, run b (reproducibility tolerance only, Section 3.7) | 92 | 137.9 | 0.6 | 138.5 |
| `runs/seed42_pinned_a/` | Illustrative seed-42 run (Tables 6-8, Figures 4-9) | 8 | 13.8 | 0.1 | 13.9 |
| `runs/seed42_pinned_b/` | Replicate of the illustrative seed-42 run | 8 | 13.8 | 0.1 | 13.9 |
| `runs/seed42_a/` | Earlier seed-42 run, other QR branch (Batch Normalization diagnostic; branch gap) | 8 | 13.8 | 0.1 | 13.9 |
| `runs/seed42_b/` | Replicate of runs/seed42_a | 8 | 13.8 | 0.1 | 13.9 |
| `diagnostics/bn_pinned/` | Batch Normalization statistics on the illustrative seed-42 weights (Limitations) | 4 | 0.0 | 0.0 | 0.0 |
| `diagnostics/bn/` | Batch Normalization diagnostic and recalibrated predictions, runs/seed42_a (Limitations) | 8 | 0.0 | 0.1 | 0.1 |
| `results/` | Summary files from which every manuscript number is generated (incl. Revision 5 files) | 32 | 0.0 | 0.5 | 0.5 |
| **Total** | | 260 | **331.0** | **2.1** | **333.2** |

Without the weight files, the predictions, configurations and results take 2.1 MB; all metrics can be recomputed from predictions alone, while the weight files are needed to re-run inference (for example the MC Dropout comparison or the Batch Normalization diagnostic) and to check the weight-level reproducibility figures.

Not archived: `runs/seed42_unpinned_check_1/` and `_2/` (internal check, bit-identical to `runs/seed42_pinned_a/`) and `diagnostics/seeding/` (seeding diagnostics of Revision 4; not needed for any reported number).
