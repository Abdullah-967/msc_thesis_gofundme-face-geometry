# Modelling Results

Curated `config/` and `summary/` artifacts exported from the three canonical 5x5 nested cross-validation sweeps produced by `notebooks/modelling/01_train_and_track.ipynb` (n = 14,478 US campaigns; 12-trial inner-CV Log-Loss tuning; 2,000 within-fold paired bootstrap replicates).

| Folder | Sweep | MLflow parent run ID | Contents |
|---|---|---|---|
| `primary/` | Primary visual ladder (`FS1 -> FS2 -> FS3`, MTCNN) | `044d0fbc01874ae492a310c280dd4b59` | Config, tuning grid, leaderboard, paired contrasts, subgroup contrasts, ROC/PR/calibration/gap plots, post-evaluation 3-cutoff error & subgroup audit, and open-box `PenalizedLogitGAM` mechanisms |
| `detector_scrfd/` | Detector sensitivity (`FS1 -> FS2 -> FS3_SCRFD`, SCRFD-10GF) | `8537b5b271bb4eda93b8efa3fee934b8` | Config, tuning grid, leaderboard, paired contrasts, ROC/PR/calibration/gap plots, and `PenalizedLogitGAM` mechanisms |
| `text_controlled/` | Narrative text control (`FS1+T -> FS2+T -> FS3+T`, frozen BERT PCA-32) | `a5cf3296e3cd41a4bb7a7ec47cad88f2` | Config, tuning grid, leaderboard, paired contrasts, ROC/PR/calibration/gap plots, and `PenalizedLogitGAM` mechanisms |

Local MLflow tracking databases and full per-campaign prediction dumps (`mlruns/`) are excluded via `.gitignore`; running `notebooks/modelling/01_train_and_track.ipynb` recreates them locally.
