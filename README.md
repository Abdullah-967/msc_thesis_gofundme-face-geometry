# Cover-Photo Face Geometry & GoFundMe Fundraising Success

Reproducible pipeline, derived feature tables, face-detector validation records, and nested cross-validation results for an MSc thesis in Data Science and Society at Tilburg University.

This study tests whether **cover-photo face geometry** improves out-of-sample prediction of whether US GoFundMe campaigns reach their fundraising goal within 30 days (`n = 14,478` campaigns from the MDCC dataset). Features are evaluated along a cumulative ladder—**FS1** (launch-time metadata) → **FS2** (+ generic image descriptors) → **FS3** (+ cover-photo face geometry)—with **FS3 vs. FS2** as the primary contrast.

---

## Study Design at a Glance

- **Cohort (`n = 14,478`):** `14,961` raw MDCC rows → `14,859` unique campaigns (deduplicated by most donations, max raised, latest donation, first row) → `14,568` US campaigns → `14,563` with a cover photo → `14,502` with a goal between \$100 and \$1,000,000 → `14,481` with no pre-launch donation timestamp → `14,478` mapped to the four US Census regions.
- **Target:** `goal_met_30d = 1` if `raised_30d >= goal`, else `0`.
- **Feature Ladder** *(exact column definitions in `data/processed/*_data_dictionary.csv`)*:

| Feature Set | Features | Summary |
|---|---|---|
| **FS1** | 6 | Launch-time metadata: `log_goal`, `category_primary`, `census_region`, `launch_weekend`, `desc_words`, `mean_word_length` (computed from structurally sanitized descriptions) |
| **FS2** | 14 (+8) | FS1 + generic cover-photo descriptors: `img_width`, `img_height`, `img_aspect_ratio`, `img_brightness`, `img_contrast`, `img_saturation`, `img_colorfulness`, `img_sharpness` |
| **FS3** | 22 (+8) | FS2 + cover-photo face geometry (primary detector: MTCNN with 15% padding, score ≥ 0.97): `face_present`, `face_count`, `face_prominence_P`, `face_area_total_ratio`, `face_largest_centeredness`, `face_none`, `face_one`, `face_multi` |

- **Face-Detector Validation (`n = 194`):** A category-stratified development sample of 200 covers (`194` US covers) was human-annotated under a fixed protocol and used to compare MTCNN, SCRFD-10GF, and YuNet across padding and score thresholds without reading the outcome variable.
- **Validation & Modelling Protocol:** Frozen campaign-unique `5×5` nested cross-validation (`data/interim/splits.csv`, jointly stratified across the 10 `category_primary × goal_met_30d` cells) across three model families (`LogisticRegression`, `PenalizedLogitGAM`, `XGBClassifier`), with fold-isolated preprocessing, equal-budget 12-trial inner-CV log-loss tuning, and 2,000 within-fold paired bootstrap replicates for 95% confidence intervals.
- **Canonical Sweeps** *(curated outputs in [`results/`](results/README.md))*:
  1. **Primary (`results/primary/`):** `FS1 → FS2 → FS3` (MTCNN), plus subgroup contrasts, post-evaluation 3-cutoff error/subgroup audits (`0.50`, inner-OOF Max Cohen's $\kappa$, inner-OOF Youden's $J$), and open-box `PenalizedLogitGAM` shape/local decompositions.
  2. **Detector Sensitivity (`results/detector_scrfd/`):** `FS1 → FS2 → FS3_SCRFD` using SCRFD-10GF (`30%` padding, score ≥ 0.60).
  3. **Narrative Text Control (`results/text_controlled/`):** `FS1+T → FS2+T → FS3+T` adding fold-isolated `PCA-32` components of frozen `bert-base-uncased` description embeddings.

---

## Repository Structure

```text
.
├── data/
│   ├── processed/                 # Model-ready FS1, FS2, FS3 tables + data dictionaries (n = 14,478)
│   └── interim/
│       ├── splits.csv             # Frozen 10-stratum 5x5 nested-CV split + dictionary
│       ├── *_audit.csv            # Deduplication and feature-set audit tables
│       ├── fs3_robustness.csv     # SCRFD-10GF sensitivity feature table
│       ├── face_validation/       # 194-cover human reference, SHA-256 receipts, published detector run
│       └── text_encodings/        # SHA-256 manifest for frozen transformer text embeddings
├── models/
│   └── README.md                  # Detector weight download URLs, SHA-256 hashes, and licences
├── notebooks/
│   ├── face_detection/            # 01 reference annotation, 02 detector validation, 03 masked examples
│   ├── features_sets/             # 01 FS1 metadata/target, 02 FS2 generic image, 03 FS3 face geometry
│   └── modelling/                 # 01 5x5 nested-CV training, bootstrap contrasts, audits, GAM mechanisms
├── results/                       # Curated configs, tables, and figures for all three canonical sweeps
├── sample/                        # 200-campaign stratified sample list and source image listing
├── src/                           # Sampling script and standalone paired-bootstrap contrast plotter
├── tools/                         # Standalone frozen text-embedding extractor + 5-fold encoder check
├── env.yaml                       # Conda specification for the modelling environment
└── requirements*.txt              # Pinned pip environments (base, modelling, face detection, text, widgets)
```

---

## Reproducing the Study

### 1. Out of the box (no raw MDCC files required)

Everything needed to inspect results or re-run the Primary and SCRFD modelling sweeps is included in this repository:

- **Browse curated results:** See [`results/README.md`](results/README.md) for leaderboards, paired bootstrap contrasts, subgroup tables, and figures across all three sweeps.
- **Re-run Primary & SCRFD nested-CV modelling:** Install `requirements_modelling.txt` (or `env.yaml`) and execute `notebooks/modelling/01_train_and_track.ipynb` against `data/processed/fs{1,2,3}.csv`, `data/interim/fs3_robustness.csv`, and `data/interim/splits.csv`. Local MLflow runs are written to `mlruns/` (git-ignored).
- **Standalone paired-bootstrap contrast figure:** After running `01_train_and_track.ipynb` to populate local `mlruns/`, `python src/plot_paired_bootstrap_contrast.py --stage tuned --base FS2 --cand FS3` reproduces the paired vs. unpaired contrast plot and verifies exact agreement with logged contrasts.

### 2. Full end-to-end rebuild (requires raw MDCC data & original cover photos)

1. **Obtain raw data:** Download `raw_data.csv` from the MDCC Zenodo record ([doi:10.5281/zenodo.8287320](https://doi.org/10.5281/zenodo.8287320)) into `data/raw/`. Because Zenodo images are face-blurred, request the original unblurred photos from the MDCC authors for academic use and place `<campaign_id>_homepage.jpg` files in `data/raw/cover_images_original/` (body photos `<campaign_id>_description_<k>.jpg` are excluded).
2. **Download face-detector weights:** Follow [`models/README.md`](models/README.md) to place `det_10g.onnx` and `face_detection_yunet_2023mar.onnx` in `models/face_detectors/` and verify their SHA-256 hashes (MTCNN weights ship with `facenet-pytorch`).
3. **Run the pipeline in order** *(notebooks locate the repo root automatically via `.project-root`)*:
   ```bash
   # 1. Stratified 200-campaign development sample
   python src/make_sample.py --n 200 --seed 42

   # 2. Face-detector validation (MODE="replay" re-scores & verifies hashes; MODE="fresh" re-runs detectors)
   jupyter nbconvert --execute --to notebook --inplace notebooks/face_detection/02_face_detection_validation.ipynb

   # 3. Feature sets (set SAMPLE=False for full n = 14,478 cohort; SAMPLE=True for 194-cover dev sample)
   jupyter nbconvert --execute --to notebook --inplace notebooks/features_sets/01_fs1_metadata_target.ipynb
   jupyter nbconvert --execute --to notebook --inplace notebooks/features_sets/02_fs2_generic_image.ipynb
   jupyter nbconvert --execute --to notebook --inplace notebooks/features_sets/03_fs3_face_geometry.ipynb

   # 4. Frozen transformer text embeddings (required only for the Text-Controlled sweep)
   python tools/build_text_encodings.py --mode all

   # 5. 5x5 nested cross-validation modelling & evaluation
   jupyter nbconvert --execute --to notebook --inplace notebooks/modelling/01_train_and_track.ipynb
   ```

---

## Environment Setup

All pipelines were developed and verified on **Python 3.12**. Choose the environment file matching the stage you want to run:

| Stage | Environment File | Install Command |
|---|---|---|
| Modelling & results | `requirements_modelling.txt` / `env.yaml` | `pip install -r requirements_modelling.txt` (or `conda env create -f env.yaml`) |
| Face detection & FS3 | `requirements_face_detection.txt` | `pip install --no-deps -r requirements_face_detection.txt` |
| Text embeddings (`tools/build_text_encodings.py`) | `requirements_text_encoding.txt` | `pip install -r requirements_text_encoding.txt` |
| Base tabular/notebook pins | `requirements.txt` | `pip install -r requirements.txt` |
| Human annotation UI (`01_build_face_reference.ipynb`) | `requirements_reference_annotation.txt` | `pip install -r requirements_reference_annotation.txt` |

---

## Data, Privacy & Licensing

- **Source dataset:** MDCC — Xu, Li & Zhou (CIKM 2023), [doi:10.5281/zenodo.8287320](https://doi.org/10.5281/zenodo.8287320), licensed under **CC BY-NC 4.0**.
- **Excluded from version control:** Raw MDCC tables and original cover photos (`data/raw/`), sanitized campaign text (`data/interim/text_sanitized.csv`, `text_excision_audit.csv`), large embedding parquet caches (`data/interim/text_encodings/*.parquet`; SHA-256 manifest is tracked), pretrained detector weights (`models/face_detectors/`), cover-example images (`notebooks/face_detection/figures/detector_example_*.png`), and local MLflow databases/dumps (`mlruns/`).
- **Licences:** Code (`notebooks/`, `src/`, `tools/`) is released under the **MIT License** ([`LICENSE`](LICENSE)). Derived tables under `data/` and curated outputs under `results/` are shared under **CC BY-NC 4.0** with attribution to MDCC (and non-commercial research-only terms for InsightFace SCRFD-10GF outputs; see [`models/README.md`](models/README.md)).
