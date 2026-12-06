"""Standalone text-embedding extractor and visual-blind 5-fold outer-CV encoder check.

Builds deterministic, row-independent frozen text embeddings from sanitized campaign
descriptions (`data/interim/text_sanitized.csv`, plus raw descriptions for modified
rows) into `data/interim/text_encodings/`, and evaluates candidate encoders across
the 5 frozen 10-stratum outer folds (`outer_fold in {0..4}`, n = 14,478 in
`data/interim/splits.csv`) against base metadata (`data/processed/fs1.csv`) without
loading `fs2.csv` or `fs3.csv`.

Run:
    python tools/build_text_encodings.py --mode all
    python tools/build_text_encodings.py --mode encode --encoders bge_small_en_v15
    python tools/build_text_encodings.py --mode check
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import time
from typing import Any, Literal

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT / "data/raw/raw_data.csv"
DEDUP_AUDIT_PATH = ROOT / "data/interim/dedup_audit.csv"
TEXT_SANITIZED_PATH = ROOT / "data/interim/text_sanitized.csv"
FS1_PATH = ROOT / "data/processed/fs1.csv"
FS1_AUDIT_PATH = ROOT / "data/interim/fs1_audit.csv"
SPLITS_PATH = ROOT / "data/interim/splits.csv"
ENCODINGS_DIR = ROOT / "data/interim/text_encodings"
MANIFEST_PATH = ENCODINGS_DIR / "manifest.json"
CHECK_REPORT_PATH = ENCODINGS_DIR / "text_encoding_check.md"

N_RAW_ROWS = 14_961
N_COHORT = 14_478
N_CV_FOLDS = 5
DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 64
DEFAULT_NUM_THREADS = 4
DEFAULT_PCA_DIMS: tuple[int, ...] = (8, 16, 32)
RANDOM_COSINE_PAIRS = 20_000
TFIDF_MAX_FEATURES = 20_000
INNER_C_GRID: tuple[float, ...] = (1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 0.2, 1.0, 5.0)

ID_COL = "campaign_id"
TARGET_COL = "goal_met_30d"
STORED_NON_FEATURES: tuple[str, ...] = ("goal", "desc_chars")
CATEGORICAL_COLS: tuple[str, ...] = ("category_primary", "census_region")
CATEGORICAL_SCHEMAS: dict[str, list[str]] = {
    "category_primary": ["Animals", "Emergency", "Financial Emergency", "Medical", "Memorial"],
    "census_region": ["Midwest", "Northeast", "South", "West"],
}
BINARY_INDICATOR_COLS: tuple[str, ...] = (
    "launch_weekend",
)

VariantName = Literal["clean_chunked", "clean_trunc", "raw_chunked"]


@dataclass(frozen=True)
class EncoderSpec:
    """Configuration for a frozen pretrained transformer text encoder."""

    key: str
    hf_repo_id: str
    pooling: Literal["cls", "mean"]
    embedding_dim: int
    max_seq_tokens: int
    chunk_overlap_tokens: int
    normalize_l2: bool = True


ENCODER_REGISTRY: dict[str, EncoderSpec] = {
    "bge_small_en_v15": EncoderSpec(
        key="bge_small_en_v15",
        hf_repo_id="BAAI/bge-small-en-v1.5",
        pooling="cls",
        embedding_dim=384,
        max_seq_tokens=512,
        chunk_overlap_tokens=128,
    ),
    "minilm_l6_v2": EncoderSpec(
        key="minilm_l6_v2",
        hf_repo_id="sentence-transformers/all-MiniLM-L6-v2",
        pooling="mean",
        embedding_dim=384,
        max_seq_tokens=256,
        chunk_overlap_tokens=64,
    ),
    "bert_base_uncased": EncoderSpec(
        key="bert_base_uncased",
        hf_repo_id="google-bert/bert-base-uncased",
        pooling="mean",
        embedding_dim=768,
        max_seq_tokens=512,
        chunk_overlap_tokens=128,
    ),
}


@dataclass(frozen=True)
class TextCorpus:
    """Outcome-blind sanitized and raw campaign descriptions aligned on campaign_id."""

    campaign_ids: pd.Series
    is_quarantined: np.ndarray
    text_clean: list[str]
    text_raw: list[str]
    modified_mask: np.ndarray


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file on disk."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}")
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_aligned_corpus(
    sanitized_path: Path = TEXT_SANITIZED_PATH,
    raw_path: Path = RAW_DATA_PATH,
    dedup_audit_path: Path = DEDUP_AUDIT_PATH,
    fs1_path: Path = FS1_PATH,
    fs1_audit_path: Path = FS1_AUDIT_PATH,
    expected_rows: int = N_COHORT,
) -> TextCorpus:
    """Load sanitized and deduplicated raw descriptions sorted by campaign_id without outcomes."""
    san_df = pd.read_csv(
        sanitized_path,
        usecols=[ID_COL, "is_quarantined", "desc_chars_clean", "desc_words_clean", "text_clean"],
    )
    fs1_ids_df = pd.read_csv(fs1_path, usecols=[ID_COL, "desc_chars", "desc_words"])
    audit_df = pd.read_csv(
        fs1_audit_path,
        usecols=[ID_COL, "is_quarantined", "desc_chars_raw", "desc_words_raw"],
    )
    if len(san_df) != expected_rows or len(fs1_ids_df) != expected_rows or len(audit_df) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows across sanitized/fs1/audit tables; "
            f"got {len(san_df)}, {len(fs1_ids_df)}, {len(audit_df)}."
        )

    san_df = san_df.sort_values(ID_COL, kind="mergesort").reset_index(drop=True)
    fs1_ids_df = fs1_ids_df.sort_values(ID_COL, kind="mergesort").reset_index(drop=True)
    audit_df = audit_df.sort_values(ID_COL, kind="mergesort").reset_index(drop=True)

    if not san_df[ID_COL].equals(fs1_ids_df[ID_COL]) or not san_df[ID_COL].equals(audit_df[ID_COL]):
        raise ValueError("campaign_id mismatch across text_sanitized.csv, fs1.csv, and fs1_audit.csv.")
    if not (san_df["desc_words_clean"] == fs1_ids_df["desc_words"]).all():
        raise ValueError("Sanitized word counts do not match fs1.csv desc_words.")
    if san_df["text_clean"].isna().any():
        raise ValueError("Null text_clean encountered in text_sanitized.csv.")

    raw_df = pd.read_csv(raw_path, usecols=[ID_COL, "clean_description"])
    if len(raw_df) != N_RAW_ROWS:
        raise ValueError(f"Expected {N_RAW_ROWS} rows in raw_data.csv, observed {len(raw_df)}.")
    raw_df["source_row"] = np.arange(len(raw_df), dtype=np.int64)

    dedup_df = pd.read_csv(dedup_audit_path, usecols=[ID_COL, "chosen_row"])
    chosen_map = dict(zip(dedup_df[ID_COL].astype(str), dedup_df["chosen_row"].astype(int), strict=True))

    repeat_mask = raw_df[ID_COL].isin(chosen_map)
    kept_raw = pd.concat(
        [
            raw_df.loc[~repeat_mask, [ID_COL, "clean_description"]],
            raw_df.loc[
                repeat_mask & (raw_df["source_row"] == raw_df[ID_COL].map(chosen_map)),
                [ID_COL, "clean_description"],
            ],
        ],
        ignore_index=True,
    )
    if not kept_raw[ID_COL].is_unique:
        raise ValueError("Deduplicated raw description table still contains duplicate campaign_ids.")

    kept_cohort = (
        san_df[[ID_COL]]
        .merge(kept_raw, on=ID_COL, how="left", validate="one_to_one")
        .sort_values(ID_COL, kind="mergesort")
        .reset_index(drop=True)
    )
    if kept_cohort["clean_description"].isna().any():
        raise ValueError("Missing raw clean_description after joining cohort IDs.")

    raw_chars = kept_cohort["clean_description"].str.len().to_numpy()
    raw_words = np.array([len(txt.split()) for txt in kept_cohort["clean_description"]], dtype=np.int64)
    if not np.array_equal(raw_chars, audit_df["desc_chars_raw"].to_numpy()):
        raise ValueError("Deduplicated clean_description character counts diverge from fs1_audit.csv.")
    if not np.array_equal(raw_words, audit_df["desc_words_raw"].to_numpy()):
        raise ValueError("Deduplicated clean_description word counts diverge from fs1_audit.csv.")

    text_clean = san_df["text_clean"].astype(str).tolist()
    text_raw = kept_cohort["clean_description"].astype(str).tolist()
    modified_mask = np.array([c != r for c, r in zip(text_clean, text_raw, strict=True)], dtype=bool)

    return TextCorpus(
        campaign_ids=san_df[ID_COL].copy(),
        is_quarantined=san_df["is_quarantined"].to_numpy(dtype=np.int64),
        text_clean=text_clean,
        text_raw=text_raw,
        modified_mask=modified_mask,
    )


def chunk_token_ids(
    body_token_ids: list[int],
    cls_token_id: int,
    sep_token_id: int,
    max_seq_tokens: int,
    overlap_tokens: int,
    truncate_only: bool = False,
) -> list[list[int]]:
    """Split subword token IDs into [CLS] ... [SEP] windows via head truncation or overlapping chunks."""
    body_cap = max_seq_tokens - 2
    if body_cap <= 0:
        raise ValueError(f"max_seq_tokens must exceed 2; got {max_seq_tokens}.")
    if overlap_tokens < 0 or overlap_tokens >= body_cap:
        raise ValueError(f"overlap_tokens ({overlap_tokens}) must be in [0, {body_cap - 1}].")

    if truncate_only or len(body_token_ids) <= body_cap:
        return [[cls_token_id, *body_token_ids[:body_cap], sep_token_id]]

    stride = body_cap - overlap_tokens
    windows: list[list[int]] = []
    start = 0
    while start < len(body_token_ids):
        end = start + body_cap
        windows.append([cls_token_id, *body_token_ids[start:end], sep_token_id])
        if end >= len(body_token_ids):
            break
        start += stride
    return windows


def _encode_texts_both_modes(
    texts: list[str],
    spec: EncoderSpec,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_threads: int = DEFAULT_NUM_THREADS,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Encode texts in one pass returning (chunked_embeddings, trunc_embeddings, diagnostics)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(num_threads)
    t0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(spec.hf_repo_id, use_fast=True)
    model = AutoModel.from_pretrained(spec.hf_repo_id)
    model.eval()

    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    if cls_id is None or sep_id is None:
        raise ValueError(f"Tokenizer for {spec.hf_repo_id} lacks cls_token_id or sep_token_id.")

    tokenized = tokenizer(
        texts,
        add_special_tokens=False,
        truncation=False,
        return_attention_mask=False,
        verbose=False,
    )["input_ids"]

    n_docs = len(texts)
    raw_seq_lens = np.array([len(ids) + 2 for ids in tokenized], dtype=np.int64)

    flat_windows: list[list[int]] = []
    flat_doc_idx: list[int] = []
    flat_chunk_idx: list[int] = []
    flat_content_weights: list[float] = []
    chunks_per_doc = np.zeros(n_docs, dtype=np.int64)

    for doc_i, body_ids in enumerate(tokenized):
        wins = chunk_token_ids(
            body_token_ids=body_ids,
            cls_token_id=int(cls_id),
            sep_token_id=int(sep_id),
            max_seq_tokens=spec.max_seq_tokens,
            overlap_tokens=spec.chunk_overlap_tokens,
            truncate_only=False,
        )
        chunks_per_doc[doc_i] = len(wins)
        for ch_i, win in enumerate(wins):
            flat_windows.append(win)
            flat_doc_idx.append(doc_i)
            flat_chunk_idx.append(ch_i)
            flat_content_weights.append(float(max(1, len(win) - 2)))

    n_windows = len(flat_windows)
    order = sorted(range(n_windows), key=lambda idx: len(flat_windows[idx]))
    win_embeddings = np.empty((n_windows, spec.embedding_dim), dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, n_windows, batch_size):
            batch_indices = order[start : start + batch_size]
            max_len = max(len(flat_windows[i]) for i in batch_indices)
            bsz = len(batch_indices)

            input_ids = torch.full((bsz, max_len), fill_value=int(pad_id), dtype=torch.long)
            attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
            for row_j, win_i in enumerate(batch_indices):
                seq = flat_windows[win_i]
                seq_len = len(seq)
                input_ids[row_j, :seq_len] = torch.tensor(seq, dtype=torch.long)
                attention_mask[row_j, :seq_len] = 1

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            hidden = outputs.last_hidden_state

            if spec.pooling == "cls":
                pooled = hidden[:, 0, :]
            elif spec.pooling == "mean":
                mask_f = attention_mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
            else:
                raise ValueError(f"Unsupported pooling mode: {spec.pooling}")

            if hidden.shape[-1] != spec.embedding_dim:
                raise ValueError(
                    f"Expected dim {spec.embedding_dim} from {spec.hf_repo_id}, got {hidden.shape[-1]}."
                )

            if spec.normalize_l2:
                pooled = F.normalize(pooled, p=2.0, dim=1)

            pooled_np = pooled.cpu().numpy().astype(np.float32, copy=False)
            for row_j, win_i in enumerate(batch_indices):
                win_embeddings[win_i] = pooled_np[row_j]

    chunked_accum = np.zeros((n_docs, spec.embedding_dim), dtype=np.float64)
    weight_accum = np.zeros(n_docs, dtype=np.float64)
    trunc_out = np.zeros((n_docs, spec.embedding_dim), dtype=np.float32)

    for win_i in range(n_windows):
        doc_i = flat_doc_idx[win_i]
        ch_i = flat_chunk_idx[win_i]
        w = flat_content_weights[win_i]
        vec = win_embeddings[win_i]
        chunked_accum[doc_i] += w * vec.astype(np.float64)
        weight_accum[doc_i] += w
        if ch_i == 0:
            trunc_out[doc_i] = vec

    chunked_mean = chunked_accum / np.maximum(weight_accum[:, None], 1.0)
    if spec.normalize_l2:
        norms = np.linalg.norm(chunked_mean, axis=1, keepdims=True)
        chunked_mean = chunked_mean / np.maximum(norms, 1e-12)
    chunked_out = chunked_mean.astype(np.float32)

    if np.isnan(chunked_out).any() or np.isnan(trunc_out).any():
        raise RuntimeError(f"NaN encountered in {spec.key} embeddings.")

    elapsed_s = time.perf_counter() - t0
    commit_hash = getattr(model.config, "_commit_hash", None) or "unknown"
    long_mask = raw_seq_lens > spec.max_seq_tokens
    if long_mask.any():
        long_cos = np.sum(chunked_out[long_mask] * trunc_out[long_mask], axis=1)
        mean_long_cos = float(np.mean(long_cos))
        min_long_cos = float(np.min(long_cos))
    else:
        mean_long_cos = 1.0
        min_long_cos = 1.0

    diagnostics: dict[str, Any] = {
        "encoder_key": spec.key,
        "hf_repo_id": spec.hf_repo_id,
        "hf_commit_hash": str(commit_hash),
        "pooling": spec.pooling,
        "embedding_dim": spec.embedding_dim,
        "max_seq_tokens": spec.max_seq_tokens,
        "chunk_overlap_tokens": spec.chunk_overlap_tokens,
        "n_docs": n_docs,
        "n_windows": n_windows,
        "elapsed_seconds": round(elapsed_s, 3),
        "docs_per_second": round(n_docs / max(elapsed_s, 1e-9), 2),
        "tokens_median": float(np.median(raw_seq_lens)),
        "tokens_p75": float(np.percentile(raw_seq_lens, 75)),
        "tokens_p95": float(np.percentile(raw_seq_lens, 95)),
        "tokens_max": int(raw_seq_lens.max()),
        "exceed_256_count": int((raw_seq_lens > 256).sum()),
        "exceed_256_share": round(float((raw_seq_lens > 256).mean()), 6),
        "exceed_512_count": int((raw_seq_lens > 512).sum()),
        "exceed_512_share": round(float((raw_seq_lens > 512).mean()), 6),
        "exceed_model_cap_count": int(long_mask.sum()),
        "exceed_model_cap_share": round(float(long_mask.mean()), 6),
        "max_chunks_for_single_doc": int(chunks_per_doc.max()),
        "long_doc_chunk_vs_trunc_cosine_mean": round(mean_long_cos, 6),
        "long_doc_chunk_vs_trunc_cosine_min": round(min_long_cos, 6),
    }
    return chunked_out, trunc_out, diagnostics


def encode_texts(
    texts: list[str],
    spec: EncoderSpec,
    batch_size: int = DEFAULT_BATCH_SIZE,
    truncate_only: bool = False,
    num_threads: int = DEFAULT_NUM_THREADS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run deterministic CPU forward passes, pool windows weighted by token count, and L2-normalize."""
    chunked_out, trunc_out, diag = _encode_texts_both_modes(
        texts=texts,
        spec=spec,
        batch_size=batch_size,
        num_threads=num_threads,
    )
    return (trunc_out if truncate_only else chunked_out), diag


def _embedding_columns(dim: int) -> list[str]:
    return [f"emb_{i:03d}" for i in range(dim)]


def save_or_verify_embeddings(
    campaign_ids: pd.Series,
    embeddings: np.ndarray,
    spec: EncoderSpec,
    variant: VariantName,
    diagnostics: dict[str, Any],
    out_dir: Path = ENCODINGS_DIR,
) -> Path:
    """Write float32 Parquet embeddings and update the SHA-256 manifest, verifying parity if present."""
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / f"{spec.key}_{variant}.parquet"

    if len(campaign_ids) != embeddings.shape[0] or embeddings.shape[1] != spec.embedding_dim:
        raise ValueError(
            f"Shape mismatch saving {parquet_path.name}: ids={len(campaign_ids)}, shape={embeddings.shape}."
        )

    emb_cols = _embedding_columns(spec.embedding_dim)
    out_df = pd.concat(
        [
            pd.DataFrame({ID_COL: campaign_ids.astype(str).to_numpy()}),
            pd.DataFrame(embeddings.astype(np.float32, copy=False), columns=emb_cols),
        ],
        axis=1,
    )

    if parquet_path.is_file():
        existing_df = pd.read_parquet(parquet_path)
        if list(existing_df.columns) != list(out_df.columns) or not existing_df[ID_COL].equals(out_df[ID_COL]):
            raise ValueError(f"Existing {parquet_path} schema or campaign_id order differs; refusing silent overwrite.")
        max_abs_diff = float(np.max(np.abs(existing_df[emb_cols].to_numpy() - out_df[emb_cols].to_numpy())))
        if max_abs_diff > 1e-5:
            raise ValueError(
                f"Existing {parquet_path} differs from freshly computed embeddings (max_abs_diff={max_abs_diff:.3e})."
            )
    else:
        out_df.to_parquet(parquet_path, index=False, engine="pyarrow", compression="snappy")

    manifest: dict[str, Any] = {}
    if MANIFEST_PATH.is_file():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    manifest.setdefault(
        "environment",
        {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "torch": __import__("torch").__version__,
            "transformers": __import__("transformers").__version__,
            "sklearn": __import__("sklearn").__version__,
        },
    )
    manifest["inputs"] = {
        "text_sanitized_csv": {
            "path": TEXT_SANITIZED_PATH.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(TEXT_SANITIZED_PATH),
        },
        "raw_data_csv": {
            "path": RAW_DATA_PATH.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(RAW_DATA_PATH),
        },
        "dedup_audit_csv": {
            "path": DEDUP_AUDIT_PATH.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(DEDUP_AUDIT_PATH),
        },
        "fs1_csv": {
            "path": FS1_PATH.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(FS1_PATH),
        },
    }
    artifacts = manifest.setdefault("artifacts", {})
    artifacts[f"{spec.key}_{variant}"] = {
        "file": parquet_path.relative_to(ROOT).as_posix(),
        "sha256": sha256_file(parquet_path),
        "rows": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
        "variant": variant,
        "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "diagnostics": diagnostics,
    }
    with MANIFEST_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    return parquet_path


def load_saved_embeddings(spec: EncoderSpec, variant: VariantName, out_dir: Path = ENCODINGS_DIR) -> np.ndarray:
    """Load cached float32 embeddings from Parquet and assert shape and non-nullness."""
    parquet_path = out_dir / f"{spec.key}_{variant}.parquet"
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Cached embedding file not found: {parquet_path}. Run --mode encode first.")
    df = pd.read_parquet(parquet_path)
    emb_cols = _embedding_columns(spec.embedding_dim)
    if len(df) != N_COHORT or list(df.columns) != [ID_COL, *emb_cols]:
        raise ValueError(f"Unexpected schema or row count in {parquet_path}.")
    arr = df[emb_cols].to_numpy(dtype=np.float32, copy=True)
    if np.isnan(arr).any():
        raise ValueError(f"Null/NaN values found in {parquet_path}.")
    return arr


def load_nested_outer_frame(
    fs1_path: Path = FS1_PATH,
    splits_path: Path = SPLITS_PATH,
    expected_full_rows: int = N_COHORT,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load FS1 predictors, binary target, and 5-fold outer_fold indices across all 14,478 campaigns."""
    splits_df = pd.read_csv(splits_path)
    fs1_df = pd.read_csv(fs1_path)
    if len(splits_df) != expected_full_rows or len(fs1_df) != expected_full_rows:
        raise ValueError("Row count mismatch in splits.csv or fs1.csv.")

    splits_df = splits_df.sort_values(ID_COL, kind="mergesort").reset_index(drop=True)
    fs1_df = fs1_df.sort_values(ID_COL, kind="mergesort").reset_index(drop=True)
    if not splits_df[ID_COL].equals(fs1_df[ID_COL]):
        raise ValueError("campaign_id alignment mismatch between splits.csv and fs1.csv.")
    if "outer_fold" not in splits_df.columns:
        raise KeyError("splits.csv lacks 'outer_fold'; run 01_train_and_track.ipynb to generate nested splits.")

    non_inputs = {ID_COL, TARGET_COL, *STORED_NON_FEATURES}
    feature_cols = [c for c in fs1_df.columns if c not in non_inputs]
    fs1_features = fs1_df[feature_cols].reset_index(drop=True)
    y_all = fs1_df[TARGET_COL].to_numpy(dtype=np.int64)
    outer_folds = splits_df["outer_fold"].to_numpy(dtype=np.int64)

    if set(outer_folds.tolist()) != set(range(N_CV_FOLDS)):
        raise ValueError(f"Unexpected outer_fold values in splits.csv: {sorted(set(outer_folds.tolist()))}")
    return fs1_features, y_all, outer_folds


def compute_intrinsic_diagnostics(
    embeddings: np.ndarray,
    categories_series: pd.Series,
    pca_dims: tuple[int, ...] = DEFAULT_PCA_DIMS,
    n_pairs: int = RANDOM_COSINE_PAIRS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute random-pair cosine anisotropy, PCA variance shares, and 5-fold category separability."""
    rng = np.random.default_rng(seed)
    n = embeddings.shape[0]
    idx_a = rng.integers(0, n, size=n_pairs)
    idx_b = (idx_a + rng.integers(1, n, size=n_pairs)) % n

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    unit_emb = embeddings / np.maximum(norms, 1e-12)
    pair_cos = np.sum(unit_emb[idx_a] * unit_emb[idx_b], axis=1)

    max_k = max(max(pca_dims), 64)
    pca = PCA(n_components=max_k, random_state=seed)
    pca.fit(embeddings.astype(np.float64))
    cum_var = np.cumsum(pca.explained_variance_ratio_)

    # Outcome-blind 5-fold linear probe predicting nominal campaign category from text embeddings alone
    skf = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=seed)
    cat_codes = categories_series.astype("category").cat.codes.to_numpy()
    cat_acc_folds: list[float] = []
    for tr_idx, va_idx in skf.split(embeddings, cat_codes):
        clf = Pipeline(
            [
                ("scale", StandardScaler()),
                ("lr", LogisticRegression(C=1.0, max_iter=1_000, random_state=seed)),
            ]
        )
        clf.fit(embeddings[tr_idx], cat_codes[tr_idx])
        preds = clf.predict(embeddings[va_idx])
        cat_acc_folds.append(float(np.mean(preds == cat_codes[va_idx])))

    out: dict[str, Any] = {
        "dim": int(embeddings.shape[1]),
        "random_pair_cosine_mean": round(float(np.mean(pair_cos)), 4),
        "random_pair_cosine_sd": round(float(np.std(pair_cos, ddof=1)), 4),
        "top1_singular_var_share": round(float(pca.explained_variance_ratio_[0]), 4),
        "category_probe_acc_5f": round(float(np.mean(cat_acc_folds)), 4),
    }
    for k in (*pca_dims, 64):
        out[f"pca_var_{k}"] = round(float(cum_var[k - 1]), 4)
    return out


def _build_fs1_preprocessor(feature_cols: list[str], model_family: Literal["logreg", "xgb"]) -> ColumnTransformer:
    cat_cols = [c for c in feature_cols if c in CATEGORICAL_COLS]
    if model_family == "logreg":
        bin_cols = [c for c in feature_cols if c in BINARY_INDICATOR_COLS and c not in cat_cols]
        cont_cols = [c for c in feature_cols if c not in set(cat_cols) | set(bin_cols)]
        return ColumnTransformer(
            transformers=[
                (
                    "cat",
                    OneHotEncoder(
                        categories=[CATEGORICAL_SCHEMAS[c] for c in cat_cols],
                        drop="first",
                        sparse_output=False,
                        dtype=np.float64,
                    ),
                    cat_cols,
                ),
                ("bin", "passthrough", bin_cols),
                ("cont", StandardScaler(), cont_cols),
            ],
            remainder="drop",
        )
    num_cols = [c for c in feature_cols if c not in cat_cols]
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    categories=[CATEGORICAL_SCHEMAS[c] for c in cat_cols],
                    handle_unknown="error",
                    sparse_output=False,
                    dtype=np.float64,
                ),
                cat_cols,
            ),
            ("num", "passthrough", num_cols),
        ],
        remainder="drop",
    )


def _fit_score_classifier(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    model_family: Literal["logreg", "xgb"],
    seed: int,
    logreg_c: float = 1.0,
) -> np.ndarray:
    if model_family == "logreg":
        clf = LogisticRegression(C=logreg_c, solver="lbfgs", max_iter=2_000, random_state=seed)
    else:
        clf = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            min_child_weight=1.0,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            reg_alpha=0.0,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=DEFAULT_NUM_THREADS,
            random_state=seed,
        )
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_va)[:, 1]


def _select_inner_c_and_oof_logit(
    T_tr: Any,
    y_tr: np.ndarray,
    T_va: Any,
    seed: int,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Select L2 C on 4-fold inner CV of T_tr and return (best_c, inner_oof_logit, val_logit)."""
    inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    best_c = 1.0
    best_auc = -1.0
    best_oof_prob: np.ndarray | None = None

    for c_val in INNER_C_GRID:
        clf = LogisticRegression(C=c_val, solver="lbfgs", max_iter=1_500, random_state=seed)
        oof_prob = cross_val_predict(clf, T_tr, y_tr, cv=inner_skf, method="predict_proba")[:, 1]
        auc = float(roc_auc_score(y_tr, oof_prob))
        if auc > best_auc:
            best_auc = auc
            best_c = c_val
            best_oof_prob = oof_prob

    assert best_oof_prob is not None
    refit = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1_500, random_state=seed)
    refit.fit(T_tr, y_tr)
    val_prob = refit.predict_proba(T_va)[:, 1]

    eps = 1e-6
    tr_clipped = np.clip(best_oof_prob, eps, 1.0 - eps)
    va_clipped = np.clip(val_prob, eps, 1.0 - eps)
    tr_logit = np.log(tr_clipped / (1.0 - tr_clipped)).reshape(-1, 1)
    va_logit = np.log(va_clipped / (1.0 - va_clipped)).reshape(-1, 1)
    return best_c, tr_logit, va_logit


def _select_joint_c(
    X_fs1_tr: np.ndarray,
    T_tr: Any,
    y_tr: np.ndarray,
    seed: int,
) -> float:
    """Select L2 C on 4-fold inner CV for the joint [FS1, unit-norm T] matrix."""
    from scipy import sparse

    if sparse.issparse(T_tr):
        X_joint = sparse.hstack([sparse.csr_matrix(X_fs1_tr), T_tr], format="csr")
    else:
        X_joint = np.hstack([X_fs1_tr, T_tr])

    inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    best_c = 1.0
    best_auc = -1.0
    for c_val in (0.05, 0.2, 0.5, 1.0, 2.5, 5.0):
        clf = LogisticRegression(C=c_val, solver="lbfgs", max_iter=1_500, random_state=seed)
        oof_prob = cross_val_predict(clf, X_joint, y_tr, cv=inner_skf, method="predict_proba")[:, 1]
        auc = float(roc_auc_score(y_tr, oof_prob))
        if auc > best_auc:
            best_auc = auc
            best_c = c_val
    return best_c


def _summarize_cv_predictions(
    spec_id: str,
    encoder_label: str,
    representation: str,
    model_family: str,
    cohort_slice: str,
    y: np.ndarray,
    folds: np.ndarray,
    oof_probs: np.ndarray,
    base_fold_aucs: np.ndarray,
) -> dict[str, Any]:
    fold_aucs = np.array(
        [roc_auc_score(y[folds == f], oof_probs[folds == f]) for f in range(N_CV_FOLDS)],
        dtype=np.float64,
    )
    deltas = fold_aucs - base_fold_aucs
    delta_se = float(np.std(deltas, ddof=1) / np.sqrt(N_CV_FOLDS))
    return {
        "spec_id": spec_id,
        "cohort_slice": cohort_slice,
        "encoder": encoder_label,
        "representation": representation,
        "model_family": model_family,
        "auroc_mean": round(float(np.mean(fold_aucs)), 5),
        "auroc_sd": round(float(np.std(fold_aucs, ddof=1)), 5),
        "delta_vs_fs1": round(float(np.mean(deltas)), 5),
        "delta_se": round(delta_se, 5),
        "folds_pos": int(np.sum(deltas > 0)),
        "oof_pr_auc": round(float(average_precision_score(y, oof_probs)), 5),
        "_fold_aucs": fold_aucs,
        "_oof_probs": oof_probs,
    }


def evaluate_train_cv_candidates(
    fs1_train_df: pd.DataFrame,
    y_train: np.ndarray,
    cv_folds_train: np.ndarray,
    is_quarantined_train: np.ndarray,
    texts_train: list[str],
    train_embeddings: dict[str, np.ndarray],
    pca_dims: tuple[int, ...] = DEFAULT_PCA_DIMS,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Score fold-isolated TF-IDF and neural Block T candidates over FS1 across the 5 outer folds."""
    feature_cols = list(fs1_train_df.columns)
    n_train = len(fs1_train_df)
    rows: list[dict[str, Any]] = []

    # Precompute fold-transformed FS1 matrices for logreg and xgb
    fs1_fold_mats: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"logreg": [], "xgb": []}
    base_oof: dict[str, np.ndarray] = {
        "logreg": np.zeros(n_train, dtype=np.float64),
        "xgb": np.zeros(n_train, dtype=np.float64),
    }
    base_fold_aucs: dict[str, np.ndarray] = {}

    for fam in ("logreg", "xgb"):
        for f in range(N_CV_FOLDS):
            tr_m = cv_folds_train != f
            va_m = cv_folds_train == f
            prep = _build_fs1_preprocessor(feature_cols, fam)
            X_tr = prep.fit_transform(fs1_train_df.loc[tr_m])
            X_va = prep.transform(fs1_train_df.loc[va_m])
            fs1_fold_mats[fam].append((X_tr, X_va))
            base_oof[fam][va_m] = _fit_score_classifier(X_tr, y_train[tr_m], X_va, fam, seed=seed)

        fold_aucs = np.array(
            [roc_auc_score(y_train[cv_folds_train == f], base_oof[fam][cv_folds_train == f]) for f in range(N_CV_FOLDS)],
            dtype=np.float64,
        )
        base_fold_aucs[fam] = fold_aucs
        rows.append(
            _summarize_cv_predictions(
                spec_id=f"fs1_base_{fam}",
                encoder_label="none (FS1 only)",
                representation=f"{len(feature_cols)} metadata features",
                model_family=fam,
                cohort_slice="full_cohort",
                y=y_train,
                folds=cv_folds_train,
                oof_probs=base_oof[fam],
                base_fold_aucs=fold_aucs,
            )
        )

    # 1. Lexical baseline: fold-fitted TF-IDF (1-2 grams) -> inner-OOF L2 logit, full sparse L2 ceiling, and SVD(k)
    tfidf_oof_score_lr = np.zeros(n_train, dtype=np.float64)
    tfidf_oof_score_xgb = np.zeros(n_train, dtype=np.float64)
    tfidf_full_lr = np.zeros(n_train, dtype=np.float64)
    tfidf_svd_oof: dict[tuple[int, str], np.ndarray] = {
        (k, fam): np.zeros(n_train, dtype=np.float64) for k in pca_dims for fam in ("logreg", "xgb")
    }

    from scipy import sparse

    for f in range(N_CV_FOLDS):
        tr_m = cv_folds_train != f
        va_m = cv_folds_train == f
        tr_texts = [texts_train[i] for i in np.flatnonzero(tr_m)]
        va_texts = [texts_train[i] for i in np.flatnonzero(va_m)]

        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.95,
            max_features=TFIDF_MAX_FEATURES,
            sublinear_tf=True,
        )
        T_tr = vec.fit_transform(tr_texts)
        T_va = vec.transform(va_texts)

        _, tr_logit, va_logit = _select_inner_c_and_oof_logit(T_tr, y_train[tr_m], T_va, seed=seed + f)

        # Full sparse FS1 + TF-IDF linear ceiling (joint C selected on [FS1, unit-norm TF-IDF])
        X_fs1_tr, X_fs1_va = fs1_fold_mats["logreg"][f]
        joint_c = _select_joint_c(X_fs1_tr, T_tr, y_train[tr_m], seed=seed + f)
        X_full_tr = sparse.hstack([sparse.csr_matrix(X_fs1_tr), T_tr], format="csr")
        X_full_va = sparse.hstack([sparse.csr_matrix(X_fs1_va), T_va], format="csr")
        clf_full = LogisticRegression(C=joint_c, solver="lbfgs", max_iter=2_000, random_state=seed)
        clf_full.fit(X_full_tr, y_train[tr_m])
        tfidf_full_lr[va_m] = clf_full.predict_proba(X_full_va)[:, 1]

        # 1-col inner-OOF text logit added to FS1
        scaler_1d = StandardScaler()
        s_tr = scaler_1d.fit_transform(tr_logit)
        s_va = scaler_1d.transform(va_logit)
        tfidf_oof_score_lr[va_m] = _fit_score_classifier(
            np.hstack([X_fs1_tr, s_tr]), y_train[tr_m], np.hstack([X_fs1_va, s_va]), "logreg", seed=seed
        )
        X_xgb_tr, X_xgb_va = fs1_fold_mats["xgb"][f]
        tfidf_oof_score_xgb[va_m] = _fit_score_classifier(
            np.hstack([X_xgb_tr, tr_logit]), y_train[tr_m], np.hstack([X_xgb_va, va_logit]), "xgb", seed=seed
        )

        # Unsupervised TruncatedSVD(max_k) sliced to k in pca_dims
        svd = TruncatedSVD(n_components=max(pca_dims), random_state=seed)
        Z_tr_all = svd.fit_transform(T_tr)
        Z_va_all = svd.transform(T_va)
        for k in pca_dims:
            sc_k = StandardScaler()
            Zk_tr_s = sc_k.fit_transform(Z_tr_all[:, :k])
            Zk_va_s = sc_k.transform(Z_va_all[:, :k])
            tfidf_svd_oof[(k, "logreg")][va_m] = _fit_score_classifier(
                np.hstack([X_fs1_tr, Zk_tr_s]), y_train[tr_m], np.hstack([X_fs1_va, Zk_va_s]), "logreg", seed=seed
            )
            tfidf_svd_oof[(k, "xgb")][va_m] = _fit_score_classifier(
                np.hstack([X_xgb_tr, Z_tr_all[:, :k]]),
                y_train[tr_m],
                np.hstack([X_xgb_va, Z_va_all[:, :k]]),
                "xgb",
                seed=seed,
            )

    rows.append(
        _summarize_cv_predictions(
            "tfidf_full_logreg",
            "tfidf_1_2gram",
            "full_20k_tuned_L2",
            "logreg",
            "full_cohort",
            y_train,
            cv_folds_train,
            tfidf_full_lr,
            base_fold_aucs["logreg"],
        )
    )
    rows.append(
        _summarize_cv_predictions(
            "tfidf_oof1_logreg",
            "tfidf_1_2gram",
            "inner_oof_logit_1d",
            "logreg",
            "full_cohort",
            y_train,
            cv_folds_train,
            tfidf_oof_score_lr,
            base_fold_aucs["logreg"],
        )
    )
    rows.append(
        _summarize_cv_predictions(
            "tfidf_oof1_xgb",
            "tfidf_1_2gram",
            "inner_oof_logit_1d",
            "xgb",
            "full_cohort",
            y_train,
            cv_folds_train,
            tfidf_oof_score_xgb,
            base_fold_aucs["xgb"],
        )
    )
    for k in pca_dims:
        for fam in ("logreg", "xgb"):
            rows.append(
                _summarize_cv_predictions(
                    f"tfidf_svd{k}_{fam}",
                    "tfidf_1_2gram",
                    f"svd_{k}",
                    fam,
                    "full_cohort",
                    y_train,
                    cv_folds_train,
                    tfidf_svd_oof[(k, fam)],
                    base_fold_aucs[fam],
                )
            )

    # 2. Neural embedding candidates
    for emb_label, E in train_embeddings.items():
        is_trunc_variant = emb_label.endswith("_trunc")
        full_lr_oof = np.zeros(n_train, dtype=np.float64)
        oof1_lr = np.zeros(n_train, dtype=np.float64)
        oof1_xgb = np.zeros(n_train, dtype=np.float64)
        pca_oof: dict[tuple[int, str], np.ndarray] = {
            (k, fam): np.zeros(n_train, dtype=np.float64) for k in pca_dims for fam in ("logreg", "xgb")
        }

        for f in range(N_CV_FOLDS):
            tr_m = cv_folds_train != f
            va_m = cv_folds_train == f

            E_tr_unit = E[tr_m].astype(np.float64)
            E_va_unit = E[va_m].astype(np.float64)

            X_fs1_tr, X_fs1_va = fs1_fold_mats["logreg"][f]
            joint_c = _select_joint_c(X_fs1_tr, E_tr_unit, y_train[tr_m], seed=seed + f)
            full_lr_oof[va_m] = _fit_score_classifier(
                np.hstack([X_fs1_tr, E_tr_unit]),
                y_train[tr_m],
                np.hstack([X_fs1_va, E_va_unit]),
                "logreg",
                seed=seed,
                logreg_c=joint_c,
            )

            if not is_trunc_variant:
                emb_scaler = StandardScaler()
                E_tr_s = emb_scaler.fit_transform(E_tr_unit)
                E_va_s = emb_scaler.transform(E_va_unit)
                _, tr_logit, va_logit = _select_inner_c_and_oof_logit(E_tr_s, y_train[tr_m], E_va_s, seed=seed + f)
                sc_1d = StandardScaler()
                s_tr = sc_1d.fit_transform(tr_logit)
                s_va = sc_1d.transform(va_logit)
                oof1_lr[va_m] = _fit_score_classifier(
                    np.hstack([X_fs1_tr, s_tr]), y_train[tr_m], np.hstack([X_fs1_va, s_va]), "logreg", seed=seed
                )
                X_xgb_tr, X_xgb_va = fs1_fold_mats["xgb"][f]
                oof1_xgb[va_m] = _fit_score_classifier(
                    np.hstack([X_xgb_tr, tr_logit]), y_train[tr_m], np.hstack([X_xgb_va, va_logit]), "xgb", seed=seed
                )

                pca = PCA(n_components=max(pca_dims), random_state=seed)
                Z_tr_all = pca.fit_transform(E[tr_m].astype(np.float64))
                Z_va_all = pca.transform(E[va_m].astype(np.float64))
                for k in pca_dims:
                    sc_k = StandardScaler()
                    Zk_tr_s = sc_k.fit_transform(Z_tr_all[:, :k])
                    Zk_va_s = sc_k.transform(Z_va_all[:, :k])
                    pca_oof[(k, "logreg")][va_m] = _fit_score_classifier(
                        np.hstack([X_fs1_tr, Zk_tr_s]),
                        y_train[tr_m],
                        np.hstack([X_fs1_va, Zk_va_s]),
                        "logreg",
                        seed=seed,
                    )
                    pca_oof[(k, "xgb")][va_m] = _fit_score_classifier(
                        np.hstack([X_xgb_tr, Z_tr_all[:, :k]]),
                        y_train[tr_m],
                        np.hstack([X_xgb_va, Z_va_all[:, :k]]),
                        "xgb",
                        seed=seed,
                    )

        rows.append(
            _summarize_cv_predictions(
                f"{emb_label}_full_logreg",
                emb_label,
                f"full_{E.shape[1]}d_tuned_L2",
                "logreg",
                "full_cohort",
                y_train,
                cv_folds_train,
                full_lr_oof,
                base_fold_aucs["logreg"],
            )
        )
        if not is_trunc_variant:
            rows.append(
                _summarize_cv_predictions(
                    f"{emb_label}_oof1_logreg",
                    emb_label,
                    "inner_oof_logit_1d",
                    "logreg",
                    "full_cohort",
                    y_train,
                    cv_folds_train,
                    oof1_lr,
                    base_fold_aucs["logreg"],
                )
            )
            rows.append(
                _summarize_cv_predictions(
                    f"{emb_label}_oof1_xgb",
                    emb_label,
                    "inner_oof_logit_1d",
                    "xgb",
                    "full_cohort",
                    y_train,
                    cv_folds_train,
                    oof1_xgb,
                    base_fold_aucs["xgb"],
                )
            )
            for k in pca_dims:
                for fam in ("logreg", "xgb"):
                    rows.append(
                        _summarize_cv_predictions(
                            f"{emb_label}_pca{k}_{fam}",
                            emb_label,
                            f"pca_{k}",
                            fam,
                            "full_cohort",
                            y_train,
                            cv_folds_train,
                            pca_oof[(k, fam)],
                            base_fold_aucs[fam],
                        )
                    )

    # 3. Unquarantined slice check (is_quarantined == 0 across all 5 outer folds) using out-of-fold predictions
    unq_m = is_quarantined_train == 0
    base_unq_fold_aucs = np.array(
        [
            roc_auc_score(y_train[unq_m & (cv_folds_train == f)], base_oof["logreg"][unq_m & (cv_folds_train == f)])
            for f in range(N_CV_FOLDS)
        ],
        dtype=np.float64,
    )
    unq_specs = [
        r
        for r in rows
        if r["cohort_slice"] == "full_cohort"
        and r["model_family"] == "logreg"
        and (r["representation"].startswith("full_") or r["representation"] in ("svd_32", "pca_32"))
        and not r["encoder"].endswith("_trunc")
    ]
    rows.append(
        _summarize_cv_predictions(
            "fs1_base_logreg_unq",
            "none (FS1 only)",
            f"{len(feature_cols)} metadata features",
            "logreg",
            "unquarantined",
            y_train[unq_m],
            cv_folds_train[unq_m],
            base_oof["logreg"][unq_m],
            base_unq_fold_aucs,
        )
    )
    for r in unq_specs:
        if r["encoder"].endswith("_trunc"):
            continue
        rows.append(
            _summarize_cv_predictions(
                f"{r['spec_id']}_unq",
                r["encoder"],
                r["representation"],
                "logreg",
                "unquarantined",
                y_train[unq_m],
                cv_folds_train[unq_m],
                r["_oof_probs"][unq_m],
                base_unq_fold_aucs,
            )
        )

    clean_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    return pd.DataFrame(clean_rows)


def evaluate_long_doc_tail(
    y_train: np.ndarray,
    cv_folds_train: np.ndarray,
    fs1_train_df: pd.DataFrame,
    chunked_emb: np.ndarray,
    trunc_emb: np.ndarray,
    long_mask_train: np.ndarray,
    encoder_label: str,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compare chunked vs. head-truncated embeddings on the long-document subset across the 5 outer folds."""
    feature_cols = list(fs1_train_df.columns)
    n_train = len(y_train)
    oof_chunk = np.zeros(n_train, dtype=np.float64)
    oof_trunc = np.zeros(n_train, dtype=np.float64)

    for f in range(N_CV_FOLDS):
        tr_m = cv_folds_train != f
        va_m = cv_folds_train == f
        prep = _build_fs1_preprocessor(feature_cols, "logreg")
        X_tr = prep.fit_transform(fs1_train_df.loc[tr_m])
        X_va = prep.transform(fs1_train_df.loc[va_m])

        for arr, target_oof in ((chunked_emb, oof_chunk), (trunc_emb, oof_trunc)):
            E_tr = arr[tr_m].astype(np.float64)
            E_va = arr[va_m].astype(np.float64)
            joint_c = _select_joint_c(X_tr, E_tr, y_train[tr_m], seed=seed + f)
            target_oof[va_m] = _fit_score_classifier(
                np.hstack([X_tr, E_tr]), y_train[tr_m], np.hstack([X_va, E_va]), "logreg", seed=seed, logreg_c=joint_c
            )

    tail_y = y_train[long_mask_train]
    tail_chunk_auc = float(roc_auc_score(tail_y, oof_chunk[long_mask_train]))
    tail_trunc_auc = float(roc_auc_score(tail_y, oof_trunc[long_mask_train]))
    cos_sim = np.sum(chunked_emb[long_mask_train] * trunc_emb[long_mask_train], axis=1)
    return {
        "encoder": encoder_label,
        "n_long_train": int(long_mask_train.sum()),
        "share_long_train": round(float(long_mask_train.mean()), 4),
        "cosine_mean": round(float(np.mean(cos_sim)), 4),
        "cosine_p10": round(float(np.percentile(cos_sim, 10)), 4),
        "cosine_min": round(float(np.min(cos_sim)), 4),
        "tail_auroc_trunc": round(tail_trunc_auc, 5),
        "tail_auroc_chunked": round(tail_chunk_auc, 5),
        "tail_delta_chunk_minus_trunc": round(tail_chunk_auc - tail_trunc_auc, 5),
    }


def _paired_bootstrap_delta_auroc(
    y: np.ndarray,
    folds: np.ndarray,
    prob_base: np.ndarray,
    prob_cand: np.ndarray,
    n_boot: int = 2_000,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, int, float, float]:
    """Return 5-fold mean delta AUROC, fold SD, positive-fold count, and 2,000-draw paired bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    fold_deltas: list[float] = []
    boot_delta_sum = np.zeros(n_boot, dtype=np.float64)
    for f in range(N_CV_FOLDS):
        m = folds == f
        y_f = y[m]
        b_f = prob_base[m]
        c_f = prob_cand[m]
        fold_deltas.append(float(roc_auc_score(y_f, c_f) - roc_auc_score(y_f, b_f)))

        n_f = len(y_f)
        boot_idx = rng.integers(0, n_f, size=(n_boot, n_f))
        counts = np.zeros((n_boot, n_f), dtype=np.float64)
        np.add.at(counts, (np.broadcast_to(np.arange(n_boot)[:, None], boot_idx.shape), boot_idx), 1.0)

        for sign, probs in ((-1.0, b_f), (1.0, c_f)):
            order = np.argsort(probs, kind="mergesort")
            p_s = probs[order]
            y_s = y_f[order].astype(np.float64)
            tie_starts = np.r_[0, np.flatnonzero(p_s[1:] != p_s[:-1]) + 1]
            w = counts[:, order]
            pos = np.add.reduceat(w * y_s[None, :], tie_starts, axis=1)
            neg = np.add.reduceat(w * (1.0 - y_s[None, :]), tie_starts, axis=1)
            neg_below = np.cumsum(neg, axis=1) - neg
            aucs = np.sum(pos * (neg_below + 0.5 * neg), axis=1) / (pos.sum(axis=1) * neg.sum(axis=1))
            boot_delta_sum += sign * aucs

    boot_mean_deltas = boot_delta_sum / N_CV_FOLDS
    ci_lo, ci_hi = np.percentile(boot_mean_deltas, [2.5, 97.5])
    return (
        float(np.mean(fold_deltas)),
        float(np.std(fold_deltas, ddof=1)),
        int(sum(d > 0.0 for d in fold_deltas)),
        float(ci_lo),
        float(ci_hi),
    )


def evaluate_word_length_absorption(
    fs1_train_df: pd.DataFrame,
    y_train: np.ndarray,
    cv_folds_train: np.ndarray,
    bert_embeddings: np.ndarray,
    pca_k: int = 32,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate 5-fold mean_word_length absorption under BERT PCA-32 and out-of-fold RidgeCV R^2."""
    cols_all = list(fs1_train_df.columns)
    cols_no_mwl = [c for c in cols_all if c != "mean_word_length"]
    mwl = fs1_train_df["mean_word_length"].to_numpy(dtype=np.float64)
    alphas = np.geomspace(1e-3, 1e4, 15)

    n = len(y_train)
    oof = {k: np.zeros(n, dtype=np.float64) for k in ("fs1", "fs1_no_mwl", "fs1_t", "fs1_t_no_mwl")}
    slopes_fs1: list[float] = []
    slopes_fs1_t: list[float] = []
    r2_768: list[float] = []
    r2_pca: list[float] = []
    r2_cat: list[float] = []

    for f in range(N_CV_FOLDS):
        tr_m = cv_folds_train != f
        va_m = cv_folds_train == f

        prep_all = _build_fs1_preprocessor(cols_all, "logreg")
        X_tr = prep_all.fit_transform(fs1_train_df.loc[tr_m])
        X_va = prep_all.transform(fs1_train_df.loc[va_m])
        mwl_idx = list(prep_all.get_feature_names_out()).index("cont__mean_word_length")

        prep_no = _build_fs1_preprocessor(cols_no_mwl, "logreg")
        Xn_tr = prep_no.fit_transform(fs1_train_df.loc[tr_m])
        Xn_va = prep_no.transform(fs1_train_df.loc[va_m])

        pca = PCA(n_components=pca_k, random_state=seed)
        sc_z = StandardScaler()
        Z_tr = sc_z.fit_transform(pca.fit_transform(bert_embeddings[tr_m].astype(np.float64)))
        Z_va = sc_z.transform(pca.transform(bert_embeddings[va_m].astype(np.float64)))

        lr_fs1 = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2_000, random_state=seed).fit(X_tr, y_train[tr_m])
        oof["fs1"][va_m] = lr_fs1.predict_proba(X_va)[:, 1]
        slopes_fs1.append(float(lr_fs1.coef_[0, mwl_idx]))

        lr_no = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2_000, random_state=seed).fit(Xn_tr, y_train[tr_m])
        oof["fs1_no_mwl"][va_m] = lr_no.predict_proba(Xn_va)[:, 1]

        lr_t = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2_000, random_state=seed).fit(
            np.hstack([X_tr, Z_tr]), y_train[tr_m]
        )
        oof["fs1_t"][va_m] = lr_t.predict_proba(np.hstack([X_va, Z_va]))[:, 1]
        slopes_fs1_t.append(float(lr_t.coef_[0, mwl_idx]))

        lr_t_no = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2_000, random_state=seed).fit(
            np.hstack([Xn_tr, Z_tr]), y_train[tr_m]
        )
        oof["fs1_t_no_mwl"][va_m] = lr_t_no.predict_proba(np.hstack([Xn_va, Z_va]))[:, 1]

        sc_e = StandardScaler()
        E_tr_s = sc_e.fit_transform(bert_embeddings[tr_m].astype(np.float64))
        E_va_s = sc_e.transform(bert_embeddings[va_m].astype(np.float64))
        r2_768.append(float(r2_score(mwl[va_m], RidgeCV(alphas=alphas).fit(E_tr_s, mwl[tr_m]).predict(E_va_s))))

        pca_s = PCA(n_components=pca_k, random_state=seed)
        sc_ps = StandardScaler()
        Zs_tr = sc_ps.fit_transform(pca_s.fit_transform(E_tr_s))
        Zs_va = sc_ps.transform(pca_s.transform(E_va_s))
        r2_pca.append(float(r2_score(mwl[va_m], RidgeCV(alphas=alphas).fit(Zs_tr, mwl[tr_m]).predict(Zs_va))))

        ohe_cat = OneHotEncoder(
            categories=[CATEGORICAL_SCHEMAS["category_primary"]], drop="first", sparse_output=False, dtype=np.float64
        )
        sc_c = StandardScaler()
        C_tr = sc_c.fit_transform(ohe_cat.fit_transform(fs1_train_df.loc[tr_m, ["category_primary"]]))
        C_va = sc_c.transform(ohe_cat.transform(fs1_train_df.loc[va_m, ["category_primary"]]))
        r2_cat.append(float(r2_score(mwl[va_m], RidgeCV(alphas=alphas).fit(C_tr, mwl[tr_m]).predict(C_va))))

    d_no_text = _paired_bootstrap_delta_auroc(y_train, cv_folds_train, oof["fs1_no_mwl"], oof["fs1"], seed=seed)
    d_with_text = _paired_bootstrap_delta_auroc(y_train, cv_folds_train, oof["fs1_t_no_mwl"], oof["fs1_t"], seed=seed)
    return {
        "delta_without_text": d_no_text,
        "delta_with_text": d_with_text,
        "slope_fs1_mean": float(np.mean(slopes_fs1)),
        "slope_fs1_sd": float(np.std(slopes_fs1, ddof=1)),
        "slope_fs1_t_mean": float(np.mean(slopes_fs1_t)),
        "slope_fs1_t_sd": float(np.std(slopes_fs1_t, ddof=1)),
        "r2_bert_768": (float(np.mean(r2_768)), float(np.std(r2_768, ddof=1))),
        "r2_bert_pca32": (float(np.mean(r2_pca)), float(np.std(r2_pca, ddof=1))),
        "r2_category": (float(np.mean(r2_cat)), float(np.std(r2_cat, ddof=1))),
    }


def write_check_report(
    token_stats: dict[str, dict[str, Any]],
    intrinsic_rows: list[dict[str, Any]],
    cv_summary_df: pd.DataFrame,
    long_tail_rows: list[dict[str, Any]],
    raw_vs_clean_stats: list[dict[str, Any]],
    mwl_absorption: dict[str, Any] | None = None,
    manifest_path: Path = MANIFEST_PATH,
    output_path: Path = CHECK_REPORT_PATH,
) -> None:
    """Write LF-normalized Markdown encoder comparison report to data/interim/text_encodings/."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    lines: list[str] = [
        "# Standalone text-encoding benchmark check (generated by `tools/build_text_encodings.py`)",
        "",
        "**Evaluation boundary:** Frozen pretrained embeddings are extracted row-independently from structurally sanitized `text_clean` (`data/interim/text_sanitized.csv`, `n = 14,478` US campaigns) and cached under `data/interim/text_encodings/` with SHA-256 verification (`data/interim/text_encodings/manifest.json`). All predictive, variance, and anisotropy comparisons below run across the 5 frozen 10-stratum outer folds (`outer_fold in {0..4}`, `n = 14,478` in `data/interim/splits.csv`) paired with launch-time metadata (`data/processed/fs1.csv`). Visual feature tables (`fs2.csv`, `fs3.csv`) are never loaded, and all vectorizers, scalers, `PCA`/`TruncatedSVD` projections, and inner-fold L2 regularization parameters fit strictly inside each 4/5 outer training partition (`n = 11,582–11,583`).",
        "",
        "## 1. Subword token-length coverage & CPU extraction throughput (`n = 14,478`)",
        "",
        "| Encoder | HF checkpoint | Pooling | Dim | Max tokens | Overlap | Median tok | P75 tok | P95 tok | Max tok | `> 256` tok | `> 512` tok | `> cap` | Runtime (s) | Docs/s |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, st in token_stats.items():
        lines.append(
            f"| `{key}` | `{st['hf_repo_id']}` | `{st['pooling']}` | {st['embedding_dim']} | "
            f"{st['max_seq_tokens']} | {st['chunk_overlap_tokens']} | {st['tokens_median']:.0f} | "
            f"{st['tokens_p75']:.0f} | {st['tokens_p95']:.0f} | {st['tokens_max']} | "
            f"{st['exceed_256_count']} ({100*st['exceed_256_share']:.1f}%) | "
            f"{st['exceed_512_count']} ({100*st['exceed_512_share']:.1f}%) | "
            f"{st['exceed_model_cap_count']} ({100*st['exceed_model_cap_share']:.1f}%) | "
            f"{st['elapsed_seconds']:.1f} | {st['docs_per_second']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Outcome-blind geometric & category-separability diagnostics (`n = 14,478`)",
            "",
            "Random-pair cosine mean measures embedding-cone anisotropy (values near `0` indicate a well-spread space; values near `1` indicate narrow cone collapse; Li et al., 2020, *EMNLP*, pp. 9121–9123). Category probe accuracy is 5-fold CV accuracy of an L2 logistic classifier predicting the 5-class `category_primary` label from text embeddings alone without campaign outcomes:",
            "",
            "| Encoder (`clean_chunked`) | Dim | Random-pair cosine (mean ± SD) | Top-1 PC var | PCA-8 var | PCA-16 var | PCA-32 var | PCA-64 var | 5-class category accuracy (5f CV) |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in intrinsic_rows:
        lines.append(
            f"| `{row['encoder']}` | {row['dim']} | "
            f"{row['random_pair_cosine_mean']:+.4f} ± {row['random_pair_cosine_sd']:.4f} | "
            f"{100*row['top1_singular_var_share']:.2f}% | {100*row['pca_var_8']:.2f}% | "
            f"{100*row['pca_var_16']:.2f}% | {100*row['pca_var_32']:.2f}% | "
            f"{100*row['pca_var_64']:.2f}% | {100*row['category_probe_acc_5f']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Visual-blind `FS1 + T` 5-fold outer-CV control strength (`n = 14,478`)",
            "",
            "All vectorizers, scalers, `PCA`/`TruncatedSVD` projections, and inner-fold L2 text-propensity scores fit strictly inside each 4/5 outer training partition before scoring the 1/5 outer test fold (`Kapoor & Narayanan, 2023, Patterns, §2.4`). `Δ vs. FS1` is the paired mean AUROC change over the same classifier family's metadata-only `FS1` baseline across the 5 frozen outer folds:",
            "",
            "### 3a. Full-representation linear ceiling & 1-column inner-OOF supervised projection",
            "",
            "| Encoder | Representation | Family | AUROC mean | Fold SD | Δ vs. FS1 | Δ SE | Folds Δ > 0 | OOF PR-AUC |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    main_df = cv_summary_df[cv_summary_df["cohort_slice"] == "full_cohort"]
    ceiling_df = main_df[
        (main_df["encoder"] == "none (FS1 only)")
        | main_df["representation"].str.startswith("full_")
        | (main_df["representation"] == "inner_oof_logit_1d")
    ]
    for _, r in ceiling_df.iterrows():
        lines.append(
            f"| `{r['encoder']}` | `{r['representation']}` | `{r['model_family']}` | "
            f"{r['auroc_mean']:.5f} | {r['auroc_sd']:.5f} | {r['delta_vs_fs1']:+.5f} | "
            f"{r['delta_se']:.5f} | {int(r['folds_pos'])}/5 | {r['oof_pr_auc']:.5f} |"
        )

    lines.extend(
        [
            "",
            "### 3b. Unsupervised fold-fitted `PCA` / `TruncatedSVD` compression (`k in {8, 16, 32}`)",
            "",
            "| Encoder | Representation | Family | AUROC mean | Fold SD | Δ vs. FS1 | Δ SE | Folds Δ > 0 | OOF PR-AUC |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    comp_df = main_df[main_df["representation"].str.startswith(("pca_", "svd_"))]
    for _, r in comp_df.iterrows():
        lines.append(
            f"| `{r['encoder']}` | `{r['representation']}` | `{r['model_family']}` | "
            f"{r['auroc_mean']:.5f} | {r['auroc_sd']:.5f} | {r['delta_vs_fs1']:+.5f} | "
            f"{r['delta_se']:.5f} | {int(r['folds_pos'])}/5 | {r['oof_pr_auc']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Overlapping chunking vs. head truncation on long descriptions (`n = 14,478`)",
            "",
            "Tests whether `1/4`-window overlapping segment pooling (`Dai et al., 2022, Findings of EMNLP, §5.2 p. 7217`) alters embeddings or `FS1 + T` OOF AUROC on the subset of stories exceeding each encoder's single-window token cap:",
            "",
            "| Encoder | Long-story subset (`> cap`) | Cosine(chunk, trunc) mean / P10 / min | Tail AUROC (trunc) | Tail AUROC (chunked) | Tail Δ (chunk - trunc) |",
            "|---|---:|---|---:|---:|---:|",
        ]
    )
    for row in long_tail_rows:
        lines.append(
            f"| `{row['encoder']}` | {row['n_long_train']} ({100*row['share_long_train']:.1f}%) | "
            f"{row['cosine_mean']:.4f} / {row['cosine_p10']:.4f} / {row['cosine_min']:.4f} | "
            f"{row['tail_auroc_trunc']:.5f} | {row['tail_auroc_chunked']:.5f} | "
            f"{row['tail_delta_chunk_minus_trunc']:+.5f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Unquarantined launch-prose check (`is_quarantined == 0`, `n = 12,616`)",
            "",
            "Evaluates full-representation and compressed linear `FS1 + T` lifts strictly on unquarantined descriptions (`is_quarantined == 0`) across the 5 outer folds to check whether encoder rankings depend on quarantined rows vs. untouched launch prose:",
            "",
            "| Encoder | Representation | AUROC mean | Fold SD | Δ vs. FS1 (unquarantined) | Δ SE | Folds Δ > 0 | OOF PR-AUC |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    unq_df = cv_summary_df[cv_summary_df["cohort_slice"] == "unquarantined"]
    for _, r in unq_df.iterrows():
        lines.append(
            f"| `{r['encoder']}` | `{r['representation']}` | {r['auroc_mean']:.5f} | "
            f"{r['auroc_sd']:.5f} | {r['delta_vs_fs1']:+.5f} | {r['delta_se']:.5f} | "
            f"{int(r['folds_pos'])}/5 | {r['oof_pr_auc']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## 6. Sanitized (`text_clean`) vs. raw (`clean_description`) shift on modified campaigns (`n = 574`)",
            "",
            "Across the `14,478`-campaign cohort, `13,904` rows (`96.04%`) have identical `text_clean` and `clean_description` (`cosine = 1.0`). On the `574` structurally excised campaigns:",
            "",
            "| Encoder | Modified rows | Cosine(clean, raw) mean | Median | P10 | Min |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for st in raw_vs_clean_stats:
        lines.append(
            f"| `{st['encoder']}` | {st['n_modified']} | {st['cosine_mean']:.4f} | "
            f"{st['cosine_median']:.4f} | {st['cosine_p10']:.4f} | {st['cosine_min']:.4f} |"
        )

    if mwl_absorption is not None:
        d_nt = mwl_absorption["delta_without_text"]
        d_wt = mwl_absorption["delta_with_text"]
        r768_m, r768_s = mwl_absorption["r2_bert_768"]
        rpca_m, rpca_s = mwl_absorption["r2_bert_pca32"]
        rcat_m, rcat_s = mwl_absorption["r2_category"]
        lines.extend(
            [
                "",
                "## 7. `mean_word_length` absorption & embedding out-of-fold R² (`bert_base_uncased`, `n = 14,478`)",
                "",
                "| Check | Estimate | Spread / 95% CI |",
                "|---|---:|---|",
                f"| Unique `mean_word_length` ΔAUROC without text (`FS1 - [FS1 - mwl]`) | {d_nt[0]:+.4f} ({d_nt[2]}/5 folds) | [{d_nt[3]:+.4f}, {d_nt[4]:+.4f}] |",
                f"| Unique `mean_word_length` ΔAUROC with `BERT PCA-32` (`FS1+T - [FS1+T - mwl]`) | {d_wt[0]:+.4f} ({d_wt[2]}/5 folds) | [{d_wt[3]:+.4f}, {d_wt[4]:+.4f}] |",
                f"| Standardized `mean_word_length` slope in `FS1` | {mwl_absorption['slope_fs1_mean']:+.4f} | ± {mwl_absorption['slope_fs1_sd']:.4f} |",
                f"| Standardized `mean_word_length` slope in `FS1+T` (`BERT PCA-32`) | {mwl_absorption['slope_fs1_t_mean']:+.4f} | ± {mwl_absorption['slope_fs1_t_sd']:.4f} |",
                f"| Out-of-fold `RidgeCV` R² predicting `mean_word_length` from `BERT 768-d` | {r768_m:.4f} | ± {r768_s:.4f} |",
                f"| Out-of-fold `RidgeCV` R² predicting `mean_word_length` from `BERT PCA-32` | {rpca_m:.4f} | ± {rpca_s:.4f} |",
                f"| Out-of-fold `RidgeCV` R² predicting `mean_word_length` from `category_primary` | {rcat_m:.4f} | ± {rcat_s:.4f} |",
            ]
        )

    lines.extend(
        [
            "",
            "## 8. Cached artifact manifest (`data/interim/text_encodings/`)",
            "",
            "| Artifact key | Relative path | Rows | Dim | SHA-256 (first 16 hex) |",
            "|---|---|---:|---:|---|",
        ]
    )
    for art_key, meta in sorted(manifest.get("artifacts", {}).items()):
        lines.append(
            f"| `{art_key}` | `{meta['file']}` | {meta['rows']} | {meta['embedding_dim']} | `{meta['sha256'][:16]}` |"
        )

    lines.extend(
        [
            "",
            "## 9. Regime of validity & blind spots",
            "",
            "- **Regime:** Zero-shot English general-domain encoders evaluated across the `5` frozen 10-stratum outer folds (`n = 14,478` US GoFundMe campaigns, `$100`–`$1,000,000` goals, Oct–Nov 2022 crawl) over `FS1` metadata only (`FS2` and `FS3` unseen); when integrated into `FS1+T -> FS2+T -> FS3+T`, compression (`PCA` / `TruncatedSVD`) and regularization must fit strictly inside each fold without post-hoc selection on visual deltas.",
            "- **Blind spots:** Whole-document pooling averages localized clauses in multi-paragraph appeals, general-purpose embeddings entangle cause semantics with organizer writing fluency, and uncued post-launch rewrites in unquarantined rows remain indistinguishable from launch prose in a single crawl snapshot.",
        ]
    )

    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for standalone text encoding and 5-fold outer-CV encoder evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("all", "encode", "check"),
        default="all",
        help="Run extraction ('encode'), 5-fold outer-CV evaluation ('check'), or both ('all').",
    )
    parser.add_argument(
        "--encoders",
        nargs="+",
        choices=tuple(ENCODER_REGISTRY.keys()),
        default=list(ENCODER_REGISTRY.keys()),
        help="Encoder keys to process.",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-threads", type=int, default=DEFAULT_NUM_THREADS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Execute the requested encoding and/or 5-fold outer-CV evaluation workflow."""
    args = parse_args(argv)
    corpus = load_aligned_corpus()
    n_mod = int(corpus.modified_mask.sum())
    print(f"Aligned corpus verified: n={len(corpus.campaign_ids)}, modified_by_sanitizer={n_mod}")

    selected_specs = [ENCODER_REGISTRY[k] for k in args.encoders]

    if args.mode in ("all", "encode"):
        for spec in selected_specs:
            print(f"[encode] {spec.key} ({spec.hf_repo_id}) on {N_COHORT} sanitized descriptions...")
            chunked_emb, trunc_emb, diag = _encode_texts_both_modes(
                texts=corpus.text_clean,
                spec=spec,
                batch_size=args.batch_size,
                num_threads=args.num_threads,
            )
            p_chunk = save_or_verify_embeddings(corpus.campaign_ids, chunked_emb, spec, "clean_chunked", diag)
            p_trunc = save_or_verify_embeddings(corpus.campaign_ids, trunc_emb, spec, "clean_trunc", diag)

            # Encode only the modified raw descriptions and copy identical rows directly
            raw_emb = chunked_emb.copy()
            mod_indices = np.flatnonzero(corpus.modified_mask)
            mod_texts = [corpus.text_raw[i] for i in mod_indices]
            mod_chunked, _, mod_diag = _encode_texts_both_modes(
                texts=mod_texts,
                spec=spec,
                batch_size=args.batch_size,
                num_threads=args.num_threads,
            )
            raw_emb[mod_indices] = mod_chunked
            raw_diag = {
                **diag,
                "reencoded_modified_rows": int(len(mod_indices)),
                "modified_elapsed_seconds": mod_diag["elapsed_seconds"],
            }
            p_raw = save_or_verify_embeddings(corpus.campaign_ids, raw_emb, spec, "raw_chunked", raw_diag)
            print(
                f"  saved: {p_chunk.name}, {p_trunc.name}, {p_raw.name} | "
                f"{diag['elapsed_seconds']:.1f}s ({diag['docs_per_second']:.1f} docs/s)"
            )

    if args.mode in ("all", "check"):
        if not MANIFEST_PATH.is_file():
            raise FileNotFoundError(f"Missing {MANIFEST_PATH}; run --mode encode first.")
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

        fs1_features, y_all, outer_folds = load_nested_outer_frame()
        is_quar_all = corpus.is_quarantined
        texts_all = corpus.text_clean

        token_stats: dict[str, dict[str, Any]] = {}
        intrinsic_rows: list[dict[str, Any]] = []
        cohort_embeddings: dict[str, np.ndarray] = {}
        long_tail_rows: list[dict[str, Any]] = []
        raw_vs_clean_stats: list[dict[str, Any]] = []

        from transformers import AutoTokenizer

        for spec in selected_specs:
            art_meta = manifest["artifacts"][f"{spec.key}_clean_chunked"]["diagnostics"]
            token_stats[spec.key] = art_meta

            clean_chunked = load_saved_embeddings(spec, "clean_chunked")
            clean_trunc = load_saved_embeddings(spec, "clean_trunc")
            raw_chunked = load_saved_embeddings(spec, "raw_chunked")

            cohort_embeddings[spec.key] = clean_chunked
            cohort_embeddings[f"{spec.key}_trunc"] = clean_trunc

            intr = compute_intrinsic_diagnostics(
                embeddings=clean_chunked,
                categories_series=fs1_features["category_primary"],
            )
            intrinsic_rows.append({"encoder": spec.key, **intr})

            tok = AutoTokenizer.from_pretrained(spec.hf_repo_id, use_fast=True)
            doc_lens = np.array(
                [len(ids) + 2 for ids in tok(texts_all, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]],
                dtype=np.int64,
            )
            long_m = doc_lens > spec.max_seq_tokens
            long_tail_rows.append(
                evaluate_long_doc_tail(
                    y_train=y_all,
                    cv_folds_train=outer_folds,
                    fs1_train_df=fs1_features,
                    chunked_emb=clean_chunked,
                    trunc_emb=clean_trunc,
                    long_mask_train=long_m,
                    encoder_label=spec.key,
                )
            )

            mod_cos = np.sum(clean_chunked[corpus.modified_mask] * raw_chunked[corpus.modified_mask], axis=1)
            raw_vs_clean_stats.append(
                {
                    "encoder": spec.key,
                    "n_modified": int(corpus.modified_mask.sum()),
                    "cosine_mean": round(float(np.mean(mod_cos)), 4),
                    "cosine_median": round(float(np.median(mod_cos)), 4),
                    "cosine_p10": round(float(np.percentile(mod_cos, 10)), 4),
                    "cosine_min": round(float(np.min(mod_cos)), 4),
                }
            )

        print(f"[check] running visual-blind 5-fold outer CV evaluation (n={len(y_all)}; FS2/FS3 unseen)...")
        cv_df = evaluate_train_cv_candidates(
            fs1_train_df=fs1_features,
            y_train=y_all,
            cv_folds_train=outer_folds,
            is_quarantined_train=is_quar_all,
            texts_train=texts_all,
            train_embeddings=cohort_embeddings,
        )
        mwl_abs = (
            evaluate_word_length_absorption(
                fs1_train_df=fs1_features,
                y_train=y_all,
                cv_folds_train=outer_folds,
                bert_embeddings=cohort_embeddings["bert_base_uncased"],
            )
            if "bert_base_uncased" in cohort_embeddings
            else None
        )
        write_check_report(
            token_stats=token_stats,
            intrinsic_rows=intrinsic_rows,
            cv_summary_df=cv_df,
            long_tail_rows=long_tail_rows,
            raw_vs_clean_stats=raw_vs_clean_stats,
            mwl_absorption=mwl_abs,
        )
        print(f"[check] wrote {CHECK_REPORT_PATH.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
