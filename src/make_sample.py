"""Draw a reproducible, category-stratified sample of campaigns with a cover image (cover-only scope).

Usage: python src/make_sample.py [--n 200] [--seed 42]
Inputs : data/raw/raw_data.csv, sample/image_file_list.tsv (relpath<TAB>bytes, from the source PC listing)
Output : sample/sample_ids.csv
Only covers (<campaign_id>_homepage.jpg) are used; _description_<k> photos are out of thesis scope.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IMAGE_NAME_PATTERN = re.compile(
    r"^(?P<cid>.+)_(?P<kind>homepage|description_\d+)\.(?P<ext>[A-Za-z]+)$"
)


def draw_sample(
    campaigns: pd.DataFrame, n: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the stratified development sample and category summary without modifying the input.

    Expects one row per eligible campaign, with campaign_id and category columns.
    """
    if not 1 <= n <= len(campaigns):
        raise ValueError(f"Sample size must be between 1 and {len(campaigns)}; got {n}.")
    if seed < 0:
        raise ValueError("Seed must be non-negative.")

    campaigns = campaigns.sort_values("campaign_id").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    proportions = campaigns["category"].value_counts(normalize=True).sort_index()
    expected_counts = proportions * n
    allocation = np.floor(expected_counts).astype(int)
    remaining = n - allocation.sum()
    remainders = expected_counts - allocation
    # Alphabetical category order resolves equal remainders reproducibly.
    for category in remainders.sort_values(ascending=False, kind="stable").index[:remaining]:
        allocation.loc[category] += 1

    parts = []
    for category, count in allocation.items():
        pool = campaigns[campaigns["category"] == category]
        positions = np.sort(rng.choice(len(pool), size=count, replace=False))
        parts.append(pool.iloc[positions])

    sample = pd.concat(parts).sort_values("campaign_id")
    sample["cover_file"] = sample["campaign_id"] + "_homepage.jpg"
    sample["seed"] = seed
    summary = pd.DataFrame(
        {
            "full_pct": (proportions * 100).round(1),
            "sample_n": allocation,
            "sample_pct": (allocation / n * 100).round(1),
        }
    )
    return sample, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=200, help="Number of campaigns (default: 200)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    campaigns = pd.read_csv(
        ROOT / "data/raw/raw_data.csv", usecols=["campaign_id", "category"]
    )
    image_files = pd.read_csv(
        ROOT / "sample/image_file_list.tsv",
        sep="\t",
        header=None,
        names=["relpath", "bytes"],
        encoding="utf-8-sig",
    )
    filenames = image_files["relpath"].str.split("\\").str[-1]
    parsed_files = filenames.str.extract(IMAGE_NAME_PATTERN)
    unparsed = parsed_files["cid"].isna().sum()
    cover_ids = set(parsed_files.loc[parsed_files["kind"] == "homepage", "cid"])

    # Preserve first-row category strata; deduplication by donation count and US filtering apply later in FS1.
    eligible = campaigns.drop_duplicates("campaign_id")
    eligible = eligible[eligible["campaign_id"].isin(cover_ids)]
    try:
        sample, summary = draw_sample(eligible, args.n, args.seed)
    except ValueError as error:
        parser.error(str(error))

    sample.to_csv(ROOT / "sample/sample_ids.csv", index=False)
    print(
        f"files={len(image_files)} unparsed={unparsed} "
        f"ids_csv={campaigns['campaign_id'].nunique()} ids_with_cover={len(eligible)} "
        f"sampled={len(sample)} covers_sampled={len(sample)}"
    )
    print(summary)


if __name__ == "__main__":
    main()
