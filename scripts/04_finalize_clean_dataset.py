"""
Finalize the cleaned dataset using manually reviewed duplicate decisions.

The script removes confirmed duplicate records from the cleaned dataset
and adds the excluded records to the exclusion log.
"""

import sys
from pathlib import Path

import pandas as pd


# Allow imports from the project root when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import (
    CLEAN_DATASET,
    EXCLUDED_METADATA,
    DUPLICATE_DECISIONS
)

ALLOWED_DECISIONS = [
    "keep_both",
    "remove_1",
    "remove_2",
    "remove_both"
]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the cleaned dataset, duplicate decisions, and excluded records."""

    clean_df = pd.read_csv(
        CLEAN_DATASET,
        sep=";",
        dtype=str,
        keep_default_na=False
    )

    decisions_df = pd.read_csv(
        DUPLICATE_DECISIONS,
        sep=";",
        dtype=str,
        keep_default_na=False
    )

    try:
        excluded_df = pd.read_csv(
            EXCLUDED_METADATA,
            sep=";",
            dtype=str,
            keep_default_na=False,
        )

    except (FileNotFoundError, pd.errors.EmptyDataError):
        excluded_df = pd.DataFrame()

    return clean_df, decisions_df, excluded_df


def validate_decisions(decisions_df: pd.DataFrame) -> None:
    """Validate manually assigned duplicate decisions."""

    required_columns = {
        "filepath_1",
        "filepath_2",
        "decision",
    }

    missing_columns = required_columns - set(decisions_df.columns)

    if missing_columns:
        raise ValueError( f"Missing columns in duplicate decisions: {missing_columns}")

    invalid_decisions = decisions_df.query(f"not decision in {ALLOWED_DECISIONS}")

    if not invalid_decisions.empty:
        print("Invalid duplicate decisions:")
        print(invalid_decisions[["pair_id", "decision"]])

        raise SystemExit(
            "Use only: keep_both, remove_1, remove_2, remove_both."
        )


def get_files_to_remove(decisions_df: pd.DataFrame) -> set[str]:
    """Return filepaths of artworks selected for removal."""

    files_to_remove = set()

    for _, row in decisions_df.iterrows():
        decision = row["decision"]

        if decision == "remove_1":
            files_to_remove.add(row["filepath_1"])

        elif decision == "remove_2":
            files_to_remove.add(row["filepath_2"])

        elif decision == "remove_both":
            files_to_remove.add(row["filepath_1"])
            files_to_remove.add(row["filepath_2"])

    return files_to_remove


def finalize_dataset(
    clean_df: pd.DataFrame,
    files_to_remove: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove confirmed duplicates from the cleaned dataset."""

    removed_rows = clean_df.query(f"filepath in {list(files_to_remove)}")

    remaining_rows = clean_df.query(f"not filepath in {list(files_to_remove)}")

    removed_rows["reason"] = "confirmed_duplicate"

    return remaining_rows, removed_rows


def save_results(
    remaining_rows: pd.DataFrame,
    removed_rows: pd.DataFrame,
    excluded_df: pd.DataFrame,
) -> None:
    """Save the finalized dataset and updated exclusion log."""

    updated_excluded = pd.concat([excluded_df, removed_rows], ignore_index=True)

    remaining_rows.to_csv(
        CLEAN_DATASET,
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    updated_excluded.to_csv(
        EXCLUDED_METADATA,
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )


def main() -> None:
    """Finalize the cleaned dataset using duplicate decisions."""

    clean_df, decisions_df, excluded_df = load_data()

    validate_decisions(decisions_df)

    files_to_remove = get_files_to_remove(decisions_df)

    remaining_rows, removed_rows = finalize_dataset(clean_df, files_to_remove)

    save_results(remaining_rows, removed_rows, excluded_df)

    print(f"Removed artworks: {len(removed_rows)}")
    print(f"Remaining artworks: {len(remaining_rows)}")

    print("\nCounts by artist and genre:")
    print(remaining_rows.groupby(["artist", "genre"]).size())



if __name__ == "__main__":
    main()