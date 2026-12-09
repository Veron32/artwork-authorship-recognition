"""
Validate the generated dataset splits.

The script checks split sizes, duplicate filepaths,
and the held-out genre in cross-genre experiments.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd


# Allow imports from the project root when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import (
    SPLIT_DIR,
    DEFAULT_DATASET_SEED,
    GENRES
)

def validate_split(
    file_path: Path, 
    test_genre: str | None = None
) -> None:
    """Validate one dataset split."""

    df = pd.read_csv(
        file_path,
        sep=";",
        dtype=str,
        keep_default_na=False
    )

    print(f"\n=== {file_path.name} ===")

    print("\nSplit counts:")
    print(df["split"].value_counts())

    if df["filepath"].duplicated().any():
        print("ERROR: Some artworks appear more than once.")
    else:
        print("Duplicate filepaths: OK")


    if test_genre is not None:
        test_genre_rows = df[df["genre"] == test_genre]

        if (test_genre_rows["split"] == "test").all():
            print(f"Held-out genre '{test_genre}': OK")
        else:
            print(f"ERROR: Genre '{test_genre}' appears outside the test split.")

    
    print("\nCounts by artist and split:")

    print(
        df.groupby(["artist", "split"]).size().unstack(fill_value=0)
    )



def main() -> None:
    """Validate baseline and cross-genre dataset splits."""
    
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_DATASET_SEED
    )

    args = parser.parse_args()

    split_dir = SPLIT_DIR / f"seed{args.seed}"

    validate_split(
        split_dir / "baseline.csv"
    )

    for test_genre in GENRES:
        genre_name = test_genre.replace(" ", "_")

        validate_split(
            file_path=split_dir / f"cross_genre_{genre_name}.csv",
            test_genre=test_genre
        )

    print("\nSplit validation completed.")
    


if __name__ == "__main__":
    main()