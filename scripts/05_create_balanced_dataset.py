"""
Create a balanced experimental dataset from the cleaned artwork dataset.

The script selects the same number of artworks for each artist and genre
using a reproducible random sample controlled by the dataset seed.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# Allow imports from the project root when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import (
    CLEAN_DATASET,
    MANIFEST_DIR,
    ARTISTS,
    GENRES,
    SAMPLE_SIZE,
    DEFAULT_DATASET_SEED,
)


def load_dataset() -> pd.DataFrame:
    """Load the cleaned artwork dataset."""

    df = pd.read_csv(
        CLEAN_DATASET,
        sep=";",
        dtype=str,
        keep_default_na=False
    )

    return df


def create_balanced_dataset(
    df: pd.DataFrame, 
    seed: int
) -> pd.DataFrame:
    """Select an equal number of artworks for each artist and genre."""

    selected_rows = []

    for artist in ARTISTS:
        for genre in GENRES:
            group = df[(df["artist"] == artist) & (df["genre"] == genre)]

            if len(group) < SAMPLE_SIZE:
                raise ValueError(
                    f"Not enough artworks for {artist} / {genre}: "
                    f"{len(group)} available, {SAMPLE_SIZE} required."
                )

            # Sorting keeps the sample reproducible even if CSV row order changes.
            #group = group.sort_values("filepath")

            sample = group.sample(n=SAMPLE_SIZE, random_state=seed)

            selected_rows.append(sample)

    balanced_df = pd.concat(selected_rows, ignore_index=True)

    return balanced_df


def save_dataset(
    balanced_df: pd.DataFrame, 
    seed: int
) -> Path:
    """Save the balanced dataset manifest."""

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    output_file = MANIFEST_DIR / f"balanced_seed{seed}.csv"

    balanced_df.to_csv(
        output_file,
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    return output_file


def main() -> None:
    """Create and save a balanced experimental dataset."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_DATASET_SEED
    )

    args = parser.parse_args()

    df = load_dataset()

    balanced_df = create_balanced_dataset(df, args.seed)

    output_file = save_dataset(balanced_df, args.seed)

    print("\nCounts by artist and genre:")
    print(
        balanced_df.groupby(
            ["artist", "genre"]
        ).size().unstack()
    )

    print(f"\nTotal artworks: {len(balanced_df)}")
    print(f"Dataset saved to: {output_file}")


if __name__ == "__main__":
    main()