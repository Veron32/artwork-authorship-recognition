"""
Create baseline and cross-genre dataset splits.

The script creates a standard train-validation-test split and cross-genre
splits in which one genre is used exclusively for testing.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd


# Allow imports from the project root when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import (
    MANIFEST_DIR,
    SPLIT_DIR,
    GENRES,
    DEFAULT_DATASET_SEED,
    SPLIT_SEED
)


def load_dataset(seed: int) -> pd.DataFrame:
    """Load a balanced dataset manifest."""

    input_file = MANIFEST_DIR/ f"balanced_seed{seed}.csv"

    df = pd.read_csv(
        input_file,
        sep=";",
        dtype=str,
        keep_default_na=False
    )

    return df


def create_baseline_split(df: pd.DataFrame) -> pd.DataFrame:
    """Create the baseline train-validation-test split."""

    parts = []

    for (artist, genre), group in df.groupby(["artist", "genre"]):
        
        group = group.sample(frac=1, random_state=SPLIT_SEED).reset_index(drop=True)

        train = group.iloc[:32].copy()
        val = group.iloc[32:40].copy()
        test = group.iloc[40:60].copy()

        train["split"] = "train"
        val["split"] = "val"
        test["split"] = "test"

        parts.append(train)
        parts.append(val)
        parts.append(test)
    
    baseline_df = pd.concat(parts,ignore_index=True)
    
    return baseline_df


def create_cross_genre_split(
    df: pd.DataFrame,
    test_genre: str
) -> pd.DataFrame:
    """Create a split with one genre reserved exclusively for testing."""

    parts = []

    for (artist, genre), group in df.groupby(["artist", "genre"]):

        group = group.sample(frac=1, random_state=SPLIT_SEED).reset_index(drop=True)

        if genre == test_genre:
            test = group.copy()
            test["split"] = "test"

            parts.append(test)

        else:
            train = group.iloc[:48].copy()
            val = group.iloc[48:60].copy()

            train["split"] = "train"
            val["split"] = "val"

            parts.append(train)
            parts.append(val)


    cross_genre_df = pd.concat(parts,ignore_index=True)

    return cross_genre_df
    

def save_split(
    split_df: pd.DataFrame, 
    output_file: Path
) -> None:
    """Save a dataset split."""
        
    split_df.to_csv(
        output_file,
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )


def main() -> None:
    """Create and save baseline and cross-genre dataset splits."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_DATASET_SEED
    )

    args = parser.parse_args()

    df = load_dataset(args.seed)

    output_dir = SPLIT_DIR/ f"seed{args.seed}"
    output_dir.mkdir(parents=True,exist_ok=True)

    baseline_df = create_baseline_split(df)
    save_split(
        split_df=baseline_df,
        output_file=output_dir / "baseline.csv"
    )

    for genre in GENRES:
        cross_genre_df = create_cross_genre_split(
            df=df,
            test_genre=genre
        )

        genre_name = genre.replace(" ", "_")

        save_split(
            split_df=cross_genre_df,
            output_file=output_dir / f"cross_genre_{genre_name}.csv"
        )

        print(f"Dataset splits saved to: {output_dir}")


if __name__ == "__main__":
    main()