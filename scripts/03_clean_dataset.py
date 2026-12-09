"""
Clean the downloaded artwork dataset and identify potential duplicates.

The script validates artwork metadata and image files, removes records that
do not meet the cleaning criteria, calculates perceptual hashes, and creates
a list of potential duplicate pairs for manual review.
"""

import sys
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image


# Allow imports from the project root when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import (
    RAW_DIR,
    RAW_METADATA,
    CLEAN_DATASET,
    EXCLUDED_METADATA,
    DUPLICATE_CANDIDATES,
    GENRES,
    PHASH_THRESHOLD
)


def load_metadata() -> pd.DataFrame:
    """Load raw artwork metadata."""

    df = pd.read_csv(
        RAW_METADATA,
        sep=";",
        dtype=str,
        keep_default_na=False
    )

    return df


def get_matching_genres(original_genres: str) -> list[str]:
    """Return target genres assigned to an artwork."""

    artwork_genres = []
    for genre in original_genres.split("|"):
        artwork_genres.append(genre.strip())

    matching_genres = []

    for genre in GENRES:
        if genre in artwork_genres:
            matching_genres.append(genre)

    return matching_genres
    

def validate_image(image_path: Path) -> tuple[str | None, str | None]:
    """
    Validate an image and calculate its perceptual hash.

    Returns the pHash and no error if the image is valid.
    Otherwise, returns no hash and the exclusion reason.
    """

    if not image_path.exists():
        return None, "missing_file"

    if image_path.stat().st_size == 0:
        return None, "empty_file"

    try:
        with Image.open(image_path) as image:
            image.load()
            phash = imagehash.phash(image)

    except Exception:
        return None, "invalid_image"

    return str(phash), None


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate dataset records and separate valid and excluded artworks."""

    clean_rows = []
    excluded_rows = []

    for _, row in df.iterrows():
        
        matching_genres = get_matching_genres(row["original_genres"])
        
        if len(matching_genres) > 1:
            excluded = row.to_dict()
            excluded["reason"] = "multiple_target_genres"
            excluded_rows.append(excluded)
            continue
        
        genre = matching_genres.pop()
        image_path = RAW_DIR / row["filepath"]

        phash, reason = validate_image(image_path)

        if reason is not None:
            excluded = row.to_dict()
            excluded["reason"] = reason
            excluded_rows.append(excluded)
            continue
        
        clean_row = row.to_dict()
        clean_row["genre"] = genre
        clean_row["phash"] = phash

        clean_rows.append(clean_row)

    clean_df = pd.DataFrame(clean_rows)
    excluded_df = pd.DataFrame(excluded_rows)

    return clean_df, excluded_df


def find_duplicate_candidates(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Find image pairs with a pHash distance below the defined threshold."""

    duplicate_rows = []
    pair_number = 1

    for i in range(len(clean_df)):
        image_1 = clean_df.iloc[i]
        hash_1 = imagehash.hex_to_hash(image_1["phash"])

        for j in range(i + 1, len(clean_df)):
            image_2 = clean_df.iloc[j]
            hash_2 = imagehash.hex_to_hash(image_2["phash"])

            distance = hash_1 - hash_2

            if distance <= PHASH_THRESHOLD:

                duplicate_rows.append({
                    "pair_id": f"D{pair_number}",
                    "distance": distance,

                    "artist_1": image_1["artist"],
                    "genre_1": image_1["genre"],
                    "title_1": image_1["title"],
                    "filepath_1": image_1["filepath"],

                    "artist_2": image_2["artist"],
                    "genre_2": image_2["genre"],
                    "title_2": image_2["title"],
                    "filepath_2": image_2["filepath"],
                })

                pair_number += 1


    duplicate_df = pd.DataFrame(duplicate_rows)

    if not duplicate_df.empty:
        duplicate_df = duplicate_df.sort_values("distance")

    return duplicate_df


def save_results(
    clean_df: pd.DataFrame, 
    excluded_df: pd.DataFrame,
    duplicate_df: pd.DataFrame,
) -> None:
    """Save cleaned metadata, excluded records, and duplicate candidates."""

    clean_df.to_csv(
        CLEAN_DATASET,
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    excluded_df.to_csv(
        EXCLUDED_METADATA,
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    duplicate_df.to_csv(
        DUPLICATE_CANDIDATES,
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )



def main() -> None:
    """Clean the raw dataset and generate duplicate candidates."""

    df = load_metadata()

    clean_df, excluded_df = clean_dataset(df)
    duplicate_df = find_duplicate_candidates(clean_df)

    save_results(
        clean_df=clean_df,
        excluded_df=excluded_df,
        duplicate_df=duplicate_df,
    )

    print(f"Clean dataset: {len(clean_df)} artworks")
    print(f"Excluded: {len(excluded_df)} artworks")
    print(f"Potential duplicate pairs: {len(duplicate_df)}")

    print(f"\nClean dataset saved to: {CLEAN_DATASET}")
    print(f"Excluded records saved to: {EXCLUDED_METADATA}")
    print(f"Duplicate candidates saved to: {DUPLICATE_CANDIDATES}")


if __name__ == "__main__":
    main()
