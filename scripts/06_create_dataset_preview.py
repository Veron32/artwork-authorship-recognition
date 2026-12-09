"""
Create visual previews of the balanced artwork dataset.

The script creates one image grid for each artist and genre combination,
showing all selected artworks from a balanced dataset manifest.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


# Allow imports from the project root when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import (
    RAW_DIR,
    MANIFEST_DIR,
    ARTISTS,
    GENRES,
    PREVIEW_DIR,
    DEFAULT_DATASET_SEED
)


def load_dataset(seed: int) -> pd.DataFrame:
    """Load a balanced dataset manifest."""

    input_file = MANIFEST_DIR / f"balanced_seed{seed}.csv"

    df = pd.read_csv(
        input_file, 
        sep=";",
        dtype=str,
        keep_default_na=False
    )

    return df


def create_preview(
    df: pd.DataFrame,
    artist: str,
    genre: str,
    output_dir: Path
) -> Path:
    """Create an image grid for one artist and genre combination."""

    selected = df[(df["artist"] == artist) & (df["genre"] == genre)]

    fig, axes = plt.subplots(6, 10, figsize=(30, 15))

    for ax, (_, row) in zip(axes.flat,  selected.iterrows()):
        image_path = RAW_DIR / row["filepath"]

        with Image.open(image_path) as image:
            ax.imshow(image)

        ax.axis("off")

    plt.tight_layout()

    genre_name = genre.replace(" ","_")
    output_file = output_dir / f"{artist}_{genre_name}.png"
    
    fig.savefig(
        output_file,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    return output_file




def main() -> None:
    """Create previews of all artist and genre combinations."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_DATASET_SEED
    )

    args = parser.parse_args()

    df = load_dataset(args.seed)

    output_dir = PREVIEW_DIR / f"seed{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    for artist in ARTISTS:
        for genre in GENRES:
            output_file = create_preview(
                df=df,
                artist=artist,
                genre=genre,
                output_dir=output_dir,
            )
            print(f"Saved: {output_file}")

    print("\nDataset previews created successfully.")



if __name__ == "__main__":
    main()