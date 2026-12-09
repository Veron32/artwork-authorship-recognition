"""
Download artworks and metadata for the selected artists and genres.

The script retrieves artwork metadata from WikiArt, copies matching images
from the WikiArt cache to the raw dataset directory, and stores the associated
metadata in a CSV file.
"""

import csv
import shutil
import sys
from pathlib import Path

from wikiartcrawler import WikiartAPI


# Allow imports from the project root when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import (
    ARTISTS,
    GENRES,
    RAW_DIR,
    RAW_IMAGES_DIR,
    RAW_METADATA
)


METADATA_FIELDS = [
    "id",
    "filename",
    "filepath",
    "artist",
    "genre",
    "title",
    "year",
    "media",
    "original_genres",
    "wikiart_url",
    "image_url",
]


def prepare_directories() -> None:
    """Create directories required for storing the raw dataset."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    RAW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def create_file_index(files: list[str]) -> dict[str, Path]:
    """Create a mapping between artwork URL slugs and cached image paths."""

    files_by_name = {}

    for file in files:
        files_by_name[Path(file).stem] = Path(file)

    return files_by_name


def copy_image(
    source: Path, 
    artist: str, 
    genre: str
) -> Path:
    """Copy an artwork image to the raw dataset directory."""

    genre_folder = genre.replace(" ", "_")
    target_dir = RAW_IMAGES_DIR / artist / genre_folder
    target_dir.mkdir(parents=True, exist_ok=True)
    
    destination = target_dir / source.name

    if not destination.exists():
        shutil.copy2(source, destination)

    return destination


def create_metadata_record(
    painting: dict,
    source: Path,
    destination: Path,
    artist: str,
    genre: str
) -> dict:
    """Create a metadata record for one artwork."""

    detail = painting.get("detail", {})
    url = painting.get("url", "")

    return {
        "id": painting.get("id", ""),
        "filename": source.name,
        "filepath": str(destination.relative_to(RAW_DIR)),
        "artist": artist,
        "genre": genre,
        "title": painting.get("title", ""),
        "year": painting.get("completitionYear", ""),
        "media": " | ".join(detail.get("media", [])),
        "original_genres": " | ".join(detail.get("genres", [])),
        "wikiart_url": (
            f"https://www.wikiart.org/en/{artist}/{url}"
            if url else ""
        ),
        "image_url": painting.get("image", ""),
    }


def process_artist(api: WikiartAPI, artist: str) -> list[dict]:
    """Process artworks of one artist and return their metadata records."""

    paintings = api.get_painting_info(artist, genre=GENRES)

    if not paintings:
        print(f"{artist}: no metadata found.")
        return []

    files = api.get_painting(artist, genre=GENRES)

    files_by_name = create_file_index(files)

    metadata = []
    counts = {genre: 0 for genre in GENRES}

    for painting in paintings:
        
        detail = painting.get("detail", {})
        original_genres = set(detail.get("genres", []))

        matching_genres = []
        for genre in GENRES:
            if genre in original_genres:
                matching_genres.append(genre)

        url = painting.get("url")

        if not url:
            continue

        source = files_by_name.get(url)

        if source is None or not source.exists():
            continue
        
        # Keep one record for each matching target genre.
        # Multi-genre artworks are resolved later during dataset cleaning.
        for genre in matching_genres:

            destination = copy_image(
                source=source,
                artist=artist,
                genre=genre,
            )

            record = create_metadata_record(
                painting=painting,
                source=source,
                destination=destination,
                artist=artist,
                genre=genre,
            )

            metadata.append(record)
            counts[genre] += 1


    print(f"{artist:30} | ", end="")
    for genre in GENRES:
        print(f"{genre}: {counts[genre]:3} ", end="|")
    print("")

    return metadata



def save_metadata(metadata: list[dict]) -> None:
    """Save artwork metadata to a semicolon-separated CSV file."""

    with open(RAW_METADATA, "w", newline="", encoding="utf-8-sig") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=METADATA_FIELDS,
            delimiter=";"
        )

        writer.writeheader()
        writer.writerows(metadata)


def main() -> None:
    """Download the raw dataset and save its metadata."""

    prepare_directories()

    api = WikiartAPI()
    metadata = []

    for artist in ARTISTS:
        artist_metadata = process_artist(api, artist)
        metadata.extend(artist_metadata)

    save_metadata(metadata)

    print(f"\nImages saved to: {RAW_IMAGES_DIR}")
    print(f"Metadata saved to: {RAW_METADATA}")
    print(f"Total metadata records: {len(metadata)}")


if __name__ == "__main__":
    main()