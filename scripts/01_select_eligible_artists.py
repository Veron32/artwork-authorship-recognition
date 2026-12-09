"""
Find artists with enough artworks in all selected genres.

The script checks all artists available through the WikiArt API and identifies
those who have at least the required number of artworks in each target genre.
Only artworks belonging to exactly one of the selected genres are counted.
"""


import sys
from pathlib import Path

from wikiartcrawler import WikiartAPI, artist_group


# Allow imports from the project root when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import GENRES, SAMPLE_SIZE


def count_artworks_by_genre(api: WikiartAPI, artist: str) -> dict[str, int]:
    """Count eligible artworks of an artist in each target genre."""

    counts = {genre: 0 for genre in GENRES}

    paintings = api.get_painting_info(artist)

    if not paintings:
       return counts

    target_genres = set(GENRES)

    for painting in paintings:
        detail = painting.get("detail", {})
        genres = set(detail.get("genres", []))

        matching_genres = genres & target_genres

        # Count only artworks belonging to exactly one target genre
        if len(matching_genres) == 1:
            genre = matching_genres.pop()
            counts[genre] += 1

    return counts


def find_eligible_artists(api: WikiartAPI) -> list[tuple[str, dict[str, int]]]:
    """Find artists with enough artworks in every target genre."""

    artists = artist_group.available_artist()

    eligible_artists = []

    for artist in artists:
        counts = count_artworks_by_genre(api, artist)

        if min(counts.values()) >= SAMPLE_SIZE:
            eligible_artists.append((artist, counts))

    
    eligible_artists.sort(
        key=lambda x: min(x[1].values()),
        reverse=True
    )

    return eligible_artists


def print_eligible_artists(artists: list[tuple[str, dict[str, int]]],) -> None:
    """Print eligible artists and their artwork counts."""

    print(f"Eligible artists: {len(artists)}\n")

    for artist, counts in artists:
        print(f"{artist:30} | ", end="")
        for genre in GENRES:
            print(f"{genre}: {counts[genre]:3} |", end="")
        print(f"minimum: {min(counts.values())}")


def main() -> None:
    """Find and display artists suitable for the experimental dataset."""
    api = WikiartAPI()

    eligible_artists = find_eligible_artists(api)
    print_eligible_artists(eligible_artists)


if __name__ == "__main__":
    main()