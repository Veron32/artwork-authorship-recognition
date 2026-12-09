"""
Project configuration.

Contains common paths, selected artists and genres,
and parameters used during dataset preparation and experiments.
"""

from pathlib import Path


# Project paths

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

RAW_DIR = DATA_DIR / "raw"
RAW_IMAGES_DIR = RAW_DIR / "images"
RAW_METADATA = RAW_DIR / "metadata_raw.csv"

CLEAN_DATASET = DATA_DIR / "clean_dataset.csv"
EXCLUDED_METADATA = DATA_DIR / "excluded.csv"

DUPLICATE_CANDIDATES = DATA_DIR / "duplicate_candidates.csv"
DUPLICATE_DECISIONS = DATA_DIR / "duplicate_decisions.csv"

MANIFEST_DIR = DATA_DIR / "manifests"
SPLIT_DIR = MANIFEST_DIR / "splits"
PREVIEW_DIR = DATA_DIR / "previews"


# Selected artists and genres

ARTISTS = [
    "pierre-auguste-renoir",
    "vincent-van-gogh",
    "john-singer-sargent",
    "paul-gauguin",
    "william-merritt-chase",
    "camille-pissarro",
    "paul-cezanne"
]

GENRES = [
    "portrait",
    "landscape",
    "genre painting"
]


# Dataset parameters

SAMPLE_SIZE = 60
DEFAULT_DATASET_SEED = 42
SPLIT_SEED = 42


# Duplicate detection

# Maximum pHash Hamming distance for a pair to be considered
# a potential duplicate for manual review.
PHASH_THRESHOLD = 8