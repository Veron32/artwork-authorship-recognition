"""
Extract handcrafted visual features from artwork images.

The module provides HOG, LBP, and HSV feature extraction
and supports combining multiple feature types.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.feature import hog, local_binary_pattern


# Allow imports from the project root when running this file directly.
# PROJECT_ROOT = Path(__file__).resolve().parent.parent
# sys.path.append(str(PROJECT_ROOT))

# from config import (
#     RAW_IMAGES_DIR
# )


IMAGE_SIZE = (256, 256)

HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (2, 2)

# LBP parameters
LBP_POINTS = 8
LBP_RADIUS = 1
LBP_BINS = 256
#LBP_METHOD = "default"
#N_BINS = 2 ** N_POINTS

#HSV parameters
HSV_BINS = 32
# H_BINS = 32
# S_BINS = 32
# V_BINS = 32

def load_image(image_path: Path) -> Image.Image:
    """Load an image, convert it to RGB, and resize it."""

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image = image.resize(IMAGE_SIZE)
        
        return image


def extract_hog(image: Image.Image) -> np.ndarray:
    """Extract Histogram of Oriented Gradients features."""

    image = image.convert("L")
    image = np.asarray(image)
    
    features = hog(
        image,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
       # block_norm="L2-Hys",
        feature_vector=True
    )

    features = features.astype(np.float32)
    return features


def extract_lbp(image: Image.Image) -> np.ndarray:
    """Extract a normalized Local Binary Pattern histogram."""

    image = image.convert("L")
    image = np.asarray(image)

    lbp = local_binary_pattern(
        image,
        P=LBP_POINTS,
        R=LBP_RADIUS,
        method="default"
    )

    histogram, _ = np.histogram(
        lbp.ravel(),
        bins=LBP_BINS,
        range=(0, LBP_BINS)
    )

    histogram = histogram / histogram.sum()
    histogram = histogram.astype(np.float32)

    return histogram


def extract_hsv(image: Image.Image) -> np.ndarray:
    """Extract normalized HSV color histograms."""

    image = image.convert("HSV")
    image = np.asarray(image)

    features = []

    for channel in range(3):

        hist,_ = np.histogram(
            image[:, :, channel],
            bins = HSV_BINS, 
            range=(0, 256)
        )

        hist = hist / hist.sum()
        hist = hist.astype(np.float32)

        features.append(hist)

    features = np.concatenate(features)

    return features


def extract_features(
    image_path: Path,
    feature_type: str
) -> np.ndarray:
    """Extract one or more feature types from an image."""

    image = load_image(image_path)

    features = []

    for feature in feature_type.split("_"):

        if feature == "hog":
            feature_vector = extract_hog(image)
            
        elif feature == "lbp":
            feature_vector = extract_lbp(image)
            
        elif feature == "hsv":
            feature_vector = extract_hsv(image)

        else:
            raise ValueError(f"Unknown feature type: {feature}")

        features.append(feature_vector)  
              
    features = np.concatenate(features)

    return features


# test
# path = RAW_IMAGES_DIR / "camille-pissarro" / "landscape" / "a-cottage-in-the-snow-1879.jpg"
# vector = extract_features(path, "hog")
# print(vector)
# vector = extract_features(path, "lbp")
# print(vector)
# vector = extract_features(path, "hog_hsv_lbp")
# print(vector)