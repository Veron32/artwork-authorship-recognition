"""
Train and evaluate an SVM classifier using handcrafted visual features.

The script loads a selected dataset split, extracts image features,
selects the best SVM parameter using the validation set,
evaluates the final model on the test set, and saves the results.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    ConfusionMatrixDisplay
)

# Allow imports from the project root when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import (
    RAW_DIR,
    SPLIT_DIR,
    RESULTS_DIR,
    DEFAULT_DATASET_SEED,
    ARTISTS
)

from feature_extractor import extract_features


FEATURE_TYPES = [
    "hog",
    "lbp",
    "hsv",
    "hog_lbp",
    "hog_hsv",
    "lbp_hsv",
    "hog_lbp_hsv",
]

C_VALUES = [0.1, 1.0, 10.0, 100.0]


def load_split(
    seed: int, 
    split_name: str
) -> pd.DataFrame:
    """Load a dataset split."""

    input_file = SPLIT_DIR / f"seed{seed}"/ f"{split_name}.csv"

    df = pd.read_csv(
        input_file,
        sep=";",
        dtype=str,
        keep_default_na=False
    )

    return df


def extract_feature_matrix(
    df: pd.DataFrame, 
    feature_type: str
) -> np.ndarray:  
    """Extract feature vectors for all artworks in the dataset."""

    feature_vectors = []

    for _, row in df.iterrows():
        image_path = RAW_DIR / row["filepath"]

        image_features = extract_features(
            image_path=image_path,
            feature_type=feature_type
        )

        feature_vectors.append(image_features)

    return np.array(feature_vectors)


def train_model(
    X: np.ndarray, 
    y: np.ndarray, 
    c: float
) -> Pipeline:
    """Train an SVM model."""

    model = Pipeline([
        ("scaler",StandardScaler()),
        ("svm", SVC(kernel="rbf", C=c, gamma="scale"))
    ])

    model.fit(X, y)

    return model


def select_best_c(
    X_train: np.ndarray, 
    y_train: np.ndarray,  
    X_val: np.ndarray, 
    y_val: np.ndarray
) -> tuple[float, float]:
    """Select the C value with the highest validation Macro F1."""

    best_c = C_VALUES[0]
    best_f1 = -1.0

    for c in C_VALUES:

        model = train_model(
            X=X_train,
            y=y_train,
            c=c
        )

        predictions = model.predict(X_val)

        macro_f1 = f1_score(y_val, predictions, average="macro")

        print(f"C = {c}: validation Macro F1 = {macro_f1:.4f}")

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_c = c

    return best_c, best_f1


def save_confusion_matrix(
    matrix: np.ndarray,
    output_file: Path
) -> None:
    """Save the confusion matrix as a PNG image."""

    labels = sorted(ARTISTS)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    display.plot(
        ax=ax,
        xticks_rotation=45
    )

    plt.tight_layout()

    fig.savefig(
        output_file,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def save_results(
    results: dict, 
    predictions_df : pd.DataFrame, 
    matrix: np.ndarray
) -> None:
    """Save experiment metrics, predictions, and confusion matrix."""

    output_dir = RESULTS_DIR / f"seed{results['seed']}" / results["feature"]

    output_dir.mkdir(parents=True,exist_ok=True)

    metrics_df = pd.DataFrame([results])

    metrics_df.to_csv(
        output_dir / f"{results['split']}_metrics.csv",
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    predictions_df.to_csv(
        output_dir / f"{results['split']}_predictions.csv",
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    save_confusion_matrix(
        matrix=matrix,
        output_file=output_dir / f"{results['split']}_confusion_matrix.png"
    )



def main() -> None:
    """Run an SVM experiment."""
    
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_DATASET_SEED
    )

    parser.add_argument(
        "--split",
        type=str,
        required=True
    )

    parser.add_argument(
        "--feature",
        choices=FEATURE_TYPES,
        required=True
    )

    args = parser.parse_args()

    df = load_split(
        seed=args.seed, 
        split_name=args.split
    )

    print(f"Extracting {args.feature} features from {len(df)} artworks...")

    X = extract_feature_matrix(
        df=df, 
        feature_type=args.feature
    )

    y = df["artist"].to_numpy()


    train_mask = (df["split"] == "train")
    val_mask = (df["split"] == "val")
    test_mask = (df["split"] == "test")

    X_train = X[train_mask]
    y_train = y[train_mask]

    X_val = X[val_mask]
    y_val = y[val_mask]

    X_test = X[test_mask]
    y_test = y[test_mask]

    best_c, validation_f1 = select_best_c(
        X_train=X_train, 
        y_train=y_train, 
        X_val=X_val, 
        y_val=y_val
    )

    print(f"\nBest C: {best_c}")

    X_train_final = np.concatenate([X_train, X_val])
    y_train_final = np.concatenate([y_train, y_val])

    model = train_model(
        X=X_train_final,
        y=y_train_final,
        c=best_c
    )

    predictions = model.predict(X_test)

    test_accuracy = accuracy_score(y_test, predictions)

    test_f1 = f1_score(y_test, predictions, average="macro")

    labels = sorted(ARTISTS)
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    results = {
        "feature": args.feature,
        "split": args.split,
        "seed": args.seed,
        "best_c": best_c,
        "validation_macro_f1": validation_f1,
        "test_accuracy": test_accuracy,
        "test_macro_f1": test_f1,
    }

    test_df = df[test_mask]

    predictions_df = pd.DataFrame({
        "filepath": test_df["filepath"],
        "artist": test_df["artist"],
        "genre": test_df["genre"],
        "prediction": predictions,
        "correct": y_test == predictions,
    })

    save_results(
        results=results,
        predictions_df = predictions_df,
        matrix=matrix
    )

    print(f"\nTest accuracy: {test_accuracy:.4f}")
    print(f"Test Macro F1: {test_f1:.4f}")


if __name__ == "__main__":
    main()
