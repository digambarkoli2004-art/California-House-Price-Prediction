from pathlib import Path
import argparse
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "housing.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

TARGET = "median_house_value"
RANDOM_STATE = 42


def load_data():
    """Load the California housing dataset."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    return pd.read_csv(DATA_FILE)


def split_data(data):
    """Create a stratified training and test split."""
    data = data.copy()

    data["income_cat"] = pd.cut(
        data["median_income"],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5]
    )

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    train_indices, test_indices = next(
        splitter.split(data, data["income_cat"])
    )

    train_set = data.iloc[train_indices].drop(columns=["income_cat"])
    test_set = data.iloc[test_indices].drop(columns=["income_cat"])

    return train_set, test_set


def build_pipeline(features):
    """Build preprocessing and model pipeline."""
    numeric_features = features.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = features.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessing = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    return preprocessing


def get_models():
    """Return regression models for comparison."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }


def train():
    """Compare models using cross-validation and save the best model."""
    print("Loading dataset...")
    data = load_data()

    train_set, test_set = split_data(data)

    X_train = train_set.drop(columns=[TARGET])
    y_train = train_set[TARGET]

    print(f"Training records: {len(train_set)}")
    print(f"Test records: {len(test_set)}")

    preprocessing = build_pipeline(X_train)
    results = []

    best_name = None
    best_rmse = float("inf")
    best_pipeline = None

    print("\nComparing regression models...\n")

    for name, model in get_models().items():
        pipeline = Pipeline([
            ("preprocessing", preprocessing),
            ("model", model)
        ])

        scores = -cross_val_score(
            pipeline,
            X_train,
            y_train,
            scoring="neg_root_mean_squared_error",
            cv=10,
            n_jobs=-1
        )

        mean_rmse = float(scores.mean())
        std_rmse = float(scores.std())

        results.append({
            "model": name,
            "mean_cv_rmse": mean_rmse,
            "std_cv_rmse": std_rmse
        })

        print(
            f"{name}: RMSE = ${mean_rmse:,.2f} "
            f"(+/- ${std_rmse:,.2f})"
        )

        if mean_rmse < best_rmse:
            best_rmse = mean_rmse
            best_name = name
            best_pipeline = pipeline

    # Fit selected model on the complete training set.
    best_pipeline.fit(X_train, y_train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, MODEL_DIR / "best_model.joblib")

    with open(REPORT_DIR / "model_comparison.json", "w") as file:
        json.dump(results, file, indent=4)

    metadata = {
        "selected_model": best_name,
        "cross_validation_rmse": best_rmse,
        "training_records": len(train_set),
        "test_records": len(test_set)
    }

    with open(REPORT_DIR / "training_summary.json", "w") as file:
        json.dump(metadata, file, indent=4)

    print(f"\nSelected model: {best_name}")
    print(f"Model saved to: {MODEL_DIR / 'best_model.joblib'}")
    print("Model comparison saved to reports/model_comparison.json")


def evaluate():
    """Evaluate the saved model on the held-out test set."""
    model_path = MODEL_DIR / "best_model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            "Trained model not found. Run the train command first."
        )

    data = load_data()
    train_set, test_set = split_data(data)

    X_test = test_set.drop(columns=[TARGET])
    y_test = test_set[TARGET]

    model = joblib.load(model_path)
    predictions = model.predict(X_test)

    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions))
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with open(REPORT_DIR / "evaluation_metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("\nTest set evaluation:")
    print(f"MAE:  ${metrics['mae']:,.2f}")
    print(f"RMSE: ${metrics['rmse']:,.2f}")
    print(f"R2:   {metrics['r2']:.4f}")

    print("\nEvaluation saved to reports/evaluation_metrics.json")


def predict(input_file):
    """Predict house prices for records in an input CSV."""
    model_path = MODEL_DIR / "best_model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            "Trained model not found. Run the train command first."
        )

    input_path = Path(input_file)

    if not input_path.is_absolute():
        input_path = BASE_DIR / input_path

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    input_data = pd.read_csv(input_path)

    if TARGET in input_data.columns:
        input_data = input_data.drop(columns=[TARGET])

    model = joblib.load(model_path)
    predictions = model.predict(input_data)

    output_data = input_data.copy()
    output_data["predicted_median_house_value"] = predictions

    output_path = BASE_DIR / "predictions.csv"
    output_data.to_csv(output_path, index=False)

    print(f"\nPredictions generated: {len(predictions)}")
    print(f"Results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="California House Price Prediction"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    subparsers.add_parser("train", help="Compare and train models")
    subparsers.add_parser("evaluate", help="Evaluate the selected model")

    predict_parser = subparsers.add_parser(
        "predict",
        help="Predict prices from an input CSV"
    )
    predict_parser.add_argument(
        "--input",
        required=True,
        help="Path to the input CSV file"
    )

    args = parser.parse_args()

    if args.command == "train":
        train()
    elif args.command == "evaluate":
        evaluate()
    elif args.command == "predict":
        predict(args.input)


if __name__ == "__main__":
    main()
