import joblib
import numpy as np

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_pipeline import run_data_pipeline


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def train_model():

    # Load and prepare data
    model_df, splits = run_data_pipeline(BASE_DIR / "data")

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = splits

    # Identify numerical and categorical features
    numeric_features = X_train.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    # Numerical preprocessing
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    # Combined preprocessing
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    # Final Logistic Regression model
    classifier = LogisticRegression(
        C=0.1,
        class_weight="balanced",
        max_iter=2000,
        solver="liblinear",
        random_state=42
    )

    # Complete preprocessing and model pipeline
    final_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    # Fit using training data only
    final_pipeline.fit(X_train, y_train)

    # Validation predictions
    val_probabilities = final_pipeline.predict_proba(
        X_val
    )[:, 1]

    # Threshold selected during notebook experimentation
    threshold = 0.45

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    # Validation evaluation
    print("\nVALIDATION PERFORMANCE")
    print("-----------------------")

    print(
        "Precision:",
        round(
            precision_score(
                y_val,
                val_predictions,
                zero_division=0
            ),
            4
        )
    )

    print(
        "Recall:",
        round(
            recall_score(
                y_val,
                val_predictions,
                zero_division=0
            ),
            4
        )
    )

    print(
        "F1 Score:",
        round(
            f1_score(
                y_val,
                val_predictions,
                zero_division=0
            ),
            4
        )
    )

    print(
        "PR-AUC:",
        round(
            average_precision_score(
                y_val,
                val_probabilities
            ),
            4
        )
    )

    # Save model and threshold together
    artifact = {
        "pipeline": final_pipeline,
        "threshold": threshold
    }

    model_path = (
        ARTIFACT_DIR /
        "customer_churn_trend_pipeline.joblib"
    )

    joblib.dump(artifact, model_path)

    print("\nModel saved successfully.")
    print("Artifact location:", model_path)
    print("Classification threshold:", threshold)


if __name__ == "__main__":
    train_model()
