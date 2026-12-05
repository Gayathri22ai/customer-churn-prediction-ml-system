import joblib
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from src.data_pipeline import run_data_pipeline


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = (
    BASE_DIR / "artifacts" /
    "customer_churn_trend_pipeline.joblib"
)


def evaluate_model():

    # Load the saved model artifact
    artifact = joblib.load(MODEL_PATH)

    pipeline = artifact["pipeline"]
    threshold = artifact["threshold"]

    # Recreate the original data splits
    model_df, splits = run_data_pipeline(BASE_DIR / "data")

    X_train, X_val, X_test, y_train, y_val, y_test = splits

    # Generate holdout test probabilities
    test_probabilities = pipeline.predict_proba(X_test)[:, 1]

    # Apply the validation-selected threshold
    test_predictions = (
        test_probabilities >= threshold
    ).astype(int)

    # Calculate test metrics
    print("\nFINAL HOLDOUT TEST RESULTS")
    print("--------------------------")
    print("Classification threshold:", threshold)

    print(
        "Accuracy:",
        round(accuracy_score(y_test, test_predictions), 4)
    )

    print(
        "Precision:",
        round(
            precision_score(
                y_test,
                test_predictions,
                zero_division=0
            ),
            4
        )
    )

    print(
        "Recall:",
        round(
            recall_score(
                y_test,
                test_predictions,
                zero_division=0
            ),
            4
        )
    )

    print(
        "F1 Score:",
        round(
            f1_score(
                y_test,
                test_predictions,
                zero_division=0
            ),
            4
        )
    )

    print(
        "PR-AUC:",
        round(
            average_precision_score(
                y_test,
                test_probabilities
            ),
            4
        )
    )

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_test, test_predictions))

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            test_predictions,
            zero_division=0
        )
    )


if __name__ == "__main__":
    evaluate_model()
