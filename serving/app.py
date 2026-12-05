import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, FiniteFloat


# Load the saved production model and threshold
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "artifacts" / "customer_churn_trend_pipeline.joblib"

artifact = joblib.load(MODEL_PATH)
pipeline = artifact["pipeline"]
threshold = artifact["threshold"]


# Initialize FastAPI application
app = FastAPI(
    title="Customer Churn Prediction API",
    description="REST API for predicting customer churn.",
    version="1.0.0"
)


# Request validation schema
class CustomerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Age: FiniteFloat
    Gender: str
    Region: str
    ContractType: str
    MonthlyCharges: FiniteFloat
    Avg_CallMinutes: FiniteFloat
    Total_CallMinutes: FiniteFloat
    Avg_DataUsageGB: FiniteFloat
    Total_DataUsageGB: FiniteFloat
    Avg_SMSCount: FiniteFloat
    Total_SMSCount: FiniteFloat
    Total_Complaints: FiniteFloat
    Avg_Complaints: FiniteFloat
    CallMinutes_Std: FiniteFloat
    DataUsageGB_Std: FiniteFloat
    SMSCount_Std: FiniteFloat
    Complaints_Std: FiniteFloat
    CallMinutes_Trend: FiniteFloat
    DataUsage_Trend: FiniteFloat
    SMSCount_Trend: FiniteFloat
    Complaints_Trend: FiniteFloat


# Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": pipeline is not None,
        "model": "Trend-enhanced Logistic Regression"
    }


# Customer churn prediction endpoint
@app.post("/predict")
def predict_churn(customer: CustomerInput):
    try:
        input_data = pd.DataFrame([customer.model_dump()])

        probability = float(
            pipeline.predict_proba(input_data)[0, 1]
        )

        prediction = int(probability >= threshold)

        return {
            "churn_prediction": prediction,
            "churn_label": (
                "Churn" if prediction == 1 else "No Churn"
            ),
            "churn_probability": probability,
            "classification_threshold": threshold
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
