
from fastapi.testclient import TestClient
from serving.app import app

client = TestClient(app)


def valid_customer_payload():
    return {
        "Age": 35,
        "Gender": "Male",
        "Region": "North",
        "ContractType": "Monthly",
        "MonthlyCharges": 75.5,
        "Avg_CallMinutes": 490.0,
        "Total_CallMinutes": 5880.0,
        "Avg_DataUsageGB": 10.0,
        "Total_DataUsageGB": 120.0,
        "Avg_SMSCount": 25.0,
        "Total_SMSCount": 300.0,
        "Total_Complaints": 5.0,
        "Avg_Complaints": 0.42,
        "CallMinutes_Std": 55.0,
        "DataUsageGB_Std": 3.0,
        "SMSCount_Std": 14.0,
        "Complaints_Std": 0.7,
        "CallMinutes_Trend": -20.0,
        "DataUsage_Trend": -0.4,
        "SMSCount_Trend": 1.0,
        "Complaints_Trend": 0.0
    }


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction_endpoint():
    customer = valid_customer_payload()

    response = client.post("/predict", json=customer)

    assert response.status_code == 200
    assert "churn_probability" in response.json()
    assert "churn_label" in response.json()


def test_missing_feature_rejected():
    response = client.post("/predict", json={"Age": 35})

    assert response.status_code == 422


def test_unexpected_feature_rejected():
    customer = valid_customer_payload()
    customer["UnexpectedFeature"] = 100

    response = client.post("/predict", json=customer)

    assert response.status_code == 422


def test_invalid_numerical_input_rejected():
    customer = valid_customer_payload()
    customer["Age"] = "not-a-number"

    response = client.post("/predict", json=customer)

    assert response.status_code == 422
