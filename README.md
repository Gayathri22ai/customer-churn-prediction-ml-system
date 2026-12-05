# Customer Churn Prediction – Mini Production ML System

## 1. Project Overview

This project develops a mini production-oriented machine learning system for predicting customer churn using customer demographic information and monthly usage behaviour.

The project covers the complete machine learning workflow, from data preparation and model development to model serialization, API-based inference, robustness testing, and performance profiling.

## 2. Business Objective

The objective is to identify customers who are more likely to discontinue a service. The model uses customer information, usage patterns, complaints, and engineered behavioural trends to estimate churn probability.

## 3. Dataset

The project uses customer information, monthly usage records, and churn labels.

- Customer records: 10,000
- Monthly usage records: 120,000
- Churn cases: 786
- Non-churn cases: 9,214
- Churn prevalence: 7.86%

The dataset contains an imbalanced target variable, making precision-recall metrics important for evaluation.

## 4. Machine Learning Workflow

The project includes:

- Data cleaning and integrity checks
- Customer-level aggregation of monthly usage
- Feature engineering and trend analysis
- Stratified train, validation, and test split
- Numerical and categorical preprocessing
- Baseline model comparison
- Logistic Regression, Random Forest, and XGBoost experiments
- Threshold selection using validation data
- Final model evaluation

## 5. Final Model

The selected model is a trend-enhanced Logistic Regression pipeline.

The classification threshold was selected using validation data to prioritise churn detection.

Final holdout test results:

| Metric | Result |
|---|---:|
| Accuracy | 0.2147 |
| Precision | 0.0814 |
| Recall | 0.8729 |
| F1-score | 0.1488 |
| PR-AUC | 0.0925 |

The model achieves high recall but low precision. This indicates that it identifies most churn cases but also generates many false positives. Its predictive performance is limited and requires further improvement before operational deployment.

## 6. Production Inference API

A REST API was developed using FastAPI.

Available endpoints:

- `GET /health` – checks API and model availability.
- `POST /predict` – accepts customer information and returns a churn prediction and probability.

Input validation is implemented using Pydantic.

The API also handles missing features, unexpected fields, invalid numerical inputs, and unseen categorical values.

## 7. Performance and Reliability

The project includes:

- API latency profiling
- P50, P95, and P99 response-time measurements
- Input robustness testing
- Data and prediction drift monitoring strategy
- Error monitoring and retraining considerations

Performance measurements obtained through in-process API testing are documented separately from deployed network latency.

## 8. Repository Structure

## 8. Repository Structure

```text
customer-churn-prediction-ml-system/
│
├── artifacts/
│   └── customer_churn_trend_pipeline.joblib
│
├── data/
│   └── README.md
│
├── serving/
│   ├── app.py
│   └── schemas.py
│
├── src/
│   ├── data_pipeline.py
│   ├── train.py
│   └── evaluate.py
│
├── tests/
│   └── test_api.py
│
├── benchmark.py
├── requirements.txt
└── README.md
```

The `data/` directory contains instructions for placing the three required dataset files locally. Raw dataset files are not included in the public repository.

## 9. Setup and Execution

Clone the repository:

```bash
git clone https://github.com/Gayathri22ai/customer-churn-prediction-ml-system.git

cd customer-churn-prediction-ml-system
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the API:

```bash
uvicorn serving.app:app --reload
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Run the API tests:

```bash
pytest tests/ -v
```

Run performance profiling while the API server is running:

```bash
python benchmark.py
```

## 10. Limitations and Future Improvements

The dataset does not provide an explicit churn event date or prediction cutoff. Therefore, the use of full-year monthly usage trends introduces a potential temporal leakage risk.

Future improvements include:

- Defining a clear prediction date and using only information available before it
- Improving feature discrimination
- Evaluating additional imbalance-handling approaches
- Improving precision while maintaining useful recall
- Conducting time-based validation when suitable event dates are available
- Deploying and monitoring the API in a production environment

## 11. Author

Customer Churn Prediction – Mini Production ML System

GitHub Repository:

https://github.com/Gayathri22ai/customer-churn-prediction-ml-system

