import time
import statistics
import requests

# API endpoint
API_URL = "http://127.0.0.1:8000/predict"

# Number of requests for profiling
NUM_REQUESTS = 100

# Sample customer input
sample_customer = {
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

latencies = []
failures = 0

print("Starting API performance profiling...")

for i in range(NUM_REQUESTS):
    try:
        start_time = time.perf_counter()

        response = requests.post(
            API_URL,
            json=sample_customer,
            timeout=10
        )

        end_time = time.perf_counter()

        if response.status_code == 200:
            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)
        else:
            failures += 1

    except requests.RequestException:
        failures += 1

if latencies:
    sorted_latencies = sorted(latencies)

    print("\nAPI Performance Results")
    print("-----------------------")
    print("Successful requests:", len(latencies))
    print("Failed requests:", failures)
    print("Mean latency:", round(statistics.mean(latencies), 3), "ms")
    print("P50 latency:", round(statistics.median(latencies), 3), "ms")
    print("P95 latency:", round(sorted_latencies[int(0.95 * (len(sorted_latencies)-1))], 3), "ms")
    print("P99 latency:", round(sorted_latencies[int(0.99 * (len(sorted_latencies)-1))], 3), "ms")
else:
    print("No successful API requests. Check whether the server is running.")

