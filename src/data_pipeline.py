import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

def load_datasets(data_dir="data"):
    """Load customer, monthly usage and churn label datasets."""

    data_dir = Path(data_dir)

    customer_df = pd.read_csv(data_dir / "customer_info.csv")
    usage_df = pd.read_csv(data_dir / "usage_data.csv")
    churn_df = pd.read_csv(data_dir / "churn_labels.csv")

    return customer_df, usage_df, churn_df


def prepare_customer_data(customer_df, usage_df, churn_df):
    """Clean, aggregate and integrate the three datasets."""

    # Remove exact duplicate customer records
    customer_clean = customer_df.drop_duplicates().copy()

    # Exclude SignupDate due to conflicting customer records
    customer_clean = customer_clean.drop(columns=["SignupDate"])

    # Retain one record per customer
    customer_clean = customer_clean.drop_duplicates(
        subset="CustomerID",
        keep="first"
    ).copy()

    # Aggregate monthly usage by customer
    usage_agg = usage_df.groupby("CustomerID").agg(
        Avg_CallMinutes=("CallMinutes", "mean"),
        Total_CallMinutes=("CallMinutes", "sum"),
        Avg_DataUsageGB=("DataUsageGB", "mean"),
        Total_DataUsageGB=("DataUsageGB", "sum"),
        Avg_SMSCount=("SMSCount", "mean"),
        Total_SMSCount=("SMSCount", "sum"),
        Total_Complaints=("Complaints", "sum"),
        Avg_Complaints=("Complaints", "mean")
    ).reset_index()

    # Integrate customer information and usage
    model_df = customer_clean.merge(
        usage_agg,
        on="CustomerID",
        how="inner",
        validate="one_to_one"
    )

    # Integrate churn labels
    model_df = model_df.merge(
        churn_df,
        on="CustomerID",
        how="inner",
        validate="one_to_one"
    )

    return model_df


def engineer_usage_features(model_df, usage_df):
    """Create monthly variability and usage trend features."""

    # Calculate monthly usage variability
    usage_variability = usage_df.groupby("CustomerID").agg(
        CallMinutes_Std=("CallMinutes", "std"),
        DataUsageGB_Std=("DataUsageGB", "std"),
        SMSCount_Std=("SMSCount", "std"),
        Complaints_Std=("Complaints", "std")
    ).reset_index()

    model_df_engineered = model_df.merge(
        usage_variability,
        on="CustomerID",
        how="left"
    )

    # Sort monthly records chronologically
    usage_sorted = usage_df.copy()
    usage_sorted["Month"] = pd.to_datetime(usage_sorted["Month"])
    usage_sorted = usage_sorted.sort_values(
        ["CustomerID", "Month"]
    )

    # Compare first three and last three months
    def calculate_usage_trends(group):

        early = group.iloc[:3]
        recent = group.iloc[-3:]

        return pd.Series({
            "CallMinutes_Trend":
                recent["CallMinutes"].mean()
                - early["CallMinutes"].mean(),

            "DataUsage_Trend":
                recent["DataUsageGB"].mean()
                - early["DataUsageGB"].mean(),

            "SMSCount_Trend":
                recent["SMSCount"].mean()
                - early["SMSCount"].mean(),

            "Complaints_Trend":
                recent["Complaints"].mean()
                - early["Complaints"].mean()
        })

    usage_trends = (
        usage_sorted.groupby("CustomerID")
        .apply(calculate_usage_trends)
        .reset_index()
    )

    model_df_trends = model_df_engineered.merge(
        usage_trends,
        on="CustomerID",
        how="left"
    )

    return model_df_trends


def create_data_splits(model_df, random_state=42):
    """Create stratified 70/15/15 train, validation and test splits."""

    X = model_df.drop(columns=["CustomerID", "Churn"])
    y = model_df["Churn"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=random_state
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_state
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def run_data_pipeline(data_dir="data"):
    """Execute the complete data preparation workflow."""

    customer_df, usage_df, churn_df = load_datasets(data_dir)

    model_df = prepare_customer_data(
        customer_df,
        usage_df,
        churn_df
    )

    model_df = engineer_usage_features(
        model_df,
        usage_df
    )

    splits = create_data_splits(model_df)

    print("Data preparation completed.")
    print("Final dataset shape:", model_df.shape)
    print("Training records:", len(splits[0]))
    print("Validation records:", len(splits[1]))
    print("Test records:", len(splits[2]))

    return model_df, splits
