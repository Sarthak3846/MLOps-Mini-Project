import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error
from mp046.config import ROOT, features, load_params
from mp046.cleaning import clean_data

def calculate_psi(reference, current, bins=10, epsilon=1e-6):
    """
    Calculate Population Stability Index between two distributions.

    reference: feature values from cleaned training data
    current: feature values from cleaned later data
    bins: number of equal-width bins
    """

    reference = pd.Series(reference).dropna().to_numpy()
    current = pd.Series(current).dropna().to_numpy()

    if len(reference) == 0 or len(current) == 0:
        raise ValueError("Both datasets must contain valid observations.")

    min_value = reference.min()
    max_value = reference.max()

    # Handle features with constant values.
    if min_value == max_value:
        min_value -= 0.5
        max_value += 0.5

    edges = np.linspace(min_value, max_value, bins + 1)

    # Keep observations outside the reference range in edge bins.
    reference = np.clip(reference, min_value, max_value)
    current = np.clip(current, min_value, max_value)

    reference_counts, _ = np.histogram(reference, bins=edges)
    current_counts, _ = np.histogram(current, bins=edges)

    reference_pct = reference_counts / len(reference)
    current_pct = current_counts / len(current)

    # Avoid log(0) when a bin has no observations.
    reference_pct = np.clip(reference_pct, epsilon, None)
    current_pct = np.clip(current_pct, epsilon, None)

    psi = np.sum(
        (reference_pct - current_pct)
        * np.log(reference_pct / current_pct)
    )

    return float(psi)
def calculate_feature_drift(train_df, later_df, numeric_features):
    results = {}

    for feature in numeric_features:
        results[feature] = calculate_psi(
            train_df[feature],
            later_df[feature],
            bins=10
        )

    return results
def run_drift_monitoring():
    params = load_params()

    # Load original datasets
    train_path = ROOT / params["train_path"]
    later_path = ROOT / params["later_path"]

    train_raw = pd.read_csv(train_path)
    later_raw = pd.read_csv(later_path)

    # Apply the existing project cleaning pipeline
    train_clean = clean_data(train_raw, params)
    later_clean = clean_data(later_raw, params)

    numeric_features = params["numeric_features"]

    # Calculate PSI for every numeric feature
    results = calculate_feature_drift(
        train_clean,
        later_clean,
        numeric_features
    )

    # Sort results from highest to lowest drift
    results = dict(
        sorted(results.items(), key=lambda item: item[1], reverse=True)
    )

    print("\nDATASET INFORMATION")
    print("-------------------")
    print(f"Train rows: {len(train_clean)}")
    print(f"Later rows: {len(later_clean)}")

    print("\nPOPULATION STABILITY INDEX")
    print("--------------------------")

    for feature, psi in results.items():
        print(f"{feature:30s}: {psi:.6f}")

    most_drifted = max(results, key=results.get)

    print("\nMOST DRIFTED FEATURE")
    print("--------------------")
    print(f"{most_drifted}: {results[most_drifted]:.6f}")

    return results
def evaluate_v1_by_group():
    params = load_params()

    # Load the existing v1 model
    model_path = ROOT / params["model_path"]
    model = joblib.load(model_path)

    # Load and clean later dataset
    later_path = ROOT / params["later_path"]
    later_raw = pd.read_csv(later_path)
    later_clean = clean_data(later_raw, params)

    feature_columns = features(params)
    target = params["target"]

    # Generate predictions
    X = later_clean[feature_columns]
    y_true = later_clean[target]
    predictions = model.predict(X)

    # Store actual and predicted values
    evaluation = later_clean[["locality"]].copy()
    evaluation["actual"] = y_true.to_numpy()
    evaluation["predicted"] = predictions

    evaluation["absolute_error"] = (
        evaluation["actual"] - evaluation["predicted"]
    ).abs()

    # Calculate MAE separately for each locality
    group_mae = (
        evaluation.groupby("locality")["absolute_error"]
        .mean()
        .to_dict()
    )

    group_mae = dict(
        sorted(
            group_mae.items(),
            key=lambda item: item[1],
            reverse=True
        )
    )

    print("\nV1 MODEL: MAE BY LOCALITY")
    print("-------------------------")

    for locality, mae in group_mae.items():
        print(f"{locality:20s}: {mae:.4f}")

    worst_group = max(group_mae, key=group_mae.get)

    print("\nWORST SERVED LOCALITY")
    print("---------------------")
    print(f"{worst_group}: {group_mae[worst_group]:.4f}")

    return group_mae
if __name__ == "__main__":
    run_drift_monitoring()
    evaluate_v1_by_group()