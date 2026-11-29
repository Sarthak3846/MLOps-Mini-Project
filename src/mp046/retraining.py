
import hashlib
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

from mp046.cleaning import clean_data
from mp046.config import ROOT, features, load_params
from mp046.modeling import build_pipeline, candidates


def main():
    params = load_params()

    feature_columns = features(params)
    target = params["target"]
    model_name = params["registered_model_name"]

    # --------------------------------------------------
    # 1. Verify existing MLflow model versions
    # --------------------------------------------------

    tracking_uri = f"sqlite:///{ROOT / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient()

    versions = client.search_model_versions(
        f"name='{model_name}'"
    )

    existing_versions = sorted(
        int(v.version) for v in versions
    )

    print("Existing model versions:", existing_versions)

    if existing_versions != [1]:
        raise RuntimeError(
            "Expected only model version 1. "
            "A version already exists or registry state has changed. "
            "Inspect MLflow before proceeding."
        )

    # --------------------------------------------------
    # 2. Load and clean datasets
    # --------------------------------------------------

    train_path = ROOT / params["train_path"]
    later_path = ROOT / params["later_path"]

    train_raw = pd.read_csv(train_path)
    later_raw = pd.read_csv(later_path)

    train_clean = clean_data(train_raw, params)
    later_clean = clean_data(later_raw, params)

    later_clean = later_clean.sort_values(
        ["date", "record_id"]
    ).reset_index(drop=True)

    split_index = int(len(later_clean) * 0.70)

    later_train = later_clean.iloc[:split_index].copy()
    later_check = later_clean.iloc[split_index:].copy()

    combined_train = pd.concat(
        [train_clean, later_train],
        ignore_index=True
    )

    combined_train = combined_train.sort_values(
        ["date", "record_id"]
    ).reset_index(drop=True)

    print("\nDATASET SUMMARY")
    print("----------------")
    print("Original training rows:", len(train_clean))
    print("Later training rows:", len(later_train))
    print("Final evaluation rows:", len(later_check))
    print("Combined training rows:", len(combined_train))

    # --------------------------------------------------
    # 3. Load local v1 model
    # --------------------------------------------------

    model_path = ROOT / params["model_path"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Local v1 model not found: {model_path}"
        )

    v1_model = joblib.load(model_path)

    X_check = later_check[feature_columns]
    y_check = later_check[target]

    v1_predictions = v1_model.predict(X_check)

    mae_v1 = mean_absolute_error(
        y_check,
        v1_predictions
    )

    print(f"\nV1 MAE on final 30%: {mae_v1:.4f}")

    # --------------------------------------------------
    # 4. Select the best v2 candidate
    # --------------------------------------------------

    validation_index = int(len(combined_train) * 0.80)

    model_train = combined_train.iloc[:validation_index]
    model_validation = combined_train.iloc[validation_index:]

    results = []

    for name, model_params, model in candidates(params):

        pipeline = build_pipeline(model, params)

        pipeline.fit(
            model_train[feature_columns],
            model_train[target]
        )

        predictions = pipeline.predict(
            model_validation[feature_columns]
        )

        validation_mae = mean_absolute_error(
            model_validation[target],
            predictions
        )

        results.append(
            (validation_mae, name, model_params, pipeline)
        )

        print(
            f"{name}: validation MAE = {validation_mae:.4f}"
        )

    best_mae, best_name, best_params, best_pipeline = min(
        results,
        key=lambda item: item[0]
    )

    # Refit selected model on all available v2 training data
    v2_model = clone(best_pipeline)

    v2_model.fit(
        combined_train[feature_columns],
        combined_train[target]
    )

    # --------------------------------------------------
    # 5. Evaluate v2 on untouched final 30%
    # --------------------------------------------------

    v2_predictions = v2_model.predict(X_check)

    mae_v2 = mean_absolute_error(
        y_check,
        v2_predictions
    )

    improvement = (
        (mae_v1 - mae_v2) / mae_v1
    ) * 100

    promote = mae_v2 <= 0.92 * mae_v1

    decision = (
        "promote_v2" if promote else "retain_v1"
    )

    print("\nFINAL EVALUATION")
    print("----------------")
    print(f"V1 MAE: {mae_v1:.4f}")
    print(f"V2 MAE: {mae_v2:.4f}")
    print(f"Improvement: {improvement:.2f}%")
    print(f"Decision: {decision}")

    # --------------------------------------------------
    # 6. Log v2 to the local MLflow experiment
    # --------------------------------------------------

    experiment_name = "mp046-pharmacy-sales-local"

    experiment = mlflow.get_experiment_by_name(
        experiment_name
    )

    if experiment is None:
        raise RuntimeError(
            "Local MLflow experiment not found."
        )

    print("\nArtifact location:", experiment.artifact_location)

    mlflow.set_experiment(experiment_name)

    data_sha256 = hashlib.sha256(
        train_path.read_bytes()
    ).hexdigest()

    with mlflow.start_run(
        run_name="v2_retraining"
    ) as run:

        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("model_version", "v2")
        mlflow.log_param("selected_model", best_name)
        mlflow.log_param(
            "training_rows",
            len(combined_train)
        )
        mlflow.log_param(
            "later_training_rows",
            len(later_train)
        )
        mlflow.log_param(
            "check_rows",
            len(later_check)
        )

        mlflow.log_params(best_params)

        mlflow.log_metric("mae_v2_on_check", mae_v2)
        mlflow.log_metric("mae_v1_on_check", mae_v1)
        mlflow.log_metric("validation_mae", best_mae)
        mlflow.log_metric("improvement_percent", improvement)

        mlflow.sklearn.log_model(
            v2_model,
            name="model",
            serialization_format="cloudpickle"
        )

        run_id = run.info.run_id

    # --------------------------------------------------
    # 7. Register v2
    # --------------------------------------------------

    registered_model = mlflow.register_model(
        f"runs:/{run_id}/model",
        model_name
    )

    print("\nRegistered version:", registered_model.version)

    if int(registered_model.version) != 2:
        raise RuntimeError(
            "Expected v2 to be registered as version 2. "
            "Do not register another model."
        )

    # --------------------------------------------------
    # 8. Promote only if improvement >= 8%
    # --------------------------------------------------

    if promote:

        client.set_registered_model_alias(
            model_name,
            "champion",
            registered_model.version
        )

        joblib.dump(v2_model, model_path)

        print("\nV2 promoted to champion.")
        print("Local model.joblib updated.")

    else:
        print("\nV1 retained as champion.")
        print("Local model.joblib remains unchanged.")

    # --------------------------------------------------
    # 9. Final summary
    # --------------------------------------------------

    print("\nRETRAINING SUMMARY")
    print("------------------")
    print("Selected model:", best_name)
    print(f"V1 MAE: {mae_v1:.4f}")
    print(f"V2 MAE: {mae_v2:.4f}")
    print(f"Improvement: {improvement:.2f}%")
    print("Decision:", decision)
    print("MLflow run ID:", run_id)
    print("Registered version:", registered_model.version)


if __name__ == "__main__":
    main()
