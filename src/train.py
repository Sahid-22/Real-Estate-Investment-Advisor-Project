"""Train classification and regression models for investment recommendations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

sys.path.append(str(Path(__file__).resolve().parent))
from preprocess import (  # noqa: E402
    DATA_PATH,
    build_model_frame,
    fit_market_profile_from_raw,
    get_feature_policy,
    load_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Real Estate Investment Advisor models.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Path to india_housing_prices.csv")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR, help="Directory for model artifacts")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR, help="Directory for metrics artifacts")
    parser.add_argument("--test-size", type=float, default=0.2, help="Holdout share for evaluation")
    parser.add_argument("--sample-size", type=int, default=0, help="Optional training sample size for quick runs")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")
    return parser.parse_args()


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [column for column in X.columns if column not in numeric_features]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=25)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_classifier(X: pd.DataFrame, random_state: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(X)),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=0.055,
                    max_iter=110,
                    max_leaf_nodes=31,
                    l2_regularization=0.08,
                    early_stopping=True,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_regressor(X: pd.DataFrame, random_state: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(X)),
            (
                "model",
                HistGradientBoostingRegressor(
                    loss="squared_error",
                    learning_rate=0.055,
                    max_iter=130,
                    max_leaf_nodes=31,
                    l2_regularization=0.08,
                    early_stopping=True,
                    random_state=random_state,
                ),
            ),
        ]
    )


def evaluate_classifier(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    return {
        "classification_accuracy": float(accuracy_score(y_test, predictions)),
        "classification_precision": float(precision_score(y_test, predictions, zero_division=0)),
        "classification_recall": float(recall_score(y_test, predictions, zero_division=0)),
        "classification_f1": float(f1_score(y_test, predictions, zero_division=0)),
        "classification_roc_auc": float(roc_auc_score(y_test, probabilities)),
    }


def evaluate_regressor(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    mape = float(np.mean(np.abs((y_test - predictions) / np.maximum(y_test, 1e-9))) * 100)
    return {
        "regression_mae_lakhs": float(mae),
        "regression_rmse_lakhs": rmse,
        "regression_mape_pct": mape,
        "regression_r2": float(r2_score(y_test, predictions)),
    }


def top_permutation_features(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    scoring: str,
    random_state: int,
    sample_size: int = 2000,
) -> list[dict[str, float]]:
    if len(X) > sample_size:
        X_sample = X.sample(sample_size, random_state=random_state)
        y_sample = y.loc[X_sample.index]
    else:
        X_sample = X
        y_sample = y

    importance = permutation_importance(
        model,
        X_sample,
        y_sample,
        n_repeats=3,
        random_state=random_state,
        scoring=scoring,
        n_jobs=1,
    )
    rows = []
    for column, mean, std in zip(X_sample.columns, importance.importances_mean, importance.importances_std):
        rows.append({"feature": column, "importance_mean": float(mean), "importance_std": float(std)})
    rows.sort(key=lambda item: item["importance_mean"], reverse=True)
    return rows[:15]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def maybe_log_mlflow(
    disabled: bool,
    metrics: dict[str, float],
    params: dict[str, Any],
    artifact_paths: list[Path],
    classifier: Pipeline,
    regressor: Pipeline,
) -> None:
    if disabled:
        return

    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    mlflow.set_experiment("real-estate-investment-advisor")
    with mlflow.start_run(run_name="advanced-real-estate-advisor"):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for artifact_path in artifact_paths:
            mlflow.log_artifact(str(artifact_path))
        mlflow.sklearn.log_model(classifier, name="classifier")
        mlflow.sklearn.log_model(regressor, name="regressor")


def main() -> None:
    args = parse_args()
    start = perf_counter()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    raw = load_data(args.data)

    if args.sample_size and args.sample_size < len(raw):
        raw = raw.sample(args.sample_size, random_state=args.random_state)

    raw_train, raw_test = train_test_split(
        raw,
        test_size=args.test_size,
        shuffle=True,
        random_state=args.random_state,
    )

    market_profile = fit_market_profile_from_raw(raw_train)
    X_train, y_train_class, y_train_reg, train_engineered, feature_columns = build_model_frame(
        raw_train,
        market_profile=market_profile,
    )
    X_test, y_test_class, y_test_reg, test_engineered, _ = build_model_frame(
        raw_test,
        market_profile=market_profile,
        feature_columns=feature_columns,
    )

    classifier = build_classifier(X_train, args.random_state)
    regressor = build_regressor(X_train, args.random_state)

    classifier.fit(X_train, y_train_class)
    regressor.fit(X_train, y_train_reg)

    metrics = {
        **evaluate_classifier(classifier, X_test, y_test_class),
        **evaluate_regressor(regressor, X_test, y_test_reg),
    }

    feature_importance = {
        "classifier": top_permutation_features(
            classifier,
            X_test,
            y_test_class,
            scoring="f1",
            random_state=args.random_state,
        ),
        "regressor": top_permutation_features(
            regressor,
            X_test,
            y_test_reg,
            scoring="neg_mean_absolute_error",
            random_state=args.random_state,
        ),
    }

    elapsed_seconds = perf_counter() - start
    training_summary = {
        "rows": int(len(raw)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features": feature_columns,
        "feature_count": int(len(feature_columns)),
        "train_class_balance": y_train_class.value_counts(normalize=True).sort_index().to_dict(),
        "test_class_balance": y_test_class.value_counts(normalize=True).sort_index().to_dict(),
        "investment_threshold": market_profile.investment_threshold,
        "roi_threshold_pct": market_profile.roi_threshold_pct,
        "livability_threshold": market_profile.livability_threshold,
        "liquidity_threshold": market_profile.liquidity_threshold,
        "market_position_threshold": market_profile.market_position_threshold,
        "risk_threshold": market_profile.risk_threshold,
        "profile_fit_scope": "training_split_only",
        "train_good_investment_rate": float(train_engineered["good_investment"].mean()),
        "test_good_investment_rate": float(test_engineered["good_investment"].mean()),
        "elapsed_seconds": round(elapsed_seconds, 2),
        "data_path": str(args.data),
    }
    feature_policy = get_feature_policy()

    bundle = {
        "classifier": classifier,
        "regressor": regressor,
        "feature_columns": feature_columns,
        "market_profile": market_profile.to_dict(),
        "metrics": metrics,
        "feature_importance": feature_importance,
        "training_summary": training_summary,
        "feature_policy": feature_policy,
    }

    model_bundle_path = args.models_dir / "model_bundle.pkl"
    metrics_path = args.reports_dir / "model_metrics.json"
    importance_path = args.reports_dir / "feature_importance.json"
    schema_path = args.reports_dir / "feature_schema.json"

    joblib.dump(bundle, model_bundle_path)
    joblib.dump(classifier, args.models_dir / "classifier.pkl")
    joblib.dump(regressor, args.models_dir / "regressor.pkl")
    joblib.dump(feature_columns, args.models_dir / "train_columns.pkl")

    write_json(metrics_path, {"metrics": metrics, "training_summary": training_summary})
    write_json(importance_path, feature_importance)
    write_json(
        schema_path,
        {
            "feature_columns": feature_columns,
            "market_profile": market_profile.to_dict(),
            "feature_policy": feature_policy,
        },
    )

    params = {
        "test_size": args.test_size,
        "sample_size": args.sample_size,
        "random_state": args.random_state,
        "classifier": "HistGradientBoostingClassifier",
        "regressor": "HistGradientBoostingRegressor",
    }
    maybe_log_mlflow(
        disabled=args.no_mlflow,
        metrics=metrics,
        params=params,
        artifact_paths=[metrics_path, importance_path, schema_path],
        classifier=classifier,
        regressor=regressor,
    )

    print("Training completed")
    print(f"Rows used: {len(raw):,}")
    print(f"Train/Test rows: {len(X_train):,}/{len(X_test):,}")
    print(f"Feature count: {len(feature_columns)}")
    print(f"Classifier F1: {metrics['classification_f1']:.4f}")
    print(f"Regressor MAE: {metrics['regression_mae_lakhs']:.2f} lakhs")
    print(f"Saved bundle: {model_bundle_path}")


if __name__ == "__main__":
    main()
