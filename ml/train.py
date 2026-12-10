"""
MACHINEGUARD - ML Training Pipeline
-----------------------------------
Beginner-friendly, reliable predictive maintenance training script for a college
prototype IoT system (ESP32 -> MQTT -> FastAPI -> ML model).

Run from inside the ml/ directory:
    python train.py
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend so plots save cleanly without a GUI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


# ---------------------------------------------------------------------------
# 1. Fixed Paths and Hardware Feature Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Fixed feature order shared between training and FastAPI / predict.py inference
HARDWARE_FEATURES = ["vibration_rms", "temperature_motor", "current", "rpm"]
CLASS_LABELS = ["Normal", "Failure"]
RANDOM_STATE = 42

# Conservative, hardware-faithful column mapping rules.
# Only columns that genuinely measure the same physical quantity are mapped.
FEATURE_CANDIDATES = {
    "vibration_rms": [
        "vibration_rms",
        "vibration",
        "vibration_level_mm_s",
    ],
    "temperature_motor": [
        "temperature_motor",
        "motor_temperature",
        "motor_temp",
    ],
    "current": [
        "current",
        "current_phase_avg",
        "motor_current",
    ],
    "rpm": [
        "rpm",
        "rotation_speed",
        "rotational_speed",
        "motor_rpm",
    ],
}

# Candidate binary failure target names in priority order
TARGET_CANDIDATES = [
    "failure_within_24h",
    "machine_failure",
    "failure",
    "target",
    "label",
]


def ensure_directories() -> None:
    """Create required output folders if they do not exist."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_all_datasets(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Load all .csv and .xlsx datasets from ml/data/."""
    if not data_dir.exists():
        print("Dataset not found. Place your CSV inside ml/data/.")
        sys.exit(1)

    files = sorted(
        [p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in {".csv", ".xlsx"}]
    )
    if not files:
        print("Dataset not found. Place your CSV inside ml/data/.")
        sys.exit(1)

    datasets: dict[str, pd.DataFrame] = {}
    for file_path in files:
        if file_path.suffix.lower() == ".csv":
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)
        datasets[file_path.name] = df

    return datasets


def find_matching_column(columns: list[str], candidates: list[str]) -> str | None:
    """Find the first matching column name (case-insensitive) from candidates."""
    lower_to_actual = {col.lower(): col for col in columns}
    for candidate in candidates:
        if candidate.lower() in lower_to_actual:
            return lower_to_actual[candidate.lower()]
    return None


def inspect_dataset(name: str, df: pd.DataFrame) -> dict:
    """Print Step A summary for a single dataset and determine hardware mappings."""
    print("\n" + "=" * 75)
    print(f"DATASET INSPECTION: {name}")
    print("=" * 75)

    rows, cols = df.shape
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    missing_counts = df.isna().sum()
    missing_nonzero = missing_counts[missing_counts > 0].to_dict()
    duplicate_count = int(df.duplicated().sum())

    print(f"Rows: {rows} | Columns: {cols}")
    print(f"Column names: {list(df.columns)}")
    print(f"Missing values: {missing_nonzero if missing_nonzero else 'None (0)'}")
    print(f"Duplicate rows: {duplicate_count}")
    print(f"Numeric columns ({len(numeric_cols)}): {numeric_cols}")
    print(f"Categorical/text columns ({len(categorical_cols)}): {categorical_cols}")

    # Detect candidate targets
    found_targets = [
        col for col in df.columns
        if col.lower() in TARGET_CANDIDATES or "failure" in col.lower()
    ]
    selected_target = find_matching_column(list(df.columns), TARGET_CANDIDATES)

    print(f"Candidate target column(s): {found_targets if found_targets else 'None found'}")
    if selected_target is not None:
        class_dist = df[selected_target].value_counts(dropna=False).to_dict()
        print(f"Selected binary target: '{selected_target}' | Class distribution: {class_dist}")
    else:
        print("Selected binary target: None (no binary failure/target/label column found)")

    # Map dataset columns to the 4 ESP32 hardware features
    feature_mapping: dict[str, str | None] = {}
    for hw_feature in HARDWARE_FEATURES:
        feature_mapping[hw_feature] = find_matching_column(
            list(df.columns), FEATURE_CANDIDATES[hw_feature]
        )

    return {
        "name": name,
        "rows": rows,
        "cols": cols,
        "missing": missing_nonzero,
        "duplicates": duplicate_count,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "found_targets": found_targets,
        "target": selected_target,
        "feature_mapping": feature_mapping,
    }


def print_mapping_table(inspections: list[dict]) -> None:
    """Print a clean table showing hardware feature mappings across all datasets."""
    print("\n" + "=" * 75)
    print("HARDWARE FEATURE MAPPING TABLE (ESP32 Payload Features)")
    print("=" * 75)

    table_rows = []
    for info in inspections:
        row = {"Dataset": info["name"]}
        for hw_feat in HARDWARE_FEATURES:
            row[hw_feat] = info["feature_mapping"][hw_feat] or "MISSING"
        row["Target"] = info["target"] or "MISSING"
        table_rows.append(row)

    mapping_df = pd.DataFrame(table_rows)
    print(mapping_df.to_string(index=False))


def decide_usable_datasets(inspections: list[dict]) -> tuple[list[dict], list[dict]]:
    """
    Step B: Decide which datasets are usable and why.
    Excludes datasets lacking a failure target or missing most hardware features.
    """
    usable = []
    excluded = []

    print("\n" + "=" * 75)
    print("STEP B - DATASET SELECTION DECISIONS")
    print("=" * 75)

    for info in inspections:
        mapped_count = sum(1 for v in info["feature_mapping"].values() if v is not None)
        missing_features = [k for k, v in info["feature_mapping"].items() if v is None]

        if info["target"] is None:
            reason = (
                f"Excluded: no valid failure target column found "
                f"(and missing {len(missing_features)}/4 hardware features: {missing_features})."
            )
            print(f"[EXCLUDE] {info['name']} -> {reason}")
            excluded.append({**info, "reason": reason})
            continue

        if mapped_count < 3:
            reason = (
                f"Excluded: lacks most ESP32 hardware features "
                f"(missing: {missing_features})."
            )
            print(f"[EXCLUDE] {info['name']} -> {reason}")
            excluded.append({**info, "reason": reason})
            continue

        if missing_features:
            print(
                f"[WARN] {info['name']} is missing hardware feature(s): {missing_features}"
            )

        # Assess how closely column definitions match the physical ESP32 hardware
        exact_matches = sum(
            1 for hw_feat, src_col in info["feature_mapping"].items()
            if src_col is not None and (
                src_col == hw_feat
                or (hw_feat == "current" and src_col == "current_phase_avg")
            )
        )
        info["hardware_alignment_score"] = exact_matches
        print(
            f"[KEEP]    {info['name']} -> target='{info['target']}', "
            f"mapped {mapped_count}/4 hardware features (alignment={exact_matches}/4)."
        )
        usable.append(info)

    if len(usable) > 1:
        print(
            "\nNote on combining datasets: The usable datasets use different target "
            "definitions ('failure_within_24h' vs 'machine_failure') and different sensor "
            "scales (e.g., vibration_rms 0.35-10.0 vs generic vibration 0.21-0.82). "
            "To avoid corrupting the model, they are trained separately and compared."
        )

    return usable, excluded


def clean_dataset(df: pd.DataFrame, info: dict) -> pd.DataFrame:
    """
    Minimal, leak-free cleaning:
    - Remove exact duplicate rows
    - Rename mapped columns to the fixed HARDWARE_FEATURES order
    - Convert values to numeric, turning invalid strings/inf/negative physical counts into NaN
      (Missing values are imputed LATER inside the sklearn Pipeline using training medians only.)
    - Validate binary target values (0/1)
    """
    missing_features = [f for f in HARDWARE_FEATURES if info["feature_mapping"][f] is None]
    if missing_features:
        raise ValueError(
            f"Required hardware features missing in {info['name']}: {missing_features}"
        )

    target_col = info["target"]
    if not target_col or target_col not in df.columns:
        raise ValueError(f"Target column missing or unclear in {info['name']}.")

    # Drop exact duplicate rows before selecting columns
    df_clean = df.drop_duplicates().copy()

    # Build a clean dataframe with exact fixed column order + target
    rename_map = {info["feature_mapping"][hw]: hw for hw in HARDWARE_FEATURES}
    selected_cols = [info["feature_mapping"][hw] for hw in HARDWARE_FEATURES] + [target_col]
    df_clean = df_clean[selected_cols].rename(columns=rename_map)

    # Coerce feature columns to valid numeric values
    for col in HARDWARE_FEATURES:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
        df_clean[col] = df_clean[col].replace([np.inf, -np.inf], np.nan)

    # Physical sanity check: vibration_rms, current, and rpm cannot be negative
    for non_negative_col in ["vibration_rms", "current", "rpm"]:
        df_clean.loc[df_clean[non_negative_col] < 0, non_negative_col] = np.nan

    # Validate target column (drop missing/invalid target rows)
    df_clean[target_col] = pd.to_numeric(df_clean[target_col], errors="coerce")
    df_clean = df_clean.dropna(subset=[target_col])
    df_clean[target_col] = df_clean[target_col].astype(int)

    unique_targets = sorted(df_clean[target_col].unique().tolist())
    if not set(unique_targets).issubset({0, 1}):
        raise ValueError(
            f"Target '{target_col}' in {info['name']} must be binary (0/1), found: {unique_targets}"
        )

    return df_clean


def build_model_pipelines() -> dict[str, Pipeline]:
    """
    Build the 4 classification pipelines with default model parameters.
    Preprocessing (SimpleImputer, and StandardScaler for Logistic Regression)
    lives inside each Pipeline so it is fit ONLY on X_train (no data leakage).
    """
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(random_state=RANDOM_STATE)),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("model", DecisionTreeClassifier(random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestClassifier(random_state=RANDOM_STATE)),
            ]
        ),
        "XGBoost": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("model", XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss")),
            ]
        ),
    }


def evaluate_dataset(dataset_name: str, df_clean: pd.DataFrame, target_col: str) -> dict:
    """Split data, train all 4 models, evaluate on test set, and return results."""
    print("\n" + "=" * 75)
    print(f"TRAINING & EVALUATION ON: {dataset_name} (target: {target_col})")
    print("=" * 75)

    X = df_clean[HARDWARE_FEATURES]
    y = df_clean[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print(f"Total clean rows : {len(df_clean)}")
    print(f"Training samples : {len(X_train)}")
    print(f"Testing samples  : {len(X_test)}")

    pipelines = build_model_pipelines()
    results = []

    for model_name, pipeline in pipelines.items():
        # Fit preprocessing + model strictly on training data
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        accuracy = float(accuracy_score(y_test, y_pred))
        # Binary failure class (pos_label=1) precision, recall, and F1
        precision = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
        recall = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
        cm = confusion_matrix(y_test, y_pred)

        # Composite score prioritizes Recall and F1 because missing a failure is costly
        composite_score = 0.45 * recall + 0.35 * f1 + 0.20 * accuracy

        print(f"\n--- {model_name} ---")
        print(
            f"Accuracy: {accuracy:.4f} | Precision (Failure): {precision:.4f} | "
            f"Recall (Failure): {recall:.4f} | F1 (Failure): {f1:.4f}"
        )
        print("Confusion Matrix (rows=Actual [Normal, Failure], cols=Predicted):")
        print(cm)
        print("Classification Report:")
        print(classification_report(y_test, y_pred, target_names=CLASS_LABELS, zero_division=0))

        results.append(
            {
                "dataset": dataset_name,
                "target": target_col,
                "model_name": model_name,
                "pipeline": pipeline,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "composite_score": composite_score,
                "confusion_matrix": cm,
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "class_counts": y.value_counts().sort_index().to_dict(),
            }
        )

    return {
        "dataset": dataset_name,
        "target": target_col,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "class_counts": y.value_counts().sort_index().to_dict(),
        "model_results": results,
    }


def save_visualizations(
    eval_outputs: list[dict],
    comparison_df: pd.DataFrame,
    best_result: dict,
) -> None:
    """Save class distribution, model comparison, confusion matrix, and feature importance charts."""
    sns.set_theme(style="whitegrid")

    # 1. Class distribution plot
    n_datasets = len(eval_outputs)
    fig, axes = plt.subplots(1, n_datasets, figsize=(6 * n_datasets, 4.5), squeeze=False)
    for idx, eval_info in enumerate(eval_outputs):
        ax = axes[0, idx]
        counts = eval_info["class_counts"]
        labels = [f"{CLASS_LABELS[k]} ({k})" for k in counts.keys()]
        values = list(counts.values())
        bars = ax.bar(labels, values, color=["#4c72b0", "#dd8452"])
        ax.set_title(f"{eval_info['dataset']}\nTarget: {eval_info['target']}")
        ax.set_ylabel("Row Count")
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{int(height)}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "class_distribution.png", dpi=150)
    plt.close()

    # 2. Model comparison plot
    melted = comparison_df.melt(
        id_vars=["dataset", "model"],
        value_vars=["accuracy", "precision", "recall", "f1_score"],
        var_name="Metric",
        value_name="Score",
    )
    g = sns.catplot(
        data=melted,
        x="model",
        y="Score",
        hue="Metric",
        col="dataset",
        kind="bar",
        height=4.8,
        aspect=1.25,
    )
    g.set_titles("{col_name}")
    g.set(ylim=(0, 1.05))
    for ax in g.axes.flat:
        ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_comparison.png", dpi=150)
    plt.close()

    # 3. Confusion matrix for the selected best model
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(
        best_result["confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
    )
    plt.title(
        f"Confusion Matrix - {best_result['model_name']}\n({best_result['dataset']})"
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # 4. Feature importance for the selected best model (if supported)
    estimator = best_result["pipeline"].named_steps["model"]
    importances = None
    importance_label = "Importance"
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importances = np.abs(estimator.coef_[0])
        importance_label = "|Coefficient|"

    if importances is not None:
        imp_df = pd.DataFrame(
            {"Feature": HARDWARE_FEATURES, importance_label: importances}
        ).sort_values(by=importance_label, ascending=True)

        plt.figure(figsize=(6.5, 4.0))
        plt.barh(imp_df["Feature"], imp_df[importance_label], color="#4c72b0")
        plt.title(
            f"Feature Importance - {best_result['model_name']}\n({best_result['dataset']})"
        )
        plt.xlabel(importance_label)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "feature_importance.png", dpi=150)
        plt.close()


def select_best_model(usable_infos: list[dict], eval_outputs: list[dict]) -> dict:
    """
    Choose the best model from the dataset that best matches ESP32 hardware,
    using a combination of Recall, F1-score, and Accuracy (never Accuracy alone).
    """
    best_alignment = max(info["hardware_alignment_score"] for info in usable_infos)
    aligned_dataset_names = {
        info["name"]
        for info in usable_infos
        if info["hardware_alignment_score"] == best_alignment
    }

    candidates = [
        res
        for eval_out in eval_outputs
        for res in eval_out["model_results"]
        if res["dataset"] in aligned_dataset_names
    ]

    # Sort by composite score (0.45*Recall + 0.35*F1 + 0.20*Accuracy), then Recall, then F1
    best_result = max(
        candidates,
        key=lambda r: (r["composite_score"], r["recall"], r["f1_score"], r["accuracy"]),
    )
    return best_result


def save_artifacts(
    best_result: dict,
    usable_infos: list[dict],
    excluded_infos: list[dict],
    comparison_df: pd.DataFrame,
) -> None:
    """Save model.pkl, model_metadata.json, and model_comparison.csv."""
    model_path = MODELS_DIR / "model.pkl"
    metadata_path = MODELS_DIR / "model_metadata.json"
    comparison_path = MODELS_DIR / "model_comparison.csv"

    joblib.dump(best_result["pipeline"], model_path)
    comparison_df.to_csv(comparison_path, index=False)

    step_names = [name for name, _ in best_result["pipeline"].steps]
    scaler_desc = (
        "StandardScaler() fitted on training set only"
        if "scaler" in step_names
        else "None (tree-based model does not require feature scaling)"
    )

    metadata = {
        "model_name": best_result["model_name"],
        "features": HARDWARE_FEATURES,
        "feature_order": HARDWARE_FEATURES,
        "target": best_result["target"],
        "classes": CLASS_LABELS,
        "class_mapping": {"0": CLASS_LABELS[0], "1": CLASS_LABELS[1]},
        "preprocessing": {
            "missing_values": "SimpleImputer(strategy='median') fitted on training set only",
            "scaling": scaler_desc,
            "pipeline_steps": step_names,
        },
        "training_date": datetime.now(timezone.utc).isoformat(),
        "datasets_used": [best_result["dataset"]],
        "datasets_evaluated": [info["name"] for info in usable_infos],
        "datasets_excluded": [
            {"dataset": info["name"], "reason": info["reason"]} for info in excluded_infos
        ],
        "train_samples": best_result["train_samples"],
        "test_samples": best_result["test_samples"],
        "metrics": {
            "accuracy": round(best_result["accuracy"], 4),
            "precision": round(best_result["precision"], 4),
            "recall": round(best_result["recall"], 4),
            "f1_score": round(best_result["f1_score"], 4),
        },
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def main() -> None:
    ensure_directories()

    # 1. Load datasets
    raw_datasets = load_all_datasets(DATA_DIR)

    # 2. Inspect each dataset separately
    inspections = [inspect_dataset(name, df) for name, df in raw_datasets.items()]
    print_mapping_table(inspections)

    # Decide which datasets are usable
    usable_infos, excluded_infos = decide_usable_datasets(inspections)
    if not usable_infos:
        print("Error: No usable datasets found with required hardware features and a failure target.")
        sys.exit(1)

    # 3-7. Clean, prepare features, split, train, and evaluate per usable dataset
    eval_outputs = []
    for info in usable_infos:
        try:
            df_clean = clean_dataset(raw_datasets[info["name"]], info)
        except ValueError as err:
            print(f"Error preparing {info['name']}: {err}")
            sys.exit(1)

        eval_out = evaluate_dataset(info["name"], df_clean, info["target"])
        eval_outputs.append(eval_out)

    # 8. Build comparison table
    comparison_rows = []
    for eval_out in eval_outputs:
        for r in eval_out["model_results"]:
            comparison_rows.append(
                {
                    "dataset": r["dataset"],
                    "model": r["model_name"],
                    "accuracy": round(r["accuracy"], 4),
                    "precision": round(r["precision"], 4),
                    "recall": round(r["recall"], 4),
                    "f1_score": round(r["f1_score"], 4),
                }
            )
    comparison_df = pd.DataFrame(comparison_rows)

    print("\n" + "=" * 75)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 75)
    print(comparison_df.to_string(index=False))

    # 9. Select best model
    best_result = select_best_model(usable_infos, eval_outputs)

    # 10-13. Save model.pkl, metadata, metrics CSV, and visualizations
    save_artifacts(best_result, usable_infos, excluded_infos, comparison_df)
    save_visualizations(eval_outputs, comparison_df, best_result)

    # 14. Print final summary
    print("\n" + "=" * 75)
    print("FINAL TRAINING SUMMARY")
    print("=" * 75)
    print(f"Selected dataset     : {best_result['dataset']} (target: {best_result['target']})")
    print(f"Selected model       : {best_result['model_name']}")
    print(f"Features (in order)  : {HARDWARE_FEATURES}")
    print(f"Train / Test samples : {best_result['train_samples']} / {best_result['test_samples']}")
    print(
        f"Test Metrics         : Accuracy={best_result['accuracy']:.4f}, "
        f"Precision={best_result['precision']:.4f}, "
        f"Recall={best_result['recall']:.4f}, "
        f"F1={best_result['f1_score']:.4f}"
    )
    print(f"Saved model          : {MODELS_DIR / 'model.pkl'}")
    print(f"Saved metadata       : {MODELS_DIR / 'model_metadata.json'}")
    print(f"Saved comparison CSV : {MODELS_DIR / 'model_comparison.csv'}")
    print(f"Saved charts         : {RESULTS_DIR}")


if __name__ == "__main__":
    main()
