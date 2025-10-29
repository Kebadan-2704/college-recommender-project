# model/train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import mlflow
import mlflow.xgboost
from pathlib import Path
from model.utils import save_pickle # Correct import
import argparse
import json

DEFAULT_NUM_ROWS_PER_STREAM = 1000

# --- Configuration for each stream ---
STREAM_CONFIG = {
    "Engineering": {
        "features": ["physics_score", "chemistry_score", "math_score"],
        "model_artifact_name": "engineering_model",
        "scaler_artifact_name": "engineering_scaler_dict",
        "le_artifact_name": "engineering_label_encoder",
        "mlflow_run_name": "train_engineering_model"
    },
    "Medical": {
        "features": ["biology_score", "physics_score", "chemistry_score"],
        "model_artifact_name": "medical_model",
        "scaler_artifact_name": "medical_scaler_dict",
        "le_artifact_name": "medical_label_encoder",
        "mlflow_run_name": "train_medical_model"
    },
    "Arts": {
        "features": ["history_score", "economics_score"],
        "model_artifact_name": "arts_model",
        "scaler_artifact_name": "arts_scaler_dict",
        "le_artifact_name": "arts_label_encoder",
        "mlflow_run_name": "train_arts_model"
    }
}

def load_data(fp="data/college_data_multi_stream.csv"):
    """Loads the combined multi-stream data."""
    print(f"Loading data from {fp}...")
    return pd.read_csv(fp)

def train_stream_model(df, stream_name, config, test_size):
    """Trains and saves a model for a specific stream."""
    print(f"\n--- Training Model for Stream: {stream_name} ---")

    # Filter data for the current stream and drop rows with missing relevant scores
    stream_df = df[df['stream'] == stream_name].dropna(subset=config['features'])
    if stream_df.empty:
        print(f"⚠️ No data found for stream '{stream_name}'. Skipping training.")
        return None, None # Indicate failure

    X = stream_df[config['features']]
    y_raw = stream_df["recommended_tier"]

    # Encode labels (Tiers to numbers)
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    print(f"Target classes for {stream_name}: {list(le.classes_)}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    print(f"{stream_name} Data split: {X_train.shape[0]} train, {X_test.shape[0]} test rows.")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print(f"{stream_name} Features scaled.")

    # --- MLflow Logging ---
    with mlflow.start_run(run_name=config['mlflow_run_name']):
        mlflow.log_param("stream", stream_name)
        mlflow.log_param("features_used", ", ".join(config['features']))
        mlflow.log_param("data_rows_stream", stream_df.shape[0])
        mlflow.log_param("test_size", test_size)

        # --- Hyperparameter Tuning ---
        print(f"🚀 Starting GridSearchCV for {stream_name}...")
        model_base = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='mlogloss')
        param_grid = {
            'n_estimators': [100, 200], # Reduced grid for faster training
            'learning_rate': [0.1, 0.2],
            'max_depth': [3, 5]
        }
        grid_search = GridSearchCV(
            estimator=model_base, param_grid=param_grid,
            cv=3, n_jobs=-1, scoring='accuracy', verbose=0 # Less verbose
        )
        grid_search.fit(X_train_scaled, y_train)

        model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        print(f"✅ {stream_name} Tuning finished. Best params: {best_params}")

        # --- Evaluate & Log ---
        preds = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, preds)
        print(f"📊 {stream_name} Best Model Accuracy: {acc:.4f}")

        mlflow.log_params(best_params)
        mlflow.log_metric("accuracy", float(acc))
        mlflow.xgboost.log_model(model, config['model_artifact_name'], input_example=X_train_scaled[:5])

        # --- Save Artifacts ---
        model_path = f"model_artifacts/{config['model_artifact_name']}.pkl"
        scaler_path = f"model_artifacts/{config['scaler_artifact_name']}.pkl"
        le_path = f"model_artifacts/{config['le_artifact_name']}.pkl"

        save_pickle(model, model_path)
        scaler_dict = {'scaler': scaler, 'feature_names': config['features']}
        save_pickle(scaler_dict, scaler_path)
        save_pickle(le, le_path)

        # --- Save Evaluation Metrics ---
        report_path = f"model_artifacts/{stream_name}_classification_report.json"
        matrix_path = f"model_artifacts/{stream_name}_confusion_matrix.csv"

        cr = classification_report(y_test, preds, output_dict=True, target_names=le.classes_)
        with open(report_path, "w") as f:
            json.dump(cr, f, indent=2)
        print(f"📄 Saved {report_path}")

        cm = confusion_matrix(y_test, preds)
        np.savetxt(matrix_path, cm, delimiter=",", fmt="%d")
        print(f"🔢 Saved {matrix_path}")

        return acc, best_params # Return results for summary

def main(args):
    """Main function to generate data and train models for all streams."""
    Path("model_artifacts").mkdir(parents=True, exist_ok=True)

    # --- Data Generation ---
    data_path = Path("data/college_data_multi_stream.csv")
    if not data_path.exists() or args.force_regenerate:
        print("Data file not found or regeneration forced.")
        try:
            # Correct relative import for running as module
            from .generate_data import generate_csv
        except ImportError:
             # Fallback if run directly (less ideal)
             try:
                 from generate_data import generate_csv
             except ImportError:
                 print("❌ Error: Could not import generate_csv from generate_data.py.")
                 return
        generate_csv(rows_per_stream=args.rows_per_stream)
    else:
        print(f"Using existing data file: {data_path}")

    # --- Load Combined Data ---
    df = load_data()
    if df is None or df.empty:
        print("❌ Error loading data. Exiting.")
        return

    # --- Train Model for Each Stream ---
    mlflow.set_experiment("college_recommender_multi_stream") # One experiment for all
    print(f"\nLogging runs to MLflow experiment: 'college_recommender_multi_stream'")

    results = {}
    for stream, config in STREAM_CONFIG.items():
        accuracy, params = train_stream_model(df, stream, config, args.test_size)
        if accuracy is not None:
            results[stream] = {"accuracy": accuracy, "best_params": params}
        else:
             results[stream] = {"accuracy": "Training Skipped", "best_params": {}}

    # --- Print Summary ---
    print("\n🏁 --- Multi-Stream Training Pipeline Finished --- 🏁")
    print("\nSummary of Results:")
    for stream, result in results.items():
        if isinstance(result['accuracy'], str):
             print(f"  - {stream}: {result['accuracy']}")
        else:
             print(f"  - {stream}: Accuracy = {result['accuracy']:.4f} (Params: {result['best_params']})")
    print("\nModel artifacts saved to model_artifacts/")
    print("Experiments logged to MLflow.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train College Tier Models for Multiple Streams")
    parser.add_argument("--test_size", type=float, default=0.2,
                        help="Fraction of data for test sets.")
    parser.add_argument("--rows_per_stream", type=int, default=DEFAULT_NUM_ROWS_PER_STREAM,
                        help="Number of data rows per stream if generating.")
    parser.add_argument("--force_regenerate", action='store_true',
                        help="Force data regeneration.")
    args = parser.parse_args()
    main(args)