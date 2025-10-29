# api/app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, ValidationInfo
from enum import Enum
import numpy as np
import pandas as pd
from model.utils import load_pickle
from pathlib import Path
import xgboost
from typing import Optional, Dict, List, Any
from contextlib import asynccontextmanager # <--- Import this

# --- Define College Lists (Keep as before) ---
COIMBATORE_COLLEGES = {
    "Engineering": { # ... (keep your college lists) ...
         "Tier 1": [{"name": "PSG Tech", "details": "Autonomous"}, {"name": "CIT", "details": "Govt Aided"}],
         "Tier 2": [{"name": "KCT", "details": "Autonomous"}, {"name": "GCT", "details": "Government"}],
         "Tier 3": [{"name": "SKCET", "details": "Autonomous"}, {"name": "SREC", "details": "Autonomous"}]
     },
     "Medical": { # EXAMPLE - Needs real data/tiers/names
         "Tier 1": [{"name": "Coimbatore Medical College (CMC)", "details": "Government"}],
         "Tier 2": [{"name": "PSG Institute of Medical Sciences & Research", "details": "Private"}],
         "Tier 3": [{"name": "KMCH Institute of Health Sciences", "details": "Private"}]
     },
     "Arts": { # EXAMPLE - Needs real data/tiers/names
         "Tier 1": [{"name": "PSG College of Arts and Science (PSGCAS)", "details": "Autonomous"}],
         "Tier 2": [{"name": "Government Arts College, Coimbatore", "details": "Government"}, {"name": "PSGR Krishnammal College for Women", "details": "Autonomous"}],
         "Tier 3": [{"name": "Hindusthan College of Arts and Science", "details": "Private"}, {"name": "Sri Ramakrishna Mission Vidyalaya College of Arts & Science", "details": "Aided"}]
     },
    "Other": {}
}

# --- Define Artifact Paths (Keep as before) ---
ARTIFACT_PATHS = {
    stream: { # ... (keep your paths definition) ...
         "model": Path(f"model_artifacts/{config['model_artifact_name']}.pkl"),
         "scaler_dict": Path(f"model_artifacts/{config['scaler_artifact_name']}.pkl"),
         "label_encoder": Path(f"model_artifacts/{config['le_artifact_name']}.pkl")
     }
     for stream, config in {
         "Engineering": {"model_artifact_name": "engineering_model", "scaler_artifact_name": "engineering_scaler_dict", "le_artifact_name": "engineering_label_encoder"},
         "Medical": {"model_artifact_name": "medical_model", "scaler_artifact_name": "medical_scaler_dict", "le_artifact_name": "medical_label_encoder"},
         "Arts": {"model_artifact_name": "arts_model", "scaler_artifact_name": "arts_scaler_dict", "le_artifact_name": "arts_label_encoder"}
     }.items()
}

# --- Globals for Loaded Artifacts (Keep as before) ---
loaded_artifacts: Dict[str, Dict[str, Any]] = {}

# --- Function to Load Artifacts (Removed async, Removed decorator) ---
def load_all_artifacts_sync():
    """Load ML artifacts for all supported streams."""
    global loaded_artifacts # Ensure we modify the global dictionary
    print("⏳ Loading artifacts for all streams...")
    all_loaded_successfully = True
    loaded_artifacts.clear() # Clear previous state if reloading

    for stream, paths in ARTIFACT_PATHS.items():
        print(f"--- Loading for: {stream} ---")
        try:
            stream_files_exist = all(p.exists() for p in paths.values())
            if not stream_files_exist:
                missing = [str(p) for p in paths.values() if not p.exists()]
                print(f"⚠️ Warning: Missing artifacts for {stream}: {missing}. Skipping this stream.")
                all_loaded_successfully = False
                continue

            model = load_pickle(paths["model"])
            scaler_info = load_pickle(paths["scaler_dict"])
            label_encoder = load_pickle(paths["label_encoder"])

            if not ('scaler' in scaler_info and 'feature_names' in scaler_info):
                 raise ValueError("Scaler dictionary missing 'scaler' or 'feature_names'.")
            if not hasattr(model, 'predict'):
                 raise ValueError("Loaded model object lacks 'predict' method.")
            if not hasattr(label_encoder, 'inverse_transform'):
                 raise ValueError("Loaded label encoder lacks 'inverse_transform' method.")

            loaded_artifacts[stream] = {
                "model": model, "scaler_info": scaler_info, "label_encoder": label_encoder
            }
            print(f"✅ Artifacts loaded successfully for {stream}.")
            print(f"   Features expected: {scaler_info['feature_names']}")
            print(f"   Tier classes: {list(label_encoder.classes_)}")

        except Exception as e:
            print(f"❌ Error loading artifacts for {stream}: {type(e).__name__} - {e}")
            all_loaded_successfully = False

    if not all_loaded_successfully:
        print("🚨 Warning: Failed to load artifacts for one or more streams.")
    elif not loaded_artifacts:
        print("🚨 Error: No artifacts loaded successfully for any stream.")
    else:
        print("🎉 All available artifacts loaded.")

# --- Lifespan Context Manager ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Code to run on startup
    print("Application startup: Loading models...")
    load_all_artifacts_sync() # Call the synchronous loading function
    yield
    # Code to run on shutdown (optional)
    print("Application shutdown.")
    loaded_artifacts.clear() # Clear artifacts from memory

# --- Create FastAPI App with Lifespan ---
app = FastAPI(
    title="🎓 Multi-Stream College Recommendation API",
    version="2.0",
    description="Predicts college tier based on stream and marks.",
    lifespan=lifespan # <--- Assign the lifespan manager
)

# --- Define Allowed Streams (Keep as before) ---
class StreamEnum(str, Enum):
    engineering = "Engineering"
    # ... (keep other streams) ...
    medical = "Medical"
    arts = "Arts"
    other = "Other"

# --- Define Input Schema (Keep as before) ---
class StudentInput(BaseModel):
    stream: StreamEnum = Field(..., description="Chosen academic stream.")
    # ... (keep all Optional score fields and validator) ...
    physics_score: Optional[float] = Field(None, ge=0, le=100, description="Physics score (0-100)")
    chemistry_score: Optional[float] = Field(None, ge=0, le=100, description="Chemistry score (0-100)")
    math_score: Optional[float] = Field(None, ge=0, le=100, description="Math score (0-100)")
    biology_score: Optional[float] = Field(None, ge=0, le=100, description="Biology score (0-100)")
    history_score: Optional[float] = Field(None, ge=0, le=100, description="History score (0-100)")
    economics_score: Optional[float] = Field(None, ge=0, le=100, description="Economics score (0-100)")

    @field_validator('*', mode='before')
    @classmethod
    def check_required_marks(cls, v, info: ValidationInfo):
         pass # Relying on endpoint check
         return v

    model_config = { "json_schema_extra": { "examples": [
        {"stream": "Engineering", "physics_score": 92.0, "chemistry_score": 88.0, "math_score": 95.0},
        {"stream": "Medical", "physics_score": 85.0, "chemistry_score": 90.0, "biology_score": 94.0},
        {"stream": "Arts", "history_score": 80.0, "economics_score": 85.0}
    ]}}


# --- API Endpoints (Keep /predict and / as before) ---
@app.get("/")
def read_root():
    """Provides basic information about the API."""
    return {"message": "Welcome to the Multi-Stream College Recommendation API!"}

@app.post("/predict", response_model=Dict[str, Any])
async def predict_college_tier(student_input: StudentInput):
    """
    Predicts college tier based on stream and relevant marks.
    Returns suggested Coimbatore colleges.
    """
    stream = student_input.stream.value

    if stream == StreamEnum.other.value:
        return {"status": "Stream Not Modeled", "message": f"No specific prediction model available for the '{stream}' stream."}

    # Check if artifacts for the requested stream are actually loaded
    if stream not in loaded_artifacts:
        print(f"Error: Predict called for stream '{stream}' but artifacts not loaded during startup.")
        raise HTTPException(status_code=503, detail=f"Model artifacts for the '{stream}' stream are not available due to loading issues.")

    artifacts = loaded_artifacts[stream]
    model = artifacts["model"]
    scaler_info = artifacts["scaler_info"]
    label_encoder = artifacts["label_encoder"]
    expected_features = scaler_info["feature_names"]

    try:
        input_data = {}
        missing_features = []
        for feature in expected_features:
            input_val = getattr(student_input, feature, None)
            if input_val is None:
                missing_features.append(feature)
            input_data[feature] = [input_val]

        if missing_features:
            raise HTTPException(
                status_code=422,
                detail=f"Missing required score(s) for the '{stream}' stream: {', '.join(missing_features)}. "
                       f"Please provide: {', '.join(expected_features)}."
            )

        features_df = pd.DataFrame(input_data)[expected_features]
        features_scaled = scaler_info['scaler'].transform(features_df)
        pred_idx = model.predict(features_scaled)[0]
        proba = model.predict_proba(features_scaled)[0]
        predicted_tier = label_encoder.inverse_transform([pred_idx])[0]

        probabilities = [
            {"tier": label_encoder.classes_[i], "probability": round(float(prob), 4)}
            for i, prob in enumerate(proba)
        ]
        probabilities_sorted = sorted(probabilities, key=lambda x: x['probability'], reverse=True)
        suggested_colleges = COIMBATORE_COLLEGES.get(stream, {}).get(predicted_tier, [])

        return {
            "status": "Success",
            "requested_stream": stream,
            "predicted_tier": predicted_tier,
            "tier_probabilities": probabilities_sorted,
            "suggested_colleges_coimbatore": suggested_colleges
        }

    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        print(f"❌ Prediction Error for stream '{stream}': {type(e).__name__} - {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred during prediction for the {stream} stream.")