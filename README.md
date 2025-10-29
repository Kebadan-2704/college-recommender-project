# Multi-Stream College Recommendation System (MLOps Demo) V4

This project implements a complete MLOps pipeline for a **college tier recommendation system** supporting multiple academic streams: **Engineering**, **Medical**, and **Arts**.

**How it Works:**
1.  The user provides their chosen `stream` and relevant academic marks.
2.  Based on the stream, the system uses a dedicated **XGBoost model** (trained on synthetic data) to predict the most suitable college **Tier** (1, 2, or 3).
3.  The API returns the predicted tier, probabilities for all tiers, and a list of **example Coimbatore colleges** corresponding to that tier and stream.

**Input Requirements:**
* **Engineering:** `physics_score`, `chemistry_score`, `math_score`
* **Medical:** `biology_score`, `physics_score`, `chemistry_score` (based on current synthetic data)
* **Arts:** `history_score`, `economics_score` (based on current synthetic data)

**MLOps Features:**
* Multi-Stream Data Generation (`model/generate_data.py`).
* Separate Model Training per Stream (XGBoost + GridSearchCV) (`model/train_model.py`).
* Experiment Tracking (MLflow).
* Multi-Model API Serving (FastAPI - `api/app.py`).
* Automated Testing (Pytest - `tests/test_api.py`).
* Containerization (Docker - `Dockerfile`).
* CI/CD (GitHub Actions - `.github/workflows/ci.yml`).

## Quick Start (Local Setup & Run)

1.  **Clone & Setup Environment:**
    ```bash
    git clone <your-repo-url>
    cd college-recommender
    python -m venv venv
    # Activate: source venv/bin/activate (Linux/Mac) or venv\Scripts\activate (Windows)
    pip install -r requirements.txt
    ```
    *(Windows PowerShell: might need `Set-ExecutionPolicy RemoteSigned -Scope Process`)*

2.  **Generate Data & Train All Models:**
    *(This trains 3 models using GridSearchCV, takes several minutes)*
    ```bash
    # Ensure you are in the project root (college-recommender/)
    python -m model.train_model --force_regenerate
    ```
    *(Artifacts for all streams saved to `model_artifacts/`)*

3.  **Run API Server:**
    ```bash
    uvicorn api.app:app --reload --port 8000
    ```

4.  **Explore API:**
    * Open browser to `http://127.0.0.1:8000/docs`.
    * Use `/predict`. Select a `stream` and fill in the **required** marks for that stream (leave others blank or null). Execute.

5.  **Run Automated Tests:**
    ```bash
    python -m pytest
    ```

## MLflow UI

View training experiments (one run per stream):
```bash
mlflow ui