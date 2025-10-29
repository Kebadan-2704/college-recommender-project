# tests/test_api.py
import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport
import sys
from pathlib import Path
from contextlib import asynccontextmanager # Need this for LifespanManager

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from api.app import app # Import the FastAPI app instance
except ImportError as e:
    pytest.fail(f"Failed to import FastAPI app: {e}. Check structure and api/app.py.")

# Async fixture using LifespanManager for robust startup/shutdown
@pytest_asyncio.fixture(scope="session")
async def test_client():
    print("\nSetting up test client with LifespanManager...")
    # Explicitly manage lifespan before creating the client
    async with app.router.lifespan_context(app):
        print("Lifespan startup phase complete.")
        # Now create the client *after* startup has finished
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            print("Test client initialized.")
            yield client
        print("Test client shutdown.")
    print("Lifespan shutdown phase complete.")


# --- Test Cases (remain async) ---

@pytest.mark.asyncio
async def test_read_root(test_client: AsyncClient):
    """Test the root endpoint '/'."""
    response = await test_client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()

# --- Engineering Stream Tests ---
@pytest.mark.asyncio
async def test_predict_engineering_success_tier1(test_client: AsyncClient):
    """Test successful prediction for Engineering stream (high scores)."""
    payload = {"stream": "Engineering", "physics_score": 95, "chemistry_score": 92, "math_score": 98}
    response = await test_client.post("/predict", json=payload)
    assert response.status_code == 200, f"Expected 200, got {response.status_code}. Response: {response.text}"
    data = response.json()
    assert data.get("status") == "Success"
    assert data.get("requested_stream") == "Engineering"
    assert "predicted_tier" in data
    assert len(data.get("suggested_colleges_coimbatore", [])) >= 0

@pytest.mark.asyncio
async def test_predict_engineering_success_tier3(test_client: AsyncClient):
    """Test successful prediction for Engineering stream (low scores)."""
    payload = {"stream": "Engineering", "physics_score": 50, "chemistry_score": 45, "math_score": 42}
    response = await test_client.post("/predict", json=payload)
    assert response.status_code == 200, f"Expected 200, got {response.status_code}. Response: {response.text}"
    data = response.json()
    assert data.get("status") == "Success"
    assert data.get("requested_stream") == "Engineering"
    assert "predicted_tier" in data
    assert "suggested_colleges_coimbatore" in data

@pytest.mark.asyncio
async def test_predict_engineering_missing_marks(test_client: AsyncClient):
    """Test Engineering stream with missing required marks."""
    payload = {"stream": "Engineering", "physics_score": 90}
    response = await test_client.post("/predict", json=payload)
    assert response.status_code == 422

# --- Medical Stream Tests ---
@pytest.mark.asyncio
async def test_predict_medical_success(test_client: AsyncClient):
    """Test successful prediction for Medical stream."""
    payload = {"stream": "Medical", "biology_score": 90, "physics_score": 85, "chemistry_score": 88}
    response = await test_client.post("/predict", json=payload)
    assert response.status_code == 200, f"Expected 200, got {response.status_code}. Response: {response.text}"
    data = response.json()
    assert data.get("status") == "Success"
    assert data.get("requested_stream") == "Medical"
    assert "predicted_tier" in data
    assert "suggested_colleges_coimbatore" in data

@pytest.mark.asyncio
async def test_predict_medical_missing_marks(test_client: AsyncClient):
    """Test Medical stream with missing required marks."""
    payload = {"stream": "Medical", "physics_score": 90, "chemistry_score": 90}
    response = await test_client.post("/predict", json=payload)
    assert response.status_code == 422

# --- Arts Stream Tests ---
@pytest.mark.asyncio
async def test_predict_arts_success(test_client: AsyncClient):
    """Test successful prediction for Arts stream."""
    payload = {"stream": "Arts", "history_score": 85, "economics_score": 90}
    response = await test_client.post("/predict", json=payload)
    assert response.status_code == 200, f"Expected 200, got {response.status_code}. Response: {response.text}"
    data = response.json()
    assert data.get("status") == "Success"
    assert data.get("requested_stream") == "Arts"
    assert "predicted_tier" in data
    assert "suggested_colleges_coimbatore" in data

@pytest.mark.asyncio
async def test_predict_arts_missing_marks(test_client: AsyncClient):
    """Test Arts stream with missing required marks."""
    payload = {"stream": "Arts", "history_score": 90}
    response = await test_client.post("/predict", json=payload)
    assert response.status_code == 422

# --- Other Stream Test ---
@pytest.mark.asyncio
async def test_predict_other_stream(test_client: AsyncClient):
    """Test the 'Other' stream which has no model."""
    payload = {"stream": "Other", "physics_score": 50}
    response = await test_client.post("/predict", json=payload)
    assert response.status_code == 200 # Handled gracefully
    data = response.json()
    assert data.get("status") == "Stream Not Modeled"

# --- General Invalid Input Tests ---
@pytest.mark.asyncio
async def test_predict_invalid_score_range(test_client: AsyncClient):
    """Test with a score outside the 0-100 range."""
    payload = {"stream": "Engineering", "physics_score": 110, "chemistry_score": 90, "math_score": 90}
    response = await test_client.post("/predict", json=payload)
    assert response.status_code == 422 # Pydantic validation

@pytest.mark.asyncio
async def test_predict_invalid_stream_name(test_client: AsyncClient):
    """Test with an invalid stream name."""
    payload = {"stream": "Engineringg", "physics_score": 90, "chemistry_score": 90, "math_score": 90}
    response = await test_client.post("/predict", json=payload)
    assert response.status_code == 422 # Pydantic validation (Enum mismatch)