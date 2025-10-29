# Dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt /app/
# Ensure build dependencies like gcc are available if needed by libraries (xgboost usually okay with wheels)
# RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app

EXPOSE 8000

# Command to run the application using uvicorn
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]