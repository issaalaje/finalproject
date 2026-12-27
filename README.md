# Credit Card Fraud Detection MLOps Pipeline

## Project Overview
This project implements a complete, production-ready MLOps pipeline using the **UCI Credit Card Fraud Detection** dataset. Due to the extreme class imbalance (0.17% fraud cases), the pipeline standardizes numeric features and uses **SMOTE (Synthetic Minority Over-sampling Technique)** to train a high-performance **XGBoost Classifier**.

### Pipeline Components
1. **Data Preprocessing & Balancing**: Features standard scaled; minority classes balanced with SMOTE.
2. **XGBoost Classification**: Efficient tree-boosting model reaching a validation ROC-AUC of **0.9876**.
3. **FastAPI Inference Service**: Real-time HTTP RESTful API built inside `app/main.py` serving model predictions.
4. **Docker Containerization**: Portable multi-container setup via `Dockerfile` and `docker-compose.yml`.
5. **CI/CD Workflow**: GitHub Actions integration with `.github/workflows/ci.yml` triggering validation on every commit.

---

## Repository Structure
```
├── .github/workflows/
│   └── ci.yml             # GitHub Actions CI pipeline
├── app/
│   ├── main.py            # FastAPI Application code
│   └── models/
│       ├── scaler.joblib  # Standardizer instance
│       └── xgboost_fraud_model.joblib # Trained XGBoost model
├── Dockerfile             # Container blueprint
├── docker-compose.yml     # Multi-container orchestration
├── requirements.txt       # App Python dependencies
├── .gitignore             # Ignored directories and files
└── README.md              # Project documentation
```

---

## Setup & Run Instructions

### Prerequisites
- Docker & Docker Compose installed
- Python 3.9+ (optional, for local environments)

### 1. Build and Run via Docker Compose
Run the following command in the root directory to build the container and spin up the FastAPI service:
```bash
docker-compose up --build -d
```
The service will be live at `http://localhost:8000`.

### 2. Manual/Local Setup
If running locally without Docker:
```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## API Usage Guidelines

### Health Check
- **GET** `http://localhost:8000/`
  - **Response**:
    ```json
    {
      "status": "online",
      "model": "XGBoost Credit Card Fraud Classifier"
    }
    ```

### Get Fraud Prediction
- **POST** `http://localhost:8000/predict`
  - **Payload Format (JSON)**:
    ```json
    {
      "Time": 0.0,
      "Amount": 149.62,
      "V1": -1.359807,
      "V2": -0.072781,
      "V3": 2.536347,
      "V4": 1.378155,
      "V5": -0.338321,
      "V6": 0.462388,
      "V7": 0.239599,
      "V8": 0.098698,
      "V9": 0.363787,
      "V10": 0.090794,
      "V11": -0.551600,
      "V12": -0.617801,
      "V13": -0.991390,
      "V14": -0.311169,
      "V15": 1.468177,
      "V16": -0.470401,
      "V17": 0.207971,
      "V18": 0.025791,
      "V19": 0.403993,
      "V20": 0.251412,
      "V21": -0.018307,
      "V22": 0.277838,
      "V23": -0.110474,
      "V24": 0.066928,
      "V25": 0.128539,
      "V26": -0.189115,
      "V27": 0.133558,
      "V28": -0.021053
    }
    ```
  - **Response**:
    ```json
    {
      "fraud_probability": 0.12,
      "is_fraud": false,
      "recommendation": "Approve"
    }
    ```

---

## CI/CD and Model Retraining
- **Continuous Integration**: The repo integrates with GitHub Actions to run tests, code linting (`flake8`), and checks automatically when a push to the `main` branch is made.
- **Retraining Strategy**: To account for data drift (e.g., changes in fraud vectors), incoming transaction schemas should be buffered in data lakes and evaluated periodically using Population Stability Index (PSI) drift indicators to initiate automated container updates.
