# Automated Fraud Detection & Explainable Alert Triage Engine

This project is a hybrid credit card fraud detection system with real-time model interpretability. It provides a Streamlit interface for entering transaction details, predicting whether a transaction is fraudulent, and viewing feature-level SHAP contributions for each feature in real time.

<p align="center">
  <img src="images/Hybrid%20Model%20Pipeline.png" alt="Hybrid fraud detection model pipeline" width="90%">
</p>
<p align="center"><em>Figure 1: Hybrid model pipeline with preprocessing, SMOTE, and stacked classifiers.</em></p>

## Features

- Predicts fraud risk from transaction and customer information
- Uses a stacking ensemble with SMOTE preprocessing
- Combines Random Forest, XGBoost, CatBoost, LightGBM, and Multi layer perceptron neural network base models
- Explains predictions using SHAP feature contributions in real time
- Runs locally or in a Docker container

## Skills and Technologies

- Python
- Pandas
- NumPy
- Data analysis
- Data preprocessing
- Feature engineering
- Machine learning
- Deep learning
- Artificial neural networks
- TensorFlow
- Keras
- Scikit-learn
- Ensemble learning
- Stacking classifiers
- SMOTE
- Random Forest
- XGBoost
- CatBoost
- LightGBM
- SHAP model interpretability
- Streamlit
- Docker
- Docker image building
- Git and GitHub

## Model

The application loads `models/Hybrid_Stack_on_SMOTE.pkl`. The model pipeline performs feature engineering and preprocessing before passing the data to a stacking classifier.

<p align="center">
  <img src="images/confusion%20matrix%20of%20the%20proposed%20hybrid%20model.png" alt="Confusion matrix for the proposed hybrid model" width="55%">
</p>
<p align="center"><em>Figure 2: Confusion matrix showing hybrid model classification performance.</em></p>

The base models in the ensemble are:

- Random Forest
- XGBoost
- CatBoost
- LightGBM
- MLP neural network

The interface applies SMOTE-trained handling and reports both the prediction and fraud probability. The MLP uses two hidden layers with dropout and is wrapped for consistent probability output.

The chart below summarizes the average contribution of the model's features to a single fraud prediction.

<p align="center">
  <img src="images/Shap%20features%20contribution.png" alt="SHAP feature contributions" width="85%">
</p>
<p align="center"><em>Figure 3: Relative feature contributions used to explain model predictions.</em></p>

## Requirements

### Docker

- Docker Desktop or Docker Engine

### Local Python environment

- Python 3.12
- pip

The Python dependencies are listed in `requirements.txt`.

## Clone the repository

Clone the project from GitHub:

```bash
git clone https://github.com/i-esegbue/ccfraud_App.git
cd ccfraud_App
```

## Run with Docker

### Build locally

From the project directory, build the Docker image:

```bash
docker build -t ie-ccfds .
```

### Build directly from GitHub

Build the Docker image directly from the repository:

```bash
docker build -t ie-ccfds https://github.com/i-esegbue/ccfraud_App.git
```

### Pull a prebuilt image

A prebuilt Docker image is available:

```bash
docker pull ifeanyies/ie-ccfds:latest
```

### Start the application

Using the locally built image:

```bash
docker run -d -p 8501:8501 ie-ccfds
```

Using the prebuilt image:

```bash
docker run -d -p 8501:8501 ifeanyies/ie-ccfds:latest
```

Open http://localhost:8501 in a web browser.

To stop the container:

```bash
docker ps
docker stop <container_id>
```

## Run locally

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies and start the application:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will normally open the application at http://localhost:8501.

## Using the application

Complete the transaction form with merchant, category, location, occupation, transaction amount, dates, and customer details. The default values demonstrate one known fraud sample and can be replaced with your own transaction data.

Select **Predict** to view:

- Legitimate or fraudulent prediction
- Fraud probability
- Feature-level SHAP contributions

<p align="center">
  <img src="images/Fraudulent%20Transaction%20Using%20Shapley%20Values%20for%20Interpretability.png" alt="Streamlit interface showing a fraudulent transaction and SHAP-based explanation" width="85%">
</p>
<p align="center"><em>Figure 4: Example fraud prediction with real-time SHAP-based interpretability.</em></p>

SHAP values indicate the direction and relative contribution of the model's features for the every submitted transaction. They explain the model's thought process via the output.




