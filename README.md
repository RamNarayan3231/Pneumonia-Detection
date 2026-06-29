# 🩺 PneumoScan

AI-powered Chest X-ray Pneumonia Detection using Deep Learning.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![React](https://img.shields.io/badge/Frontend-React-blue)

---

## Features

- ResNet50 based Pneumonia Detection
- FastAPI REST API
- Interactive React Frontend
- Batch Prediction
- Confidence Score
- Severity Assessment
- Clinical Recommendation
- Swagger Documentation

---

## Project Architecture

```
Frontend
        │
        ▼
 FastAPI Backend
        │
        ▼
 PyTorch Model
        │
        ▼
 Prediction
```

---

## Tech Stack

- Python
- PyTorch
- FastAPI
- React
- Pillow
- NumPy
- Torchvision

---

## Installation

```bash
git clone https://github.com/<username>/PneumoScan.git

cd PneumoScan

pip install -r backend/requirements.txt
```

---

## Run Backend

```bash
python backend/app.py
```

Backend

```
http://localhost:8000
```

Swagger

```
http://localhost:8000/docs
```

---

## Run Frontend

```bash
cd frontend

python -m http.server 5500
```

Open

```
http://127.0.0.1:5500
```

---

## API

POST

```
/predict
```

GET

```
/health
```

GET

```
/model-info
```

POST

```
/predict/batch
```

---

## Dataset

Kaggle Chest X-Ray Pneumonia Dataset

https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

---

## Model

- ResNet50
- Transfer Learning
- CrossEntropy Loss
- AdamW Optimizer

---

## Future Improvements

- Grad-CAM Visualization
- DenseNet121 Support
- Docker Deployment
- PDF Medical Report
- Cloud Deployment

---

## Author

Ram Narayan Jaiswal