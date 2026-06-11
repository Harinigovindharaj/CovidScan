# CovidScan — Flask Dashboard

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place your model file
Copy the saved model from the notebook next to `app.py`:
```
covid_dashboard/
├── app.py
├── vgg16_covid.keras    ← place it here
├── requirements.txt
├── templates/
│   └── index.html
└── static/
```

Or set a custom path via env variable:
```bash
export MODEL_PATH=/path/to/your/vgg16_covid.keras
```

### 3. Run the server
```bash
python app.py
```

Open **http://localhost:5000** in your browser.

---

## API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/` | Dashboard UI |
| POST | `/api/predict` | Predict from uploaded image (`multipart/form-data`, field: `file`) |
| GET | `/api/status` | Model load status |

### `/api/predict` response
```json
{
  "predicted_class": "Covid",
  "predicted_index": 2,
  "confidence": 94.3,
  "probabilities": [
    { "class": "Normal",          "prob": 1.2, "color": "#10b981" },
    { "class": "Viral Pneumonia", "prob": 4.5, "color": "#f59e0b" },
    { "class": "Covid",           "prob": 94.3,"color": "#ef4444" }
  ],
  "image": "data:image/jpeg;base64,...",
  "filename": "chest.jpg",
  "demo_mode": false
}
```

---

## Demo mode
If the model file is missing or TensorFlow is not installed, the app runs in **demo mode** — it returns random predictions so the UI can still be explored. A notice is shown in the result panel.

## Classes
- **0 – Normal**
- **1 – Viral Pneumonia**
- **2 – Covid**
