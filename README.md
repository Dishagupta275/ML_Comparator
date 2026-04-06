# ⚡ ML Arena

A production-grade ML model comparison platform. Upload a dataset, select models via button UI, train them in parallel, and compare results — plus live prediction on custom inputs.

## Features
- **Multi-page SPA** — Dataset, Models, Results, Predict
- **Button-style model selection** — toggle cards, min 2 required  
- **7 sample datasets** built-in (Customer Churn, Iris, Wine, etc.)
- **CSV upload** with drag & drop
- **3 task types** — Classification, Regression, Clustering
- **18 total models** across all tasks
- **Results dashboard** — metrics table, bar charts, confusion matrices, feature importance
- **Live prediction** — fill form, all models predict simultaneously with probability bars

## Run Locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```
Open http://localhost:8000

## Deploy to Render

1. Push this folder to a GitHub repo
2. Go to https://render.com → New Web Service
3. Connect your repo
4. Build command: `pip install -r requirements.txt`
5. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
6. Deploy!

## Structure
```
ml_arena/
├── main.py           # FastAPI backend + ML logic
├── requirements.txt
├── render.yaml       # Render deploy config
├── README.md
└── static/
    └── index.html    # Full SPA frontend
```
# ML_Comparator
