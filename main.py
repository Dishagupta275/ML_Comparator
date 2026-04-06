from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score, confusion_matrix
)
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier,
    RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.datasets import (
    load_iris, load_wine, load_breast_cancer, load_diabetes,
    fetch_california_housing, make_blobs
)
import uuid, io, time
from typing import List, Optional, Dict, Any
import warnings
warnings.filterwarnings("ignore")

app = FastAPI(title="ML Arena")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

sessions: Dict[str, Dict] = {}

# ─── Model Factories ──────────────────────────────────────────────────────────
CLF_FACTORIES = {
    "Random Forest":       lambda: RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting":   lambda: GradientBoostingClassifier(random_state=42),
    "Logistic Regression": lambda: LogisticRegression(max_iter=500, random_state=42),
    "SVM":                 lambda: SVC(probability=True, random_state=42),
    "K-Nearest Neighbors": lambda: KNeighborsClassifier(),
    "Decision Tree":       lambda: DecisionTreeClassifier(random_state=42),
    "AdaBoost":            lambda: AdaBoostClassifier(random_state=42),
    "Naive Bayes":         lambda: GaussianNB(),
}
REG_FACTORIES = {
    "Random Forest":       lambda: RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting":   lambda: GradientBoostingRegressor(random_state=42),
    "Linear Regression":   lambda: LinearRegression(),
    "Ridge":               lambda: Ridge(),
    "Lasso":               lambda: Lasso(),
    "ElasticNet":          lambda: ElasticNet(),
    "SVR":                 lambda: SVR(),
    "K-Nearest Neighbors": lambda: KNeighborsRegressor(),
    "Decision Tree":       lambda: DecisionTreeRegressor(random_state=42),
    "AdaBoost":            lambda: AdaBoostRegressor(random_state=42),
}
CLU_FACTORIES = {
    "K-Means":       lambda: KMeans(n_clusters=3, random_state=42, n_init=10),
    "Agglomerative": lambda: AgglomerativeClustering(n_clusters=3),
    "DBSCAN":        lambda: DBSCAN(eps=0.5, min_samples=5),
}

MODEL_META = {
    "Random Forest":       {"icon": "🌲", "desc": "Ensemble of decision trees via bagging",    "tags": ["Ensemble", "Robust"]},
    "Gradient Boosting":   {"icon": "🚀", "desc": "Sequential boosting of weak learners",      "tags": ["Ensemble", "Boosting"]},
    "Logistic Regression": {"icon": "📈", "desc": "Linear probabilistic classifier",           "tags": ["Linear", "Fast"]},
    "Linear Regression":   {"icon": "📏", "desc": "Fits a linear relationship to data",        "tags": ["Linear", "Fast"]},
    "SVM":                 {"icon": "⚔️",  "desc": "Finds max-margin separating hyperplane",   "tags": ["Kernel", "Non-linear"]},
    "SVR":                 {"icon": "⚔️",  "desc": "SVM adapted for regression tasks",         "tags": ["Kernel", "Non-linear"]},
    "K-Nearest Neighbors": {"icon": "👥", "desc": "Predicts by majority of k nearest pts",    "tags": ["Instance", "Simple"]},
    "Decision Tree":       {"icon": "🌳", "desc": "Tree of if-else decision rules",            "tags": ["Tree", "Interpretable"]},
    "AdaBoost":            {"icon": "⚡", "desc": "Adaptive boosting of weak classifiers",    "tags": ["Ensemble", "Boosting"]},
    "Naive Bayes":         {"icon": "🎲", "desc": "Bayes theorem with feature independence",  "tags": ["Probabilistic", "Fast"]},
    "Ridge":               {"icon": "📐", "desc": "Linear regression with L2 penalty",        "tags": ["Linear", "Regularized"]},
    "Lasso":               {"icon": "🎯", "desc": "Linear regression with L1 / sparsity",     "tags": ["Linear", "Sparse"]},
    "ElasticNet":          {"icon": "🕸️",  "desc": "Combines L1 and L2 regularization",       "tags": ["Linear", "Regularized"]},
    "K-Means":             {"icon": "🎯", "desc": "Partition into K clusters by centroid",    "tags": ["Centroid", "Simple"]},
    "Agglomerative":       {"icon": "🌿", "desc": "Bottom-up hierarchical clustering",        "tags": ["Hierarchical", "Flexible"]},
    "DBSCAN":              {"icon": "🔍", "desc": "Density-based cluster & outlier detection","tags": ["Density", "Outliers"]},
}

SAMPLE_META = {
    "customer_churn":    {"name": "🏢 Customer Churn",      "desc": "1000 telecom customers — predict churn or CLV", "rows": 1000,  "features": 17, "tasks": ["Classification","Regression"]},
    "iris":              {"name": "🌸 Iris Flowers",         "desc": "Classic 3-class flower dataset",               "rows": 150,   "features": 4,  "tasks": ["Classification","Clustering"]},
    "wine":              {"name": "🍷 Wine Quality",         "desc": "Chemical properties → wine class",             "rows": 178,   "features": 13, "tasks": ["Classification","Clustering"]},
    "breast_cancer":     {"name": "🎗️ Breast Cancer",       "desc": "Tumor measurements → malignancy",             "rows": 569,   "features": 30, "tasks": ["Classification"]},
    "diabetes":          {"name": "🩺 Diabetes",             "desc": "Patient features → disease progression",       "rows": 442,   "features": 10, "tasks": ["Regression"]},
    "california_housing":{"name": "🏠 California Housing",  "desc": "Block-level stats → median house value",       "rows": 20640, "features": 8,  "tasks": ["Regression"]},
    "blobs":             {"name": "🔵 Synthetic Blobs",      "desc": "4 gaussian clusters for exploration",          "rows": 300,   "features": 2,  "tasks": ["Clustering"]},
}

# ─── Dataset Loaders ──────────────────────────────────────────────────────────
def gen_churn():
    np.random.seed(42); n = 1000
    age = np.random.randint(18, 70, n)
    tenure = np.random.randint(1, 72, n)
    charges = np.round(np.random.uniform(20, 120, n), 2)
    total = np.round(charges * tenure * np.random.uniform(0.85, 1.0, n), 2)
    products = np.random.choice([1,2,3,4], n, p=[0.3,0.4,0.2,0.1])
    calls = np.random.poisson(2, n)
    sat = np.random.randint(1, 11, n)
    contract = np.random.choice(["Month-to-Month","One Year","Two Year"], n, p=[0.5,0.3,0.2])
    payment = np.random.choice(["Credit Card","Bank Transfer","Electronic Check","Mailed Check"], n)
    internet = np.random.choice(["DSL","Fiber Optic","None"], n, p=[0.4,0.4,0.2])
    gender = np.random.choice(["Male","Female"], n)
    senior = np.random.choice([0,1], n, p=[0.8,0.2])
    partner = np.random.choice([0,1], n)
    deps = np.random.choice([0,1], n, p=[0.7,0.3])
    security = np.random.choice([0,1], n, p=[0.45,0.55])
    support = np.random.choice([0,1], n, p=[0.5,0.5])
    prob = np.clip(
        0.05 + 0.25*(contract=="Month-to-Month") + 0.15*(sat<=4)
        - 0.10*(sat>=8) + 0.10*(calls>=4) - 0.08*(tenure>36)
        + 0.08*(internet=="Fiber Optic") - 0.05*(products>=3)
        + 0.05*(senior==1) - 0.05*(security==1), 0.02, 0.95
    )
    churn = (np.random.rand(n) < prob).astype(int)
    clv = np.round(total + sat*15 - calls*10 + products*30 + tenure*2 + np.random.normal(0,40,n), 2)
    return pd.DataFrame({"age":age,"gender":gender,"senior_citizen":senior,"has_partner":partner,
        "has_dependents":deps,"tenure_months":tenure,"contract_type":contract,
        "payment_method":payment,"internet_service":internet,"monthly_charges":charges,
        "total_charges":total,"num_products":products,"online_security":security,
        "tech_support":support,"support_calls":calls,"satisfaction_score":sat,
        "customer_lifetime_value":clv,"churn":churn})

def load_sample(name: str) -> pd.DataFrame:
    if name == "customer_churn":    return gen_churn()
    if name == "iris":              d=load_iris();          df=pd.DataFrame(d.data,columns=d.feature_names); df["target"]=d.target; return df
    if name == "wine":              d=load_wine();          df=pd.DataFrame(d.data,columns=d.feature_names); df["target"]=d.target; return df
    if name == "breast_cancer":     d=load_breast_cancer(); df=pd.DataFrame(d.data,columns=d.feature_names); df["target"]=d.target; return df
    if name == "diabetes":          d=load_diabetes();      df=pd.DataFrame(d.data,columns=d.feature_names); df["target"]=d.target; return df
    if name == "california_housing":d=fetch_california_housing(); df=pd.DataFrame(d.data,columns=d.feature_names); df["target"]=d.target; return df
    if name == "blobs":             X,_=make_blobs(n_samples=300,centers=4,random_state=42); return pd.DataFrame(X,columns=["x","y"])
    raise HTTPException(400, f"Unknown dataset: {name}")

def build_column_info(df: pd.DataFrame):
    info = {}
    for col in df.columns:
        if df[col].dtype == object:
            info[col] = {"type": "categorical", "values": sorted(df[col].dropna().unique().tolist())}
        else:
            s = df[col].dropna()
            info[col] = {"type": "numeric", "min": float(s.min()), "max": float(s.max()),
                         "mean": float(s.mean()), "std": float(s.std()), "median": float(s.median()),
                         "is_int": bool(s.dtype in [np.int32, np.int64])}
    return info

def store_session(df: pd.DataFrame) -> dict:
    sid = str(uuid.uuid4())[:8]
    col_info = build_column_info(df)
    sessions[sid] = {"df": df, "col_info": col_info, "trained": False, "trained_models": {}, "scaler": None, "le_map": {}, "target_le": None}
    preview = df.head(8).fillna("").astype(str).to_dict(orient="records")
    return {"session_id": sid, "columns": list(df.columns), "shape": list(df.shape),
            "col_info": col_info, "preview": preview,
            "dtypes": {c: str(t) for c, t in df.dtypes.items()}}

# ─── Preprocessing ────────────────────────────────────────────────────────────
def preprocess(df, feature_cols, target_col=None):
    X = df[feature_cols].copy()
    le_map = {}
    for col in X.select_dtypes(include="object").columns:
        le = LabelEncoder(); X[col] = le.fit_transform(X[col].astype(str)); le_map[col] = le
    X = X.fillna(X.median(numeric_only=True))
    scaler = StandardScaler()
    X_s = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    target_le = None
    y = None
    if target_col:
        y = df[target_col].copy()
        if y.dtype == object:
            target_le = LabelEncoder(); y = pd.Series(target_le.fit_transform(y.astype(str)), name=target_col)
    return X_s, y, scaler, le_map, target_le

def safe(v):
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return float(v)
    if isinstance(v, np.ndarray): return v.tolist()
    return v

# ─── Training ─────────────────────────────────────────────────────────────────
def train_clf(model, Xtr, ytr, Xte, yte):
    t0 = time.time(); model.fit(Xtr, ytr); ms = (time.time()-t0)*1000
    yp = model.predict(Xte)
    n = len(np.unique(yte)); avg = "binary" if n==2 else "weighted"
    roc = None
    if hasattr(model, "predict_proba"):
        try:
            pp = model.predict_proba(Xte)
            roc = float(roc_auc_score(yte, pp if n>2 else pp[:,1], multi_class="ovr"))
        except: pass
    fi = None
    if hasattr(model, "feature_importances_"):
        fi = {str(c): float(v) for c, v in zip(Xtr.columns, model.feature_importances_)}
        fi = dict(sorted(fi.items(), key=lambda x: -x[1])[:10])
    return {"accuracy": float(accuracy_score(yte,yp)), "f1": float(f1_score(yte,yp,average=avg,zero_division=0)),
            "precision": float(precision_score(yte,yp,average=avg,zero_division=0)),
            "recall": float(recall_score(yte,yp,average=avg,zero_division=0)),
            "roc_auc": roc, "train_time_ms": float(ms),
            "confusion_matrix": confusion_matrix(yte,yp).tolist(),
            "feature_importance": fi,
            "y_pred": [int(v) for v in yp[:100]], "y_test": [int(v) for v in yte[:100]]}

def train_reg(model, Xtr, ytr, Xte, yte):
    t0 = time.time(); model.fit(Xtr, ytr); ms = (time.time()-t0)*1000
    yp = model.predict(Xte)
    fi = None
    if hasattr(model, "feature_importances_"):
        fi = {str(c): float(v) for c, v in zip(Xtr.columns, model.feature_importances_)}
        fi = dict(sorted(fi.items(), key=lambda x: -x[1])[:10])
    idx = np.random.choice(len(yte), min(80, len(yte)), replace=False)
    return {"r2": float(r2_score(yte,yp)), "rmse": float(np.sqrt(mean_squared_error(yte,yp))),
            "mae": float(mean_absolute_error(yte,yp)), "train_time_ms": float(ms),
            "feature_importance": fi,
            "y_pred": [float(v) for v in yp[idx]], "y_test": [float(v) for v in np.array(yte)[idx]]}

def train_clu(model, X):
    t0 = time.time(); labels = model.fit_predict(X); ms = (time.time()-t0)*1000
    nc = len(set(labels)) - (1 if -1 in labels else 0)
    sil = dbi = None
    if nc > 1:
        try: sil = float(silhouette_score(X, labels))
        except: pass
        try: dbi = float(davies_bouldin_score(X, labels))
        except: pass
    return {"n_clusters": int(nc), "silhouette": sil, "davies_bouldin": dbi,
            "train_time_ms": float(ms), "labels": [int(l) for l in labels[:300]],
            "x": [float(v) for v in X.iloc[:,0][:300]], "y": [float(v) for v in X.iloc[:,1][:300]]}

# ─── Pydantic Models ──────────────────────────────────────────────────────────
class SampleReq(BaseModel):
    name: str

class TrainReq(BaseModel):
    session_id: str
    task_type: str
    models: List[str]
    target_col: Optional[str] = None
    test_size: float = 0.2
    cross_val: bool = False
    n_clusters: int = 3

class PredictReq(BaseModel):
    session_id: str
    values: Dict[str, Any]

# ─── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/api/samples")
def get_samples():
    return SAMPLE_META

@app.get("/api/models/{task_type}")
def get_models(task_type: str):
    keys = {"Classification": CLF_FACTORIES, "Regression": REG_FACTORIES, "Clustering": CLU_FACTORIES}.get(task_type, {})
    return [{"name": k, **MODEL_META.get(k, {"icon":"🤖","desc":"","tags":[]})} for k in keys]

@app.post("/api/sample")
def load_sample_endpoint(req: SampleReq):
    df = load_sample(req.name)
    return store_session(df)

@app.post("/api/upload")
async def upload_endpoint(file: UploadFile = File(...)):
    content = await file.read()
    try: df = pd.read_csv(io.BytesIO(content))
    except Exception as e: raise HTTPException(400, f"Could not parse CSV: {e}")
    return store_session(df)

@app.post("/api/train")
def train_endpoint(req: TrainReq):
    s = sessions.get(req.session_id)
    if not s: raise HTTPException(404, "Session not found")
    df = s["df"]
    factories = {"Classification": CLF_FACTORIES, "Regression": REG_FACTORIES, "Clustering": CLU_FACTORIES}.get(req.task_type)
    if not factories: raise HTTPException(400, "Invalid task type")
    invalid = [m for m in req.models if m not in factories]
    if invalid: raise HTTPException(400, f"Unknown models: {invalid}")

    results = {}
    trained = {}

    if req.task_type == "Clustering":
        feat_cols = list(df.select_dtypes(include=np.number).columns)
        X, _, scaler, le_map, _ = preprocess(df, feat_cols)
        for name in req.models:
            m = factories[name]()
            if name in ("K-Means", "Agglomerative"): m.set_params(n_clusters=req.n_clusters)
            results[name] = train_clu(m, X)
            trained[name] = m
    else:
        target = req.target_col
        if not target: raise HTTPException(400, "target_col required")
        feat_cols = [c for c in df.columns if c != target]
        X, y, scaler, le_map, target_le = preprocess(df, feat_cols, target)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=req.test_size, random_state=42)
        for name in req.models:
            m = factories[name]()
            fn = train_clf if req.task_type == "Classification" else train_reg
            r = fn(m, Xtr, ytr, Xte, yte)
            if req.cross_val:
                sc = "accuracy" if req.task_type == "Classification" else "r2"
                cv = cross_val_score(factories[name](), X, y, cv=5, scoring=sc)
                r["cv_mean"] = float(cv.mean()); r["cv_std"] = float(cv.std())
            results[name] = r
            trained[name] = m
        s.update({"scaler": scaler, "le_map": le_map, "target_le": target_le, "feat_cols": feat_cols, "target_col": target})

    s.update({"trained": True, "trained_models": trained, "task_type": req.task_type})

    # Best model
    if req.task_type == "Classification":
        best = max(results, key=lambda n: results[n]["accuracy"])
    elif req.task_type == "Regression":
        best = max(results, key=lambda n: results[n]["r2"])
    else:
        valid = {n: r for n, r in results.items() if r.get("silhouette") is not None}
        best = max(valid, key=lambda n: valid[n]["silhouette"]) if valid else list(results.keys())[0]

    return {"results": results, "best_model": best, "task_type": req.task_type}

@app.post("/api/predict")
def predict_endpoint(req: PredictReq):
    s = sessions.get(req.session_id)
    if not s or not s.get("trained"): raise HTTPException(400, "Models not trained yet")
    task = s["task_type"]
    scaler = s["scaler"]; le_map = s["le_map"]; target_le = s["target_le"]
    feat_cols = s["feat_cols"]
    raw = {}
    for col in feat_cols:
        v = req.values.get(col)
        if col in le_map:
            try: raw[col] = int(le_map[col].transform([str(v)])[0])
            except: raw[col] = 0
        else:
            try: raw[col] = float(v)
            except: raw[col] = 0.0
    row = pd.DataFrame([raw], columns=feat_cols)
    row_s = pd.DataFrame(scaler.transform(row), columns=feat_cols)
    preds = {}
    for name, model in s["trained_models"].items():
        p = model.predict(row_s)[0]
        entry = {"raw": safe(p)}
        if task == "Classification":
            label = str(target_le.inverse_transform([int(p)])[0]) if target_le else str(int(p))
            entry["label"] = label
            if hasattr(model, "predict_proba"):
                pp = model.predict_proba(row_s)[0]
                classes = [str(target_le.inverse_transform([int(c)])[0]) if target_le else str(c) for c in model.classes_]
                entry["probabilities"] = {str(c): float(v) for c, v in zip(classes, pp)}
        elif task == "Regression":
            entry["value"] = float(p)
        else:
            entry["cluster"] = int(p) if hasattr(model, "predict") else "N/A"
        preds[name] = entry
    return {"predictions": preds, "task_type": task}

app.mount("/", StaticFiles(directory="static", html=True), name="static")
