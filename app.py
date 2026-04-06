import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, classification_report
)

# Classification models
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB

# Regression models
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

# Clustering models
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score

# Datasets
from sklearn.datasets import (
    load_iris, load_wine, load_breast_cancer,
    load_diabetes, fetch_california_housing,
    make_classification, make_regression, make_blobs
)

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ML Model Comparator",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .main { background-color: #0d0f14; }
    .stApp { background-color: #0d0f14; }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #12151c 0%, #0d0f14 100%);
        border-right: 1px solid #1e2330;
    }

    .metric-card {
        background: linear-gradient(135deg, #12151c 0%, #1a1e2e 100%);
        border: 1px solid #1e2330;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(99, 179, 237, 0.15);
    }
    .metric-label {
        font-size: 0.75rem;
        color: #718096;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-family: 'Space Mono', monospace;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #63b3ed;
        font-family: 'Space Mono', monospace;
    }
    .metric-model {
        font-size: 0.8rem;
        color: #4a5568;
        margin-top: 4px;
    }

    .hero-title {
        font-family: 'Space Mono', monospace;
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #63b3ed, #9f7aea, #f687b3);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.2rem;
    }
    .hero-sub {
        color: #4a5568;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }

    .winner-badge {
        background: linear-gradient(135deg, #f6ad55, #ed8936);
        color: #1a202c;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .section-header {
        font-family: 'Space Mono', monospace;
        font-size: 1.1rem;
        color: #63b3ed;
        border-bottom: 1px solid #1e2330;
        padding-bottom: 8px;
        margin-bottom: 16px;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    div[data-testid="stSelectbox"] label,
    div[data-testid="stMultiSelect"] label,
    div[data-testid="stSlider"] label,
    div[data-testid="stRadio"] label {
        color: #a0aec0 !important;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .stButton > button {
        background: linear-gradient(135deg, #4299e1, #667eea);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        font-family: 'Space Mono', monospace;
        letter-spacing: 0.05em;
        transition: all 0.2s;
        width: 100%;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(66, 153, 225, 0.4);
    }

    .stProgress .st-bo { background-color: #4299e1; }

    div[data-testid="stMetricValue"] { color: #63b3ed; font-family: 'Space Mono', monospace; }
    div[data-testid="stMetricLabel"] { color: #718096; }

    .tag {
        display: inline-block;
        background: #1a1e2e;
        border: 1px solid #2d3748;
        color: #9f7aea;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-family: 'Space Mono', monospace;
        margin: 2px;
    }
</style>
""", unsafe_allow_html=True)


# ─── Model Registry ───────────────────────────────────────────────────────────
CLASSIFICATION_MODELS = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
    "SVM": SVC(probability=True, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "Naive Bayes": GaussianNB(),
}

REGRESSION_MODELS = {
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(random_state=42),
    "Lasso": Lasso(random_state=42),
    "ElasticNet": ElasticNet(random_state=42),
    "SVR": SVR(),
    "K-Nearest Neighbors": KNeighborsRegressor(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "AdaBoost": AdaBoostRegressor(random_state=42),
}

CLUSTERING_MODELS = {
    "K-Means": KMeans(n_clusters=3, random_state=42),
    "Agglomerative": AgglomerativeClustering(n_clusters=3),
    "DBSCAN": DBSCAN(eps=0.5, min_samples=5),
}

SAMPLE_DATASETS = {
    "Classification": {
        "🌸 Iris": "iris",
        "🍷 Wine": "wine",
        "🎗️ Breast Cancer": "breast_cancer",
        "🎲 Synthetic (2 classes)": "synthetic_clf",
    },
    "Regression": {
        "🩺 Diabetes": "diabetes",
        "🏠 California Housing": "california_housing",
        "🎲 Synthetic": "synthetic_reg",
    },
    "Clustering": {
        "🎲 Blobs": "blobs",
        "🌸 Iris (unlabeled)": "iris_cluster",
    }
}


# ─── Helpers ──────────────────────────────────────────────────────────────────
def load_sample_dataset(name, task):
    if name == "iris":
        d = load_iris()
        return pd.DataFrame(d.data, columns=d.feature_names), pd.Series(d.target, name="target")
    elif name == "wine":
        d = load_wine()
        return pd.DataFrame(d.data, columns=d.feature_names), pd.Series(d.target, name="target")
    elif name == "breast_cancer":
        d = load_breast_cancer()
        return pd.DataFrame(d.data, columns=d.feature_names), pd.Series(d.target, name="target")
    elif name == "synthetic_clf":
        X, y = make_classification(n_samples=500, n_features=10, random_state=42)
        return pd.DataFrame(X, columns=[f"feature_{i}" for i in range(10)]), pd.Series(y, name="target")
    elif name == "diabetes":
        d = load_diabetes()
        return pd.DataFrame(d.data, columns=d.feature_names), pd.Series(d.target, name="target")
    elif name == "california_housing":
        d = fetch_california_housing()
        return pd.DataFrame(d.data, columns=d.feature_names), pd.Series(d.target, name="target")
    elif name == "synthetic_reg":
        X, y = make_regression(n_samples=500, n_features=10, noise=20, random_state=42)
        return pd.DataFrame(X, columns=[f"feature_{i}" for i in range(10)]), pd.Series(y, name="target")
    elif name == "blobs":
        X, _ = make_blobs(n_samples=300, centers=4, random_state=42)
        return pd.DataFrame(X, columns=["x", "y"]), None
    elif name == "iris_cluster":
        d = load_iris()
        return pd.DataFrame(d.data, columns=d.feature_names), None


def preprocess(X, y=None):
    X = X.copy()
    label_encoders = {}
    for col in X.select_dtypes(include="object").columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
    X = X.fillna(X.median(numeric_only=True))
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    target_le = None
    if y is not None and y.dtype == "object":
        target_le = LabelEncoder()
        y = pd.Series(target_le.fit_transform(y.astype(str)), name=y.name)
    return X_scaled, y, scaler, label_encoders, target_le


def train_classification(model, X_train, y_train, X_test, y_test):
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
    n_classes = len(np.unique(y_test))
    avg = "binary" if n_classes == 2 else "weighted"
    roc = None
    if y_prob is not None:
        try:
            roc = roc_auc_score(y_test, y_prob if n_classes > 2 else y_prob[:, 1], multi_class="ovr")
        except:
            pass
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred, average=avg),
        "precision": precision_score(y_test, y_pred, average=avg),
        "recall": recall_score(y_test, y_pred, average=avg),
        "roc_auc": roc,
        "train_time": train_time,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "y_pred": y_pred,
        "y_test": y_test,
    }


def train_regression(model, X_train, y_train, X_test, y_test):
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    y_pred = model.predict(X_test)
    return {
        "r2": r2_score(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "mae": mean_absolute_error(y_test, y_pred),
        "train_time": train_time,
        "y_pred": y_pred,
        "y_test": y_test,
    }


def train_clustering(model, X):
    start = time.time()
    labels = model.fit_predict(X)
    train_time = time.time() - start
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    sil = None
    dbi = None
    if n_clusters > 1:
        try:
            sil = silhouette_score(X, labels)
            dbi = davies_bouldin_score(X, labels)
        except:
            pass
    return {
        "n_clusters": n_clusters,
        "silhouette": sil,
        "davies_bouldin": dbi,
        "train_time": train_time,
        "labels": labels,
    }


# ─── Plot Helpers ─────────────────────────────────────────────────────────────
COLORS = ["#63b3ed", "#9f7aea", "#f687b3", "#68d391", "#f6ad55", "#fc8181", "#4fd1c5", "#a78bfa"]


def plot_metric_comparison(results, metric, title):
    names = list(results.keys())
    values = [results[n].get(metric, 0) or 0 for n in names]
    best_idx = int(np.argmax(values)) if metric not in ["rmse", "mae", "davies_bouldin"] else int(np.argmin(values))
    colors = [COLORS[i % len(COLORS)] for i in range(len(names))]
    colors[best_idx] = "#f6ad55"
    fig = go.Figure(go.Bar(
        x=names, y=values,
        marker_color=colors,
        text=[f"{v:.4f}" for v in values],
        textposition="outside",
        textfont=dict(color="#a0aec0", size=11, family="Space Mono"),
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(color="#63b3ed", size=14, family="Space Mono")),
        plot_bgcolor="#12151c", paper_bgcolor="#12151c",
        yaxis=dict(gridcolor="#1e2330", color="#718096"),
        xaxis=dict(color="#718096"),
        font=dict(color="#a0aec0"),
        margin=dict(t=50, b=10, l=10, r=10),
        height=320,
    )
    return fig


def plot_confusion_matrix(cm, model_name, color):
    fig = px.imshow(
        cm, text_auto=True,
        color_continuous_scale=[[0, "#12151c"], [1, color]],
        labels=dict(x="Predicted", y="Actual"),
        title=model_name,
    )
    fig.update_layout(
        plot_bgcolor="#12151c", paper_bgcolor="#12151c",
        title_font=dict(color=color, size=13, family="Space Mono"),
        font=dict(color="#a0aec0"),
        margin=dict(t=50, b=10, l=10, r=10),
        height=280,
        coloraxis_showscale=False,
    )
    return fig


def plot_actual_vs_pred(results, model_name, color):
    y_test = results["y_test"]
    y_pred = results["y_pred"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_test, y=y_pred, mode="markers",
                             marker=dict(color=color, size=5, opacity=0.6), name="Predictions"))
    mn, mx = float(min(y_test.min(), y_pred.min())), float(max(y_test.max(), y_pred.max()))
    fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines",
                             line=dict(color="#4a5568", dash="dash"), name="Perfect"))
    fig.update_layout(
        title=dict(text=model_name, font=dict(color=color, size=13, family="Space Mono")),
        plot_bgcolor="#12151c", paper_bgcolor="#12151c",
        xaxis=dict(title="Actual", gridcolor="#1e2330", color="#718096"),
        yaxis=dict(title="Predicted", gridcolor="#1e2330", color="#718096"),
        font=dict(color="#a0aec0"),
        margin=dict(t=50, b=10, l=10, r=10),
        height=280,
    )
    return fig


def plot_cluster_scatter(X, labels, model_name, color):
    cols = X.columns.tolist()
    if len(cols) >= 2:
        fig = px.scatter(X, x=cols[0], y=cols[1], color=labels.astype(str),
                         title=model_name,
                         color_discrete_sequence=COLORS)
    else:
        fig = go.Figure()
    fig.update_layout(
        plot_bgcolor="#12151c", paper_bgcolor="#12151c",
        title_font=dict(color=color, size=13, family="Space Mono"),
        font=dict(color="#a0aec0"),
        margin=dict(t=50, b=10, l=10, r=10),
        height=280,
    )
    return fig


def plot_radar(results, metrics):
    fig = go.Figure()
    for i, (name, r) in enumerate(results.items()):
        values = [r.get(m, 0) or 0 for m in metrics]
        values_norm = []
        for j, (m, v) in enumerate(zip(metrics, values)):
            if m in ["rmse", "mae", "train_time"]:
                values_norm.append(1 - min(v / (max([res.get(m, 1) or 1 for res in results.values()]) + 1e-10), 1))
            else:
                values_norm.append(v)
        values_norm += [values_norm[0]]
        fig.add_trace(go.Scatterpolar(
            r=values_norm, theta=metrics + [metrics[0]],
            fill="toself", name=name,
            line=dict(color=COLORS[i % len(COLORS)]),
            fillcolor=COLORS[i % len(COLORS)],
            opacity=0.25,
        ))
    fig.update_layout(
        polar=dict(
            bgcolor="#12151c",
            radialaxis=dict(color="#4a5568", gridcolor="#1e2330"),
            angularaxis=dict(color="#718096", gridcolor="#1e2330"),
        ),
        plot_bgcolor="#12151c", paper_bgcolor="#12151c",
        font=dict(color="#a0aec0"),
        legend=dict(bgcolor="#12151c", font=dict(color="#a0aec0")),
        margin=dict(t=20, b=20, l=40, r=40),
        height=360,
    )
    return fig


def plot_train_time(results):
    names = list(results.keys())
    times = [results[n]["train_time"] * 1000 for n in names]
    fig = go.Figure(go.Bar(
        x=times, y=names, orientation="h",
        marker_color=[COLORS[i % len(COLORS)] for i in range(len(names))],
        text=[f"{t:.1f} ms" for t in times],
        textposition="outside",
        textfont=dict(color="#a0aec0", size=10, family="Space Mono"),
    ))
    fig.update_layout(
        title=dict(text="⏱ Training Time", font=dict(color="#63b3ed", size=14, family="Space Mono")),
        plot_bgcolor="#12151c", paper_bgcolor="#12151c",
        xaxis=dict(title="ms", gridcolor="#1e2330", color="#718096"),
        yaxis=dict(color="#718096"),
        font=dict(color="#a0aec0"),
        margin=dict(t=50, b=10, l=10, r=10),
        height=320,
    )
    return fig


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="hero-title">⚡ ML</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Comparator</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Compare models side-by-side</div>', unsafe_allow_html=True)
    st.divider()

    task_type = st.selectbox("📌 Task Type", ["Classification", "Regression", "Clustering"])

    st.markdown("---")
    st.markdown('<div class="section-header">📦 Dataset</div>', unsafe_allow_html=True)
    data_source = st.radio("Source", ["Sample Dataset", "Upload CSV"], horizontal=True)

    X, y = None, None

    if data_source == "Sample Dataset":
        sample_choice = st.selectbox("Choose Dataset", list(SAMPLE_DATASETS[task_type].keys()))
        dataset_key = SAMPLE_DATASETS[task_type][sample_choice]
        X, y = load_sample_dataset(dataset_key, task_type)
    else:
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded:
            df = pd.read_csv(uploaded)
            st.write("**Preview:**")
            st.dataframe(df.head(3), use_container_width=True)
            if task_type != "Clustering":
                target_col = st.selectbox("🎯 Target Column", df.columns.tolist())
                X = df.drop(columns=[target_col])
                y = df[target_col]
            else:
                X = df
                y = None

    st.markdown("---")
    st.markdown('<div class="section-header">🤖 Models</div>', unsafe_allow_html=True)

    model_registry = {
        "Classification": CLASSIFICATION_MODELS,
        "Regression": REGRESSION_MODELS,
        "Clustering": CLUSTERING_MODELS,
    }[task_type]

    selected_models = st.multiselect(
        "Select Models to Compare",
        list(model_registry.keys()),
        default=list(model_registry.keys())[:3],
    )

    if task_type != "Clustering":
        st.markdown("---")
        st.markdown('<div class="section-header">⚙️ Config</div>', unsafe_allow_html=True)
        test_size = st.slider("Test Split %", 10, 40, 20) / 100
        cross_val = st.checkbox("Enable Cross-Validation (5-fold)", value=False)
    else:
        test_size = 0.2
        cross_val = False
        if "K-Means" in selected_models or "Agglomerative" in selected_models:
            n_clusters = st.slider("Number of Clusters", 2, 10, 3)
            if "K-Means" in model_registry:
                model_registry["K-Means"].set_params(n_clusters=n_clusters)
            if "Agglomerative" in model_registry:
                model_registry["Agglomerative"].set_params(n_clusters=n_clusters)

    st.markdown("---")
    run_btn = st.button("🚀 Run Comparison", use_container_width=True)


# ─── Main Area ────────────────────────────────────────────────────────────────
st.markdown('<h1 class="hero-title">ML Model Comparator</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-sub">Train & compare multiple models simultaneously — see who wins.</p>', unsafe_allow_html=True)

if X is not None:
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Samples</div><div class="metric-value">{len(X):,}</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Features</div><div class="metric-value">{X.shape[1]}</div></div>', unsafe_allow_html=True)
    with col3:
        n_cls = len(y.unique()) if y is not None else "—"
        st.markdown(f'<div class="metric-card"><div class="metric-label">{"Classes" if task_type=="Classification" else "Task"}</div><div class="metric-value">{n_cls}</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Models</div><div class="metric-value">{len(selected_models)}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    with st.expander("📊 Dataset Preview", expanded=False):
        st.dataframe(X.head(10), use_container_width=True)
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Feature Statistics**")
            st.dataframe(X.describe().round(3), use_container_width=True)
        with col_b:
            if y is not None:
                st.markdown("**Target Distribution**")
                if task_type == "Classification":
                    vc = y.value_counts()
                    fig_dist = px.bar(x=vc.index.astype(str), y=vc.values,
                                     color=vc.index.astype(str),
                                     color_discrete_sequence=COLORS)
                else:
                    fig_dist = px.histogram(y, color_discrete_sequence=["#63b3ed"])
                fig_dist.update_layout(
                    plot_bgcolor="#12151c", paper_bgcolor="#12151c",
                    font=dict(color="#a0aec0"), showlegend=False,
                    margin=dict(t=20, b=10, l=10, r=10), height=260,
                    xaxis=dict(gridcolor="#1e2330", color="#718096"),
                    yaxis=dict(gridcolor="#1e2330", color="#718096"),
                )
                st.plotly_chart(fig_dist, use_container_width=True)

if run_btn:
    if not selected_models:
        st.error("Please select at least one model!")
    elif X is None:
        st.error("Please load a dataset first!")
    else:
        X_proc, y_proc, scaler, label_encoders, target_le = preprocess(X, y)

        results = {}
        trained_models = {}
        progress = st.progress(0, text="Training models...")
        status_container = st.container()

        if task_type != "Clustering":
            X_train, X_test, y_train, y_test = train_test_split(
                X_proc, y_proc, test_size=test_size, random_state=42
            )

        for i, model_name in enumerate(selected_models):
            progress.progress((i + 1) / len(selected_models), text=f"Training {model_name}...")
            model = model_registry[model_name]

            if task_type == "Classification":
                r = train_classification(model, X_train, y_train, X_test, y_test)
                if cross_val:
                    cv_scores = cross_val_score(model, X_proc, y_proc, cv=5, scoring="accuracy")
                    r["cv_mean"] = cv_scores.mean()
                    r["cv_std"] = cv_scores.std()
                results[model_name] = r
                trained_models[model_name] = model

            elif task_type == "Regression":
                r = train_regression(model, X_train, y_train, X_test, y_test)
                if cross_val:
                    cv_scores = cross_val_score(model, X_proc, y_proc, cv=5, scoring="r2")
                    r["cv_mean"] = cv_scores.mean()
                    r["cv_std"] = cv_scores.std()
                results[model_name] = r
                trained_models[model_name] = model

            elif task_type == "Clustering":
                r = train_clustering(model, X_proc)
                results[model_name] = r
                trained_models[model_name] = model

        progress.empty()
        st.success(f"✅ Trained {len(selected_models)} models successfully!")

        # Store everything in session state for Live Prediction
        st.session_state["trained_models"] = trained_models
        st.session_state["scaler"] = scaler
        st.session_state["label_encoders"] = label_encoders
        st.session_state["target_le"] = target_le
        st.session_state["feature_cols"] = list(X.columns)
        st.session_state["X_stats"] = X.describe()
        st.session_state["task_type"] = task_type
        st.session_state["X_raw"] = X

        # ── Results Dashboard ──────────────────────────────────────────────────
        st.markdown("---")
        st.markdown('<div class="section-header">📈 Results Dashboard</div>', unsafe_allow_html=True)

        # Winner card
        if task_type == "Classification":
            best_model = max(results, key=lambda n: results[n]["accuracy"])
            best_score = results[best_model]["accuracy"]
            primary_metric = "Accuracy"
        elif task_type == "Regression":
            best_model = max(results, key=lambda n: results[n]["r2"])
            best_score = results[best_model]["r2"]
            primary_metric = "R²"
        else:
            valid = {n: r for n, r in results.items() if r["silhouette"] is not None}
            if valid:
                best_model = max(valid, key=lambda n: valid[n]["silhouette"])
                best_score = valid[best_model]["silhouette"]
                primary_metric = "Silhouette"
            else:
                best_model = list(results.keys())[0]
                best_score = 0
                primary_metric = "N/A"

        st.markdown(f"""
        <div class="metric-card" style="text-align:left; padding:24px; margin-bottom:20px;">
            <div style="display:flex; align-items:center; gap:12px;">
                <span style="font-size:2rem;">🏆</span>
                <div>
                    <div class="metric-label">Best Model</div>
                    <div style="font-size:1.6rem; font-weight:700; color:#f6ad55; font-family:'Space Mono',monospace;">{best_model}</div>
                    <div style="color:#a0aec0; font-size:0.9rem;">{primary_metric}: <b style="color:#f6ad55">{best_score:.4f}</b></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Metric Tabs ──────────────────────────────────────────────────────
        if task_type == "Classification":
            tab1, tab2, tab3, tab4 = st.tabs(["📊 Metrics", "🧩 Confusion Matrices", "🕸️ Radar Chart", "⏱ Speed"])

            with tab1:
                c1, c2 = st.columns(2)
                with c1:
                    st.plotly_chart(plot_metric_comparison(results, "accuracy", "Accuracy"), use_container_width=True)
                    st.plotly_chart(plot_metric_comparison(results, "precision", "Precision"), use_container_width=True)
                with c2:
                    st.plotly_chart(plot_metric_comparison(results, "f1", "F1 Score"), use_container_width=True)
                    st.plotly_chart(plot_metric_comparison(results, "recall", "Recall"), use_container_width=True)

                # Summary table
                st.markdown("**📋 Summary Table**")
                rows = []
                for name, r in results.items():
                    row = {
                        "Model": name,
                        "Accuracy": f"{r['accuracy']:.4f}",
                        "F1": f"{r['f1']:.4f}",
                        "Precision": f"{r['precision']:.4f}",
                        "Recall": f"{r['recall']:.4f}",
                        "ROC-AUC": f"{r['roc_auc']:.4f}" if r["roc_auc"] else "—",
                        "Time (ms)": f"{r['train_time']*1000:.1f}",
                    }
                    if cross_val and "cv_mean" in r:
                        row["CV Acc ± Std"] = f"{r['cv_mean']:.4f} ± {r['cv_std']:.4f}"
                    rows.append(row)
                st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)

            with tab2:
                cols = st.columns(min(len(results), 3))
                for i, (name, r) in enumerate(results.items()):
                    with cols[i % 3]:
                        st.plotly_chart(
                            plot_confusion_matrix(r["confusion_matrix"], name, COLORS[i % len(COLORS)]),
                            use_container_width=True
                        )

            with tab3:
                metrics_for_radar = ["accuracy", "f1", "precision", "recall"]
                st.plotly_chart(plot_radar(results, metrics_for_radar), use_container_width=True)

            with tab4:
                st.plotly_chart(plot_train_time(results), use_container_width=True)

        elif task_type == "Regression":
            tab1, tab2, tab3, tab4 = st.tabs(["📊 Metrics", "📈 Actual vs Predicted", "🕸️ Radar Chart", "⏱ Speed"])

            with tab1:
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.plotly_chart(plot_metric_comparison(results, "r2", "R² Score"), use_container_width=True)
                with c2:
                    st.plotly_chart(plot_metric_comparison(
                        {n: {**r, "rmse": -r["rmse"]} for n, r in results.items()},
                        "rmse", "RMSE (lower = better)"
                    ), use_container_width=True)
                with c3:
                    st.plotly_chart(plot_metric_comparison(
                        {n: {**r, "mae": -r["mae"]} for n, r in results.items()},
                        "mae", "MAE (lower = better)"
                    ), use_container_width=True)

                rows = []
                for name, r in results.items():
                    row = {
                        "Model": name,
                        "R²": f"{r['r2']:.4f}",
                        "RMSE": f"{r['rmse']:.4f}",
                        "MAE": f"{r['mae']:.4f}",
                        "Time (ms)": f"{r['train_time']*1000:.1f}",
                    }
                    if cross_val and "cv_mean" in r:
                        row["CV R² ± Std"] = f"{r['cv_mean']:.4f} ± {r['cv_std']:.4f}"
                    rows.append(row)
                st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)

            with tab2:
                cols = st.columns(min(len(results), 3))
                for i, (name, r) in enumerate(results.items()):
                    with cols[i % 3]:
                        st.plotly_chart(
                            plot_actual_vs_pred(r, name, COLORS[i % len(COLORS)]),
                            use_container_width=True
                        )

            with tab3:
                metrics_for_radar = ["r2"]
                st.plotly_chart(plot_radar(results, metrics_for_radar), use_container_width=True)

            with tab4:
                st.plotly_chart(plot_train_time(results), use_container_width=True)

        elif task_type == "Clustering":
            tab1, tab2, tab3 = st.tabs(["📊 Metrics", "🗺️ Cluster Visualizations", "⏱ Speed"])

            with tab1:
                valid_sil = {n: r for n, r in results.items() if r["silhouette"] is not None}
                if valid_sil:
                    st.plotly_chart(plot_metric_comparison(valid_sil, "silhouette", "Silhouette Score (higher = better)"), use_container_width=True)

                rows = []
                for name, r in results.items():
                    rows.append({
                        "Model": name,
                        "Clusters Found": r["n_clusters"],
                        "Silhouette": f"{r['silhouette']:.4f}" if r["silhouette"] else "—",
                        "Davies-Bouldin": f"{r['davies_bouldin']:.4f}" if r["davies_bouldin"] else "—",
                        "Time (ms)": f"{r['train_time']*1000:.1f}",
                    })
                st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)

            with tab2:
                cols = st.columns(min(len(results), 3))
                for i, (name, r) in enumerate(results.items()):
                    with cols[i % 3]:
                        st.plotly_chart(
                            plot_cluster_scatter(X_proc, r["labels"], name, COLORS[i % len(COLORS)]),
                            use_container_width=True
                        )

            with tab3:
                st.plotly_chart(plot_train_time(results), use_container_width=True)


elif not run_btn:
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #12151c 0%, #1a1e2e 100%);
        border: 1px dashed #2d3748;
        border-radius: 16px;
        padding: 60px;
        text-align: center;
        margin-top: 40px;
    ">
        <div style="font-size: 3rem; margin-bottom: 16px;">🧠</div>
        <div style="font-size: 1.4rem; color: #63b3ed; font-family: 'Space Mono', monospace; margin-bottom: 12px;">
            Ready to Compare
        </div>
        <div style="color: #4a5568; font-size: 1rem; max-width: 480px; margin: 0 auto;">
            Select a task type, pick your dataset and models from the sidebar,
            then hit <b style="color: #a0aec0">Run Comparison</b> to see results side-by-side.
        </div>
        <br>
        <div>
            <span class="tag">Classification</span>
            <span class="tag">Regression</span>
            <span class="tag">Clustering</span>
            <span class="tag">Upload CSV</span>
            <span class="tag">Sample Datasets</span>
            <span class="tag">Cross Validation</span>
            <span class="tag">Live Prediction</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─── Live Prediction Panel ─────────────────────────────────────────────────────
if "trained_models" in st.session_state and st.session_state["trained_models"]:
    st.markdown("---")
    st.markdown('<div class="section-header">🎯 Live Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<p style="color:#718096; font-size:0.9rem; margin-bottom:1.5rem;">'
        'Enter feature values below — all trained models will predict simultaneously.</p>',
        unsafe_allow_html=True
    )

    _models     = st.session_state["trained_models"]
    _scaler     = st.session_state["scaler"]
    _le_map     = st.session_state["label_encoders"]
    _target_le  = st.session_state["target_le"]
    _features   = st.session_state["feature_cols"]
    _stats      = st.session_state["X_stats"]
    _task       = st.session_state["task_type"]
    _X_raw      = st.session_state["X_raw"]

    # ── Input Form ────────────────────────────────────────────────────────────
    with st.form("live_prediction_form"):
        st.markdown("**📝 Enter Feature Values**")

        # Lay out inputs in a responsive grid (3 columns)
        n_cols = 3
        cols = st.columns(n_cols)
        input_values = {}

        for idx, feat in enumerate(_features):
            col = cols[idx % n_cols]
            with col:
                col_data = _X_raw[feat]
                # If the column was label-encoded it's categorical
                if feat in _le_map:
                    classes = list(_le_map[feat].classes_)
                    choice = st.selectbox(f"{feat}", classes, key=f"pred_{feat}")
                    input_values[feat] = choice
                elif col_data.dtype in [np.int64, np.int32]:
                    mn = float(_stats.loc["min", feat])
                    mx = float(_stats.loc["max", feat])
                    med = float(_stats.loc["50%", feat])
                    input_values[feat] = st.number_input(
                        f"{feat}", min_value=mn, max_value=mx, value=med,
                        step=1.0, key=f"pred_{feat}"
                    )
                else:
                    mn = float(_stats.loc["min", feat])
                    mx = float(_stats.loc["max", feat])
                    med = float(_stats.loc["50%", feat])
                    input_values[feat] = st.number_input(
                        f"{feat}", min_value=mn, max_value=mx, value=med,
                        format="%.4f", key=f"pred_{feat}"
                    )

        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.form_submit_button("⚡ Predict with All Models", use_container_width=True)

    # ── Run Predictions ───────────────────────────────────────────────────────
    if predict_btn:
        # Build raw input row
        raw_row = {}
        for feat in _features:
            if feat in _le_map:
                raw_row[feat] = _le_map[feat].transform([input_values[feat]])[0]
            else:
                raw_row[feat] = input_values[feat]

        input_df = pd.DataFrame([raw_row], columns=_features)
        input_scaled = pd.DataFrame(
            _scaler.transform(input_df), columns=_features
        )

        st.markdown("---")
        st.markdown("**🔮 Predictions from All Models**")

        pred_rows = []

        if _task == "Classification":
            # Show prediction cards side by side
            model_names = list(_models.keys())
            card_cols = st.columns(min(len(model_names), 4))

            for i, (name, model) in enumerate(_models.items()):
                pred_class = model.predict(input_scaled)[0]
                label = str(pred_class)
                if _target_le:
                    label = str(_target_le.inverse_transform([int(pred_class)])[0])

                confidence = None
                conf_str = "—"
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(input_scaled)[0]
                    confidence = float(np.max(proba))
                    conf_str = f"{confidence * 100:.1f}%"

                color = COLORS[i % len(COLORS)]
                with card_cols[i % 4]:
                    st.markdown(f"""
                    <div class="metric-card" style="border-color:{color}33;">
                        <div class="metric-label">{name}</div>
                        <div style="font-size:1.6rem; font-weight:700; color:{color};
                                    font-family:'Space Mono',monospace; margin:8px 0;">
                            {label}
                        </div>
                        <div style="color:#718096; font-size:0.8rem;">
                            Confidence: <b style="color:{color}">{conf_str}</b>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                pred_rows.append({"Model": name, "Predicted Class": label, "Confidence": conf_str})

            # Probability bar chart
            proba_data = {}
            for name, model in _models.items():
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(input_scaled)[0]
                    if _target_le:
                        class_labels = [str(c) for c in _target_le.classes_]
                    else:
                        class_labels = [str(c) for c in model.classes_]
                    proba_data[name] = dict(zip(class_labels, proba))

            if proba_data:
                st.markdown("<br>**📊 Prediction Probabilities per Model**", unsafe_allow_html=True)
                all_classes = sorted(set(c for d in proba_data.values() for c in d))
                fig_proba = go.Figure()
                for i, (name, probs) in enumerate(proba_data.items()):
                    fig_proba.add_trace(go.Bar(
                        name=name,
                        x=all_classes,
                        y=[probs.get(c, 0) for c in all_classes],
                        marker_color=COLORS[i % len(COLORS)],
                        text=[f"{probs.get(c,0)*100:.1f}%" for c in all_classes],
                        textposition="outside",
                        textfont=dict(size=10, color="#a0aec0"),
                    ))
                fig_proba.update_layout(
                    barmode="group",
                    plot_bgcolor="#12151c", paper_bgcolor="#12151c",
                    xaxis=dict(title="Class", color="#718096", gridcolor="#1e2330"),
                    yaxis=dict(title="Probability", color="#718096", gridcolor="#1e2330",
                               tickformat=".0%", range=[0, 1.15]),
                    font=dict(color="#a0aec0"),
                    legend=dict(bgcolor="#12151c", font=dict(color="#a0aec0")),
                    margin=dict(t=20, b=10, l=10, r=10),
                    height=360,
                )
                st.plotly_chart(fig_proba, use_container_width=True)

        elif _task == "Regression":
            model_names = list(_models.keys())
            card_cols = st.columns(min(len(model_names), 4))

            preds = {}
            for i, (name, model) in enumerate(_models.items()):
                pred_val = float(model.predict(input_scaled)[0])
                preds[name] = pred_val
                color = COLORS[i % len(COLORS)]
                with card_cols[i % 4]:
                    st.markdown(f"""
                    <div class="metric-card" style="border-color:{color}33;">
                        <div class="metric-label">{name}</div>
                        <div style="font-size:1.5rem; font-weight:700; color:{color};
                                    font-family:'Space Mono',monospace; margin:8px 0;">
                            {pred_val:.4f}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                pred_rows.append({"Model": name, "Predicted Value": f"{pred_val:.4f}"})

            # Show spread of predictions
            st.markdown("<br>**📊 Prediction Spread Across Models**", unsafe_allow_html=True)
            fig_spread = go.Figure()
            names_list = list(preds.keys())
            values_list = list(preds.values())
            mean_pred = np.mean(values_list)
            fig_spread.add_trace(go.Bar(
                x=names_list,
                y=values_list,
                marker_color=[COLORS[i % len(COLORS)] for i in range(len(names_list))],
                text=[f"{v:.4f}" for v in values_list],
                textposition="outside",
                textfont=dict(color="#a0aec0", size=11),
            ))
            fig_spread.add_hline(
                y=mean_pred,
                line_dash="dash", line_color="#f6ad55",
                annotation_text=f"Mean: {mean_pred:.4f}",
                annotation_font_color="#f6ad55",
            )
            fig_spread.update_layout(
                plot_bgcolor="#12151c", paper_bgcolor="#12151c",
                xaxis=dict(color="#718096"),
                yaxis=dict(gridcolor="#1e2330", color="#718096"),
                font=dict(color="#a0aec0"),
                margin=dict(t=20, b=10, l=10, r=10),
                height=320,
            )
            st.plotly_chart(fig_spread, use_container_width=True)

        elif _task == "Clustering":
            model_names = list(_models.keys())
            card_cols = st.columns(min(len(model_names), 4))

            for i, (name, model) in enumerate(_models.items()):
                try:
                    cluster = int(model.predict(input_scaled)[0])
                except Exception:
                    # DBSCAN doesn't support predict — use fit_predict on full data + nearest
                    cluster = "N/A"
                color = COLORS[i % len(COLORS)]
                with card_cols[i % 4]:
                    st.markdown(f"""
                    <div class="metric-card" style="border-color:{color}33;">
                        <div class="metric-label">{name}</div>
                        <div style="font-size:1.6rem; font-weight:700; color:{color};
                                    font-family:'Space Mono',monospace; margin:8px 0;">
                            Cluster {cluster}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                pred_rows.append({"Model": name, "Assigned Cluster": str(cluster)})

        # Summary table of all predictions
        if pred_rows:
            st.markdown("<br>**📋 All Predictions Summary**", unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(pred_rows).set_index("Model"), use_container_width=True)

        # Show the input values used
        with st.expander("🔍 Input Values Used", expanded=False):
            input_display = pd.DataFrame([input_values]).T
            input_display.columns = ["Value"]
            st.dataframe(input_display, use_container_width=True)
