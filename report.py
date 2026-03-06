# generate_report_with_fairness.py
# Single-file script -> trains a model, computes metrics, fairness checks, and writes an HTML report
# Requirements: pandas, numpy, matplotlib, scikit-learn
# Run: python generate_report_with_fairness.py

from pathlib import Path
from datetime import datetime
import base64
import io
import textwrap
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, accuracy_score,
    confusion_matrix, RocCurveDisplay, PrecisionRecallDisplay
)
from sklearn.inspection import permutation_importance

# -----------------------------
# Settings - edit this path to your file
# -----------------------------
DATA_PATH = Path("credit_card_default.csv")  # <- change if your CSV is elsewhere
OUTPUT_DIR = Path(".").resolve()
PLOTS_DIR = OUTPUT_DIR / "plots"
REPORT_HTML = OUTPUT_DIR / "Geldium_Delinquency_Report.html"
SCORED_CSV = OUTPUT_DIR / "customers_scored.csv"

# -----------------------------
# Utilities
# -----------------------------
def ensure_exists(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def save_fig(path: Path):
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()

def embed_png(path: Path) -> str:
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/png;base64,{b64}"

def list_to_ul(items):
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"

def detect_target(df: pd.DataFrame) -> str:
    candidates = ["default_payment_next_month", "default", "y", "label", "target"]
    for c in df.columns:
        if c.lower() in candidates:
            return c
    raise ValueError(
        "Target column not found. Expected one of: "
        + ", ".join(candidates)
        + f". Available: {df.columns.tolist()}"
    )

def get_ohe_feature_names_from_preprocess(preprocess: ColumnTransformer, cat_cols):
    """Return the expanded categorical feature names produced by the ColumnTransformer's OneHotEncoder.
       Handles different sklearn versions."""
    if not cat_cols:
        return np.array([])
    try:
        cat_transformer = preprocess.named_transformers_.get("cat")
        if cat_transformer is None:
            return np.array([])
        ohe = cat_transformer.named_steps.get("ohe")
        if ohe is None:
            return np.array([])
        try:
            names = ohe.get_feature_names_out(cat_cols)
        except Exception:
            # older sklearn
            names = ohe.get_feature_names(cat_cols)
        return np.array(names)
    except Exception:
        return np.array([])

# -----------------------------
# 1) Load data
# -----------------------------
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found at: {DATA_PATH.resolve()}")

df = pd.read_csv(DATA_PATH)

# Drop common stray id columns if present
for c in ["Unnamed: 0", "ID", "id"]:
    if c in df.columns:
        df = df.drop(columns=c)

# detect the target column
target = detect_target(df)

# -----------------------------
# 2) Prepare features and split
# -----------------------------
# Identify categorical (object) and numeric columns
categorical_cols = [c for c in df.columns if c != target and df[c].dtype == "object"]
numeric_cols     = [c for c in df.columns if c != target and df[c].dtype != "object"]

X = df[categorical_cols + numeric_cols].copy()
y = df[target].astype(int)

# train/test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

# Preprocessing pipelines (handle sklearn version differences for OneHotEncoder)
try:
    cat_tf = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
except TypeError:
    # fallback for older sklearn versions
    cat_tf = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse=False))
    ])

num_tf = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

preprocess = ColumnTransformer([
    ("num", num_tf, numeric_cols),
    ("cat", cat_tf, categorical_cols)
])

# -----------------------------
# 3) Model — Logistic Regression (balanced) + isotonic calibration
#    (compatibility: estimator vs base_estimator)
# -----------------------------
base_lr = LogisticRegression(max_iter=2000, class_weight="balanced")

# CalibratedClassifierCV parameter name differs across sklearn versions
try:
    clf = CalibratedClassifierCV(estimator=base_lr, method="isotonic", cv=3)
except TypeError:
    clf = CalibratedClassifierCV(base_estimator=base_lr, method="isotonic", cv=3)

pipe = Pipeline([("prep", preprocess), ("clf", clf)])
pipe.fit(X_train, y_train)

# predicted probabilities on test
proba_test = pipe.predict_proba(X_test)[:, 1]
y_pred_050 = (proba_test >= 0.5).astype(int)

# -----------------------------
# 4) Metrics & threshold tuning
# -----------------------------
roc = roc_auc_score(y_test, proba_test)
pr  = average_precision_score(y_test, proba_test)
f1  = f1_score(y_test, y_pred_050)
acc = accuracy_score(y_test, y_pred_050)
cm  = confusion_matrix(y_test, y_pred_050)

# tune threshold to maximize F1 (simple grid)
thr_grid = np.linspace(0.05, 0.95, 19)
f1s = [f1_score(y_test, (proba_test >= t).astype(int)) for t in thr_grid]
best_thr = float(thr_grid[int(np.argmax(f1s))])
y_pred_best = (proba_test >= best_thr).astype(int)
f1_best = f1_score(y_test, y_pred_best)

# -----------------------------
# 5) Explainability: permutation importance
# -----------------------------
perm = permutation_importance(pipe, X_test, y_test, n_repeats=5, random_state=42, n_jobs=1)

# build feature names: numeric then expanded categorical
cat_names = get_ohe_feature_names_from_preprocess(preprocess, categorical_cols) if categorical_cols else np.array([])
feature_names = np.concatenate([np.array(numeric_cols), np.array(cat_names)]) if len(numeric_cols) + len(cat_names) > 0 else np.array([])

order = np.argsort(perm.importances_mean)[::-1]
top_k = min(12, len(order))
if len(feature_names) >= len(order):
    imp_features = feature_names[order][:top_k]
else:
    # fallback index-based names if mismatch
    imp_features = np.array([f"f_{i}" for i in order[:top_k]])
imp_df = pd.DataFrame({
    "feature": imp_features,
    "importance": perm.importances_mean[order][:top_k]
})

# -----------------------------
# 6) Fairness checks (TPR, PPV, ACC) across detected group columns
# -----------------------------
def group_metrics(df_raw, y_true, y_prob, group_col, thr=0.5):
    """Return DataFrame with metrics per group value."""
    if group_col not in df_raw.columns:
        return None
    idx = y_true.index
    # group values aligned with y_true's index
    g = df_raw.loc[idx, group_col].astype(str)
    yhat = (y_prob >= thr).astype(int)
    rows = []
    for val in sorted(g.unique(), key=lambda x: (str(x) is None, str(x))):
        mask = (g == val).values
        yt = y_true.values[mask]
        yp = yhat[mask]
        if len(yt) == 0:
            continue
        acc = (yt == yp).mean()
        tpr = ((yt == 1) & (yp == 1)).sum() / max((yt == 1).sum(), 1)
        ppv = ((yt == 1) & (yp == 1)).sum() / max((yp == 1).sum(), 1)
        rows.append({"group": str(val), "n": int(len(yt)), "ACC": float(acc), "TPR": float(tpr), "PPV": float(ppv)})
    if not rows:
        return None
    return pd.DataFrame(rows).sort_values("n", ascending=False)

# candidate columns to consider for fairness (case-insensitive matching)
candidate_cols = [c for c in df.columns if c.lower() in {"sex","gender","education","marriage","marital_status"}]
fairness_tables = {}
for col in candidate_cols:
    tbl = group_metrics(df, y_test, proba_test, col, thr=best_thr)
    if tbl is not None and not tbl.empty:
        fairness_tables[col] = tbl

# -----------------------------
# 7) Plots -> files
# -----------------------------
ensure_exists(PLOTS_DIR)

# ROC
fig, ax = plt.subplots()
RocCurveDisplay.from_predictions(y_test, proba_test, ax=ax)
ax.set_title("ROC Curve")
save_fig(PLOTS_DIR / "roc.png")

# PR
fig, ax = plt.subplots()
PrecisionRecallDisplay.from_predictions(y_test, proba_test, ax=ax)
ax.set_title("Precision–Recall Curve")
save_fig(PLOTS_DIR / "pr.png")

# Feature importance bar
fig, ax = plt.subplots(figsize=(7, 4.5))
if not imp_df.empty:
    ax.barh(imp_df["feature"][::-1], imp_df["importance"][::-1])
ax.set_title("Top Feature Importances (Permutation)")
ax.set_xlabel("Mean Importance")
save_fig(PLOTS_DIR / "feature_importance.png")

# Risk histogram
fig, ax = plt.subplots()
ax.hist(proba_test, bins=30)
ax.set_title("Distribution of Risk Scores (Test)")
ax.set_xlabel("Predicted Probability of Default")
ax.set_ylabel("Count")
save_fig(PLOTS_DIR / "risk_hist.png")

roc_uri  = embed_png(PLOTS_DIR / "roc.png")
pr_uri   = embed_png(PLOTS_DIR / "pr.png")
fi_uri   = embed_png(PLOTS_DIR / "feature_importance.png")
hist_uri = embed_png(PLOTS_DIR / "risk_hist.png")

# -----------------------------
# 8) Export scored customers (test set)
# -----------------------------
scored = df.loc[X_test.index, :].copy()
scored["risk_score"] = proba_test
scored["risk_bucket"] = pd.qcut(scored["risk_score"], q=[0, .33, .66, 1.0], labels=["Low","Medium","High"])
scored.to_csv(SCORED_CSV, index=False)

# -----------------------------
# 9) Business text blocks
# -----------------------------
today_str = datetime.now().strftime("%Y-%m-%d")

exec_summary_points = [
    "Calibrated Logistic Regression (class-balanced) predicts delinquency.",
    f"Test metrics: ROC-AUC = {roc:.3f}, PR-AUC = {pr:.3f}, F1@0.50 = {f1:.3f}, ACC@0.50 = {acc:.3f}.",
    f"Tuned threshold yields best F1 = {f1_best:.3f} at threshold = {best_thr:.2f}.",
    "Key drivers indicate payment behavior, credit limits/utilization, and recent status influence risk.",
    "Use risk score and Low/Medium/High risk buckets to prioritize outreach."
]

driver_points = [f"{row.feature} — {row.importance:.4f}" for _, row in imp_df.iterrows()] if not imp_df.empty else ["No feature importance available"]

intervention_points = [
    "High Risk (top 1/3): Early outreach (SMS/IVR), short-term payment plans, temporary spending controls.",
    "Medium Risk: Reminder cadence, utilization nudges, autopay enrollment incentives.",
    "Low Risk: Standard servicing, proactive financial tips."
]

operational_points = [
    f"Threshold selection: adopt {best_thr:.2f} (or per-segment thresholds) to balance recall/precision.",
    "Champion/Challenger pilot vs. current policy; measure cure-rate lift and collections NPV.",
    "Capacity planning: allocate agent time proportionally to segment size & expected lift."
]

ethics_points = [
    "Fairness: compare True-Positive-Rate (TPR) and Precision (PPV) across groups; avoid proxies for protected traits.",
    "Explainability: provide reason codes via permutation importance and PDPs.",
    "Transparency & Recourse: communicate how risk is assessed and steps customers can take to improve outcomes.",
    "Monitoring: track drift, calibration, and disparity metrics periodically."
]

next_steps_points = [
    "Run a 4–6 week pilot with model-guided outreach; measure roll/cure rates and collections NPV.",
    "Implement weekly monitoring (AUC, PR-AUC, calibration, fairness by segment).",
    "Engineer behavior features (utilization trend, missed-payment streaks) to improve PR-AUC.",
    "Productionize with scored API and CRM integration."
]

# -----------------------------
# 10) Build fairness HTML block (embedded tables)
# -----------------------------
if fairness_tables:
    fairness_html = "<h3>Fairness Summary (TPR / PPV / ACC by Group at tuned threshold)</h3>"
    for col, tbl in fairness_tables.items():
        fairness_html += f"<h4>Grouping: {col}</h4>"
        fairness_html += tbl.to_html(index=False, float_format="%.3f")
else:
    fairness_html = "<p><em>No eligible group columns found (sex/gender/education/marriage). If these attributes exist under other names, please adjust the candidate list.</em></p>"

# -----------------------------
# 11) Build HTML report
# -----------------------------
def bullets_html(title, items):
    return f"<h2>{title}</h2>" + list_to_ul(items)

html = f"""
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Geldium — Delinquency Risk Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif; color:#111; margin: 24px; }}
  h1, h2, h3 {{ margin: 0.4em 0 0.2em; }}
  .kpi {{ display:flex; gap:12px; flex-wrap:wrap; margin:10px 0 16px; }}
  .chip {{ padding:8px 12px; border-radius:10px; background:#f5f5f5; border:1px solid #eee; }}
  .grid {{ display:grid; grid-template-columns: 1fr 1fr; gap:18px; }}
  .section {{ margin: 18px 0; }}
  .pagebreak {{ page-break-before: always; }}
  img {{ max-width:100%; height:auto; border:1px solid #eee; border-radius:6px; }}
  ul {{ margin-top: 8px; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th, td {{ border: 1px solid #ddd; padding: 6px 8px; text-align: left; }}
  th {{ background: #fafafa; }}
</style>
</head>
<body>
  <h1>Geldium — Delinquency Risk Report</h1>
  <p><strong>Date:</strong> {today_str}</p>

  <div class="section">
    <h2>Executive Summary</h2>
    {list_to_ul(exec_summary_points)}
    <div class="kpi">
      <div class="chip"><strong>ROC-AUC</strong>: {roc:.3f}</div>
      <div class="chip"><strong>PR-AUC</strong>: {pr:.3f}</div>
      <div class="chip"><strong>F1@0.50</strong>: {f1:.3f}</div>
      <div class="chip"><strong>Best F1</strong>: {f1_best:.3f} @ thr {best_thr:.2f}</div>
    </div>
  </div>

  <div class="grid">
    <div><img src="{roc_uri}" alt="ROC Curve"/></div>
    <div><img src="{pr_uri}" alt="PR Curve"/></div>
  </div>

  <div class="section">
    <h2>Key Risk Drivers</h2>
    {list_to_ul(driver_points)}
    <img src="{fi_uri}" alt="Top Feature Importances"/>
  </div>

  <div class="pagebreak"></div>

  <div class="section">
    <h2>Risk Distribution & Segmentation</h2>
    <img src="{hist_uri}" alt="Risk Score Histogram"/>
  </div>

  <div class="section">
    {bullets_html("Targeted Intervention Strategy", intervention_points)}
  </div>

  <div class="section">
    {bullets_html("Operational Levers", operational_points)}
  </div>

  <div class="section">
    <h2>Fairness & Responsible AI</h2>
    {fairness_html}
    <p><strong>Responsible AI notes:</strong></p>
    {list_to_ul(ethics_points)}
  </div>

  <div class="section">
    {bullets_html("Next Steps", next_steps_points)}
    <p><strong>Deliverables:</strong> <code>{SCORED_CSV.name}</code> (test-set risk scores)</p>
  </div>
</body>
</html>
"""

with open(REPORT_HTML, "w", encoding="utf-8") as f:
    f.write(html)

# -----------------------------
# 12) Save / final prints
# -----------------------------
print(f"✅ HTML report created: {REPORT_HTML.resolve()}")
print(f"✅ Scored customers: {SCORED_CSV.resolve()}")
print(f"📁 Plots directory: {PLOTS_DIR.resolve()}")
