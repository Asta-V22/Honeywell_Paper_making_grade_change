"""Health check script — run to verify project state."""
import sys; sys.path.insert(0, '.')
import pandas as pd, json
from pathlib import Path

meta = pd.read_parquet('data/generated/metadata.parquet')
feat = pd.read_parquet('data/generated/features.parquet')
with open('models/metrics.json') as f:
    m = json.load(f)

n_s = (meta["outcome"] == "success").sum()
n_f = (meta["outcome"] == "failure").sum()
print("=== PROJECT HEALTH CHECK ===")
print("Episodes:", len(meta), "( success:", n_s, "/ failure:", n_f, ")")
print("Feature rows:", len(feat))
print("Feature cols:", m["dataset"]["n_features"])
print("Classifier: F1=", m["classifier"]["f1"], "AUC=", m["classifier"]["auc_roc"])
print("Regressor: R2=", m["regressor"]["r2"], "RMSE=", m["regressor"]["rmse"])
print()

print("Target columns:", "will_go_offspec_5min" in feat.columns, "max_bw_deviation_5min" in feat.columns)
print("grade_change_active:", "grade_change_active" in feat.columns)

offspec_counts = feat["will_go_offspec_5min"].value_counts().to_dict()
print("Offspec label dist:", offspec_counts)
print()

models = ["offspec_classifier.joblib", "deviation_regressor.joblib", "shap_explainer.joblib",
          "similarity_engine.joblib", "feature_columns.joblib", "correlation_db.json", "metrics.json"]
for mf in models:
    p = Path("models") / mf
    sz = p.stat().st_size // 1024 if p.exists() else 0
    print("  ", mf, ":", "OK" if p.exists() else "MISSING", "(", sz, "KB)")
print()

from engines.prediction_engine import PredictionEngine
pe = PredictionEngine("models"); pe.load()
row = feat[feat["grade_change_active"] == 1].iloc[[50]]
r = pe.predict_and_explain(row, top_n=3)
print("Prediction test: risk=", r["risk_level"], "prob=", round(r["offspec_probability"], 3))
print("  top_feat=", r["top_features"][0]["feature"])
print()

with open("models/correlation_db.json") as f:
    corr = json.load(f)
print("Correlations:", len(corr.get("novel", [])), "novel,", len(corr.get("known", [])), "known,", len(corr.get("granger", [])), "granger")
print()

fm = meta["failure_mode"].value_counts(dropna=False)
print("Failure modes:")
for k, v in fm.items():
    label = k if k is not None else "None (success)"
    print("  ", label, ":", v)
