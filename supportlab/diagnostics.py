"""Project 2: supervised classification, anomaly detection and clustering."""
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, silhouette_score, adjusted_rand_score, average_precision_score, roc_auc_score)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .data import DATA, ROOT, FEATURES, generate

REPORTS=ROOT/"reports"/"diagnostics"
ARTIFACTS=ROOT/"artifacts"
CHECKS={
 "disk_pressure":["df -h","df -i","Inspect volume growth and retention policy"],
 "memory_pressure":["oc describe pod <pod>","oc top pod <pod>","Inspect OOM events and resource limits"],
 "network_dns":["getent hosts <service>","Check DNS configuration and network policies","Inspect CoreDNS logs"],
 "image_pull":["oc describe pod <pod>","Check registry connectivity, image tag and pull secret references"],
 "automation_failure":["ansible-inventory --graph","Review failed task and inventory authentication configuration"],
 "healthy":["Review monitoring trends; no urgent restart is indicated"]
}

def train(raw=None, export=True):
    if raw is None:
        if not (DATA/"telemetry.csv").exists(): generate()
        raw=pd.read_csv(DATA/"telemetry.csv")
    x=raw[FEATURES]; y=raw["cause"]
    X_train,X_test,y_train,y_test=train_test_split(x,y,test_size=.25,random_state=42,stratify=y)
    models={
      "dummy":make_pipeline(SimpleImputer(strategy="median"),DummyClassifier(strategy="most_frequent")),
      "logistic_regression":make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(max_iter=1000)),
      "random_forest":make_pipeline(SimpleImputer(strategy="median"),RandomForestClassifier(n_estimators=140,min_samples_leaf=3,random_state=42,n_jobs=2))}
    # Select on training-only stratified CV, not the holdout.
    cv=StratifiedKFold(n_splits=4,shuffle=True,random_state=42)
    scores={name:float(cross_val_score(m,X_train,y_train,cv=cv,scoring="f1_macro").mean()) for name,m in models.items()}
    best=max(scores,key=scores.get); model=models[best].fit(X_train,y_train)
    pred=model.predict(X_test)
    report={"train_rows":len(X_train),"test_rows":len(X_test),"training_cv_macro_f1":scores,"selected_model":best,
            "test_accuracy":float(accuracy_score(y_test,pred)),"test_macro_f1":float(f1_score(y_test,pred,average="macro")),
            "per_class":classification_report(y_test,pred,output_dict=True,zero_division=0)}
    prep=make_pipeline(SimpleImputer(strategy="median"),StandardScaler()).fit(X_train)
    ztrain=prep.transform(X_train); ztest=prep.transform(X_test)
    km=KMeans(n_clusters=6,random_state=42,n_init=12).fit(ztrain)
    clusters=km.predict(ztest)
    report["clustering"]={"heldout_silhouette":float(silhouette_score(ztest,clusters)),
        "adjusted_rand_index_against_synthetic_labels":float(adjusted_rand_score(y_test,clusters)),
        "cluster_sizes":{str(k):int(v) for k,v in zip(*np.unique(clusters,return_counts=True))}}
    # IsolationForest fits the healthy training population only (novelty detection).
    # No holdout records are used to fit either preprocessing or model.
    normal=X_train.loc[y_train=="healthy"]
    detector=make_pipeline(SimpleImputer(strategy="median"),IsolationForest(n_estimators=120,contamination=.10,random_state=42)).fit(normal)
    risk=-detector.decision_function(X_test)
    truth=(y_test!="healthy").astype(int)
    report["anomaly_detection"]={"roc_auc":float(roc_auc_score(truth,risk)),
        "average_precision":float(average_precision_score(truth,risk))}
    if export:
        REPORTS.mkdir(parents=True,exist_ok=True); ARTIFACTS.mkdir(exist_ok=True)
        (REPORTS/"metrics.json").write_text(json.dumps(report,indent=2))
        pd.DataFrame(report["per_class"]).T.to_csv(REPORTS/"classification_report.csv")
        pd.crosstab(pd.Series(y_test.to_numpy(),name="cause"),pd.Series(clusters,name="cluster")).to_csv(REPORTS/"cluster_profiles.csv")
        fig,ax=plt.subplots(figsize=(8,7),layout="constrained")
        ConfusionMatrixDisplay.from_predictions(y_test,pred,xticks_rotation=40,cmap="Blues",ax=ax,colorbar=False)
        ax.set_title("Held-out incident classification | synthetic telemetry")
        fig.savefig(REPORTS/"confusion_matrix.png",dpi=150); plt.close(fig)
        joblib.dump({"classifier":model,"detector":detector,"features":FEATURES},ARTIFACTS/"diagnostics.joblib")
    return report

def diagnose(values, artifact=None):
    if artifact is None:
        if not (ARTIFACTS/"diagnostics.joblib").exists(): train()
        artifact=joblib.load(ARTIFACTS/"diagnostics.joblib")
    # Only load model artifacts from this trusted local training pipeline.
    missing=set(FEATURES)-set(values)
    extra=set(values)-set(FEATURES)
    if missing or extra: raise ValueError(f"Expected telemetry schema; missing={sorted(missing)}, extra={sorted(extra)}")
    row=pd.DataFrame([{k:values[k] for k in FEATURES}])
    for col in FEATURES:
        row[col]=pd.to_numeric(row[col],errors="raise")
        limit=100 if col.endswith("_pct") else float("inf")
        if not np.isfinite(row[col]).all() or not row[col].between(0,limit).all(): raise ValueError(f"Invalid {col}")
    clf=artifact["classifier"]
    probabilities=clf.predict_proba(row)[0]
    label=str(clf.predict(row)[0]); confidence=float(max(probabilities))
    return {"candidate_cause":label,"model_probability":confidence,
            "triage_status":"human_review" if confidence<.65 else "suggested_review",
            "anomaly_score":float(-artifact["detector"].decision_function(row)[0]),
            "read_only_checks":CHECKS[label],"warning":"Advisory only; verify evidence before changing a production system."}

if __name__=="__main__":
    print(json.dumps(train(),indent=2))
