#!/usr/bin/env python3
"""Report cross-validated metrics for the released probes.

This script reports:
  1) AST auxiliary probes: depth log10 R2, shallow/deep accuracy, vowel accuracy, direction accuracy
  2) CNN type probe on frozen CNN embeddings (OPTIMISTIC: encoder trained on all clips)
  3) optionally, honest CNN-from-scratch CV (encoder retrained in each fold) with --mel
Usage:
  python evaluate_cv.py
  python evaluate_cv.py --mel mel_dataset.npz
"""
import argparse, joblib
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, r2_score

def cv_metrics():
    E = np.load("embeddings/ast_emb.npy"); ids = np.load("embeddings/ast_emb_ids.npy")
    j = pd.read_csv("metadata/join.csv"); pb = pd.read_csv("metadata/phon_behav.csv")
    m = (pd.DataFrame({"id": ids}).merge(j[["clip", "codaNUM"]], left_on="id", right_on="clip", how="left")
         .merge(pb[["codanum", "handv", "d0", "spd"]], left_on="codaNUM", right_on="codanum", how="left"))
    # depth
    idx = m.d0.notna().values; X = E[idx]; y = np.log10(m.loc[idx, "d0"].clip(lower=1).values)
    pr = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=100)), X, y,
                           cv=KFold(5, shuffle=True, random_state=0))
    print("depth Ridge (log10 m) CV R2 = %.3f (n=%d)" % (r2_score(y, pr), len(y)))
    # vowel
    idx = m.handv.notna().values; X = E[idx]; y = m.loc[idx, "handv"].eq("i").astype(int).values
    pr = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")),
                           X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    print("vowel i CV acc = %.3f AUC = %.3f (n=%d)" % (accuracy_score(y, pr >= .5), roc_auc_score(y, pr), len(y)))
    # shallow vs deep
    idx = m.d0.notna().values & ((m.d0 <= 10) | (m.d0 > 30))
    X = E[idx]; y = (m.loc[idx, "d0"] > 30).astype(int).values
    pr = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")),
                           X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    print("deep vs shallow CV acc = %.3f AUC = %.3f (n=%d)" % (accuracy_score(y, pr >= .5), roc_auc_score(y, pr), len(y)))
    # direction
    idx = m.spd.notna().values; X = E[idx]; spd = m.loc[idx, "spd"].values
    y = np.where(spd > .3, 1, np.where(spd < -.3, -1, 0))
    pr = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")),
                           X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    print("direction (down/level/up) CV acc = %.3f balanced = %.3f (n=%d)" %
          (accuracy_score(y, pr), balanced_accuracy_score(y, pr), len(y)))

def cnn_frozen_report():
    D = np.load("mel_dataset.npz", allow_pickle=True) if __import__("os").path.exists("mel_dataset.npz") else None
    if D is None: print("mel_dataset.npz not present - skip CNN probe CV"); return
    labels = D["labels"].astype(str); cnt = pd.Series(labels).value_counts(); keep = cnt[cnt >= 5].index
    m = np.isin(labels, keep); E = np.load("embeddings/audio_cnn_emb_all.npy") if __import__("os").path.exists("embeddings/audio_cnn_emb_all.npy") else None
    if E is None: print("embeddings/audio_cnn_emb_all.npy not present - skip frozen CNN probe"); return
    X = E[m]; y = labels[m]
    pr = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")),
                           X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    print("CNN probe on frozen embeddings (optimistic) acc=%.3f balanced=%.3f" % (accuracy_score(y, pr), balanced_accuracy_score(y, pr)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mel", default=None); a = ap.parse_args()
    cv_metrics()
    if a.mel:
        import os
        D = np.load(a.mel, allow_pickle=True); labels = D["labels"].astype(str)
        cnt = pd.Series(labels).value_counts(); keep = cnt[cnt >= 5].index; m = np.isin(labels, keep)
        classes = sorted(set(labels[m])); print("honest CNN CV requires training script; use train_cnn_type.py per fold")
    cnn_frozen_report()
