#!/usr/bin/env python3
"""Fit the AST-embedding auxiliary probes: depth, vowel a/i, movement direction.

Inputs:
  embeddings/ast_emb.npy      mean-pooled AST (AudioSet) embeddings, one per clip
  embeddings/ast_emb_ids.npy  clip IDs in the same order as join.csv
  metadata/join.csv           clip -> codaNUM -> CodaType
  metadata/phon_behav.csv     codaNUM labels: handv (a/i), d0 (depth m), spd (m/s)

Output: ast_aux_probes.joblib (used by whale_translator.py).
"""
import argparse, joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ast-emb", default="embeddings/ast_emb.npy")
    ap.add_argument("--ids", default="embeddings/ast_emb_ids.npy")
    ap.add_argument("--join", default="metadata/join.csv")
    ap.add_argument("--phon", default="metadata/phon_behav.csv")
    ap.add_argument("--out", default="ast_aux_probes.joblib")
    a = ap.parse_args()
    E = np.load(a.ast_emb); ids = np.load(a.ids)
    j = pd.read_csv(a.join); pb = pd.read_csv(a.phon)
    m = (pd.DataFrame({"id": ids})
         .merge(j[["clip", "codaNUM"]], left_on="id", right_on="clip", how="left")
         .merge(pb[["codanum", "handv", "d0", "spd"]], left_on="codaNUM", right_on="codanum", how="left"))
    aux = {}
    idx = m.d0.notna().values
    aux["depth_reg"] = make_pipeline(StandardScaler(), Ridge(alpha=100)).fit(
        E[idx], np.log10(m.loc[idx, "d0"].clip(lower=1).values))
    idx = m.handv.notna().values
    aux["vowel_clf"] = make_pipeline(StandardScaler(), LogisticRegression(
        C=0.1, max_iter=2000, class_weight="balanced")).fit(
        E[idx], m.loc[idx, "handv"].eq("i").astype(int).values)
    idx = m.spd.notna().values
    spd = m.loc[idx, "spd"].values
    y3 = np.where(spd > 0.3, 1, np.where(spd < -0.3, -1, 0))
    aux["dir_clf"] = make_pipeline(StandardScaler(), LogisticRegression(
        C=0.1, max_iter=2000, class_weight="balanced")).fit(E[idx], y3)
    aux.update(n_depth=int(m.d0.notna().sum()), n_vowel=int(m.handv.notna().sum()),
               n_dir=int(m.spd.notna().sum()))
    joblib.dump(aux, a.out)
    print("saved", a.out, "n:", {k: int(v) for k, v in aux.items() if k.startswith("n_")})


if __name__ == "__main__":
    main()
