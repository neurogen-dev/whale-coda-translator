#!/usr/bin/env python3
"""Train the small CNN coda-type encoder and the linear type probe.

Uses the exact architecture / settings of the released translator
(audio_cnn_final.pt + cnn_probe.joblib). 19 frequent coda types (>=5 clips).
Requires mel_dataset.npz from build_mel_dataset.py.
"""
import argparse, os, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


class AudioCNN(nn.Module):
    def __init__(self, nc):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.c3 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout(0.25)
        self.fc1 = nn.Linear(64 * 4 * 8, 64)
        self.fc2 = nn.Linear(64, nc)
        self.emb = None

    def forward(self, x):
        x = F.relu(self.c1(x)); x = self.pool(x)
        x = F.relu(self.c2(x)); x = self.pool(x)
        x = F.relu(self.c3(x)); x = F.adaptive_avg_pool2d(x, (4, 8))
        x = torch.flatten(x, 1)
        h = F.relu(self.fc1(x)); self.emb = h
        return self.fc2(self.drop(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mel", default="mel_dataset.npz")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    D = np.load(a.mel, allow_pickle=True)
    Xall = D["X"][:, None, :, :].astype(np.float32)
    labels = D["labels"].astype(str)
    cnt = pd.Series(labels).value_counts()
    keep = cnt[cnt >= 5].index
    m = np.isin(labels, keep)
    classes = sorted(set(labels[m]))
    c2i = {c: i for i, c in enumerate(classes)}
    X = Xall[m]; y = np.array([c2i[c] for c in labels[m]])
    print("device", device, "X", X.shape, "classes", len(classes), "range", min(a.seed, a.seed))
    net = AudioCNN(len(classes)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    Xt = torch.tensor(X).to(device); yt = torch.tensor(y, dtype=torch.long).to(device)
    n = len(Xt); batch = 64
    for ep in range(a.epochs):
        net.train(); perm = torch.randperm(n, device=device)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad(); loss = lossf(net(Xt[idx]), yt[idx]); loss.backward(); opt.step()
        print("epoch", ep + 1, "/", a.epochs, "loss", round(loss.item(), 3), flush=True)
    torch.save({"state_dict": net.state_dict(), "classes": classes},
               os.path.join(a.out_dir, "audio_cnn_final.pt"))
    net.eval(); E = []
    with torch.inference_mode():
        for i in range(0, len(Xall), 128):
            net(torch.tensor(Xall[i:i + 128]).to(device))
            E.append(net.emb.cpu().numpy())
    E = np.concatenate(E, 0)
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
    clf.fit(E[m], labels[m])
    joblib.dump({"model": clf, "classes": classes},
                os.path.join(a.out_dir, "cnn_probe.joblib"))
    print("saved", os.path.join(a.out_dir, "audio_cnn_final.pt"), "and cnn_probe.joblib")


if __name__ == "__main__":
    main()
