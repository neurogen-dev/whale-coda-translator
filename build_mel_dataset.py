#!/usr/bin/env python3
"""Build log-mel spectrogram dataset from DSWP WAV clips + join.csv labels.

Example:
  python build_mel_dataset.py --audio-dir /path/to/dswp_audio --labels metadata/join.csv --out mel_dataset.npz

Input WAVs are public DSWP/WhAM clips (see docs/SOURCES.md). The CSV maps
clip -> codaNUM (DominicaCodas) and supplies the CodaType label.
"""
import argparse, os, time
import numpy as np
import pandas as pd
from extract_mel import extract


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--labels", default="metadata/join.csv")
    ap.add_argument("--out", default="mel_dataset.npz")
    a = ap.parse_args()
    j = pd.read_csv(a.labels)
    X, ids, labels, units, dates = [], [], [], [], []
    t0 = time.time()
    for _, r in j.iterrows():
        p = os.path.join(a.audio_dir, f"{int(r['clip'])}.wav")
        if not os.path.exists(p):
            continue
        try:
            X.append(extract(p))
        except Exception as e:
            print("FAIL", r["clip"], e)
            continue
        ids.append(int(r["clip"]))
        labels.append(r["CodaType"])
        units.append(r["Unit"])
        dates.append(r["Date"])
        if len(X) % 200 == 0:
            print(len(X), "done", round(time.time() - t0, 1), "s", flush=True)
    np.savez_compressed(a.out, X=np.stack(X), ids=np.array(ids),
                        labels=np.array(labels, dtype=object),
                        units=np.array(units, dtype=object),
                        dates=np.array(dates, dtype=object))
    print("saved", a.out, np.stack(X).shape, "in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
