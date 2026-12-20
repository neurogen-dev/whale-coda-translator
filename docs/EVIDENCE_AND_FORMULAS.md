# Mathematical evidence and formulas

This file records the quantitative claims behind the translator and the wider decoding notes.
All numbers below come from the session's reproducible analyses; sources are in `docs/SOURCES.md`.

## 1. Metrics and estimators used

- Accuracy: `acc = (1/n) Σ 1[ŷ_i = y_i]`.
- Balanced accuracy (majority-class-blind): mean of per-class recalls `bal = (1/K) Σ_k (TP_k / n_k)`.
- ROC AUC for binary score `s(x)`; valid for imbalanced labels.
- Mutual information (bits): `MI(X;Y) = Σ_{x,y} p(x,y) log2 [ p(x,y) / (p(x)p(y)) ]`.
- Spearman rank correlation `ρ` (robust to monotone nonlinearity).
- Coefficient of determination `R² = 1 − SS_res/SS_tot`.
- Ridge regression: `β = argmin ‖y − Xβ‖² + α‖β‖²` (α=100 for depth; log10-depth target).
- Logistic probe: `p(y|x) = softmax(W φ(x)+b)` with `L2` penalty; class weights `w_k ∝ n_k^{-1}` act as cost-sensitive training for imbalanced types.
- Softmax temperature scaling (reported in research notes): `p_T(y|x) = softmax(log p(y|x)/T)`; fitted on OOF predictions.
- Conformal classification set: score `s(x,y)=1−p(y|x)`, threshold `q` at the `⌈(n+1)(1−α)⌉/n` empirical quantile;
  prediction set `{y : p(y|x) ≥ 1−q}` has finite-sample coverage `≥1−α` under exchangeability.

All cross-validated numbers below are exploratory: the same archives have been used for other questions.

## 2. Decoded acoustic layers (summary of the research programme)

| Layer | Result (evidence) |
|---|---|
| Depth / state (the "key") | a/i vowel and resonance peak f1pk track depth. Spearman(f1pk, depth) = **+0.808** (n=904). Median depth a=71.7 m vs i=6.95 m. Depth alone predicts i within ATWOOD with acc 0.958 (AUC 0.979). Fit `f1pk ≈ 3829 + 1108·ln(P_atm)` gives R²=0.604. Raw-audio replication on 94 ATWOOD clips: corr(peak, depth)=+0.597. Decoder from resonance: log10 depth R²=0.652 (GroupKFold by whale). |
| Vertical movement | duration/tempo predicts up/down: Spearman(duration, speed)=−0.653; duration-only AUC 0.892 (|v|>0.2), 0.947 (|v|>0.3), 0.961 (|v|>0.5). Single-coda 4-state dive-phase decoder: acc 0.646, balanced 0.615 (majority 0.301). |
| First inter-click interval (Codex) | ICI1 <230 ms → likely descending; 230–450 ms → slow/level; >450 ms → likely ascending. Held-out threshold tuning: 951/1300 = **73.2%** vs majority 711/1300 (54.7%). Lead verified on 934 rows: acc **75.5%**; in deep+fast subset median ICI1 ascent 455 ms vs descent 100 ms. |
| Dialect / social identity | rq3 rhythm features → clan acc 0.773 (balanced 0.708; majority 0.258); MI(clan; coda type)=2.016 bits. ETP (16,995 codas) acc 0.864 (balanced 0.809), MI=0.775 bits. Unit MI(type)=0.798 bits. |
| Structure (A-B-A) | Among triples with a≠b,b≠c, P(a=c)=0.520 (Assayag per-whale) vs Markov-1 surrogate 0.293; ETP 0.301 vs 0.121; survives depth control. Inserted B tends to have more clicks (70% vs 46%, p=0.0009) and is often rhythmically related. |
| Social/pragmatic | Short (≤4 click) codas more likely in exchange (logistic coef +1.077 after depth/whale). Listener acceleration after partner fast coda: +0.105 m/s (p=0.002); type-specific listener effect beyond duration F=6.62 (p=6e−11); addressivity type effect beyond depth/duration/tag LR=60.7 (p=9e−8). Response latencies anti-correlate: Spearman −0.301 (pure ABAB −0.377). |
| Individual / kin | Individual repertoire profiles differ: MI(individual; type)=1.204 bits; single-call classifier weak. Mother–daughter repertoire JS distances at 2–15th percentile of all whale pairs (n=3). |
| Limits | No lexical translation or overall order≥2 grammar found. All known coda-recorded whales are female; age effects not significant in n=7–12 sample. Binaural/amplitude metadata mostly rig. |

Details and full lab log: https://github.com/neurogen-dev/whale-coda-translator (this repo) and the upstream
research report linked from the PR. The independent journal of Codex (2026) is the source of the first-interval,
dive-sequence and audio-shape checks.

## 3. Translator model evidence

Data for the coda-type CNN: 1,382 joined DSWP/WhAM clips; 19 classes with ≥5 clips → 1,360 clips.
Log-mel: 32 kHz, n_fft=1024, hop=512, 64 mel bins, 2.0 s window starting 0.30 s; per-clip standardisation.

- **Honest StratifiedKFold CV of the small CNN classifier trained from scratch** (19 classes; model retrained per fold): **acc 0.651, balanced 0.235** (majority 0.425); GroupKFold by unit (4 units): acc 0.430, balanced 0.101. This is the conservative benchmark.
- **Released translator type head**: encoder `audio_cnn_final.pt` + logistic probe `cnn_probe.joblib`; on frozen embeddings from the final encoder, 5-fold probe CV gives **acc 0.679, balanced 0.594**. The encoder was trained on all clips → optimistic for type; no hyperparameter tuning on test.
- **AST pretrained embedding probe (honest, encoder frozen)**: logistic probe for coda type gave acc 0.547, balanced 0.394 (not selected for type).
- **AST auxiliary probes** trained on 94 ATWOOD clips with S06 depth (5-fold CV; n in parentheses):
  depth Ridge log10 R² = **0.884** (n=94); shallow ≤10 vs deep >30 logistic acc = **0.989**, AUC 0.992 (n=92);
  vowel i/a acc = **0.914**, AUC 0.967 (n=93); direction 3-class acc = **0.989**, balanced 0.986 (binary extreme desc/asc AUC 1.000). Same-session/one-individual CV → cross-session generalisation is not established.
- **Duration rule fallback** (Codex): fast five-click (<0.5 s) → descending 203/218; stretched (>1.4 s) → ascending 30/35; per-tag accuracy 87.2%; used when AST direction confidence <0.6.
- **Ensemble / calibration experiments** (not part of the previous released translator): honest raw-mel CV with
  SpecAugment + label smoothing + mixup + weight decay + class weights + MLP probe gave ensemble acc 0.701,
  balanced 0.522, NLL 1.077; temperature T=0.827 reduced NLL to 1.052 and ECE 0.103→0.066; conformal α=0.10 gave
  empirical coverage 0.901 at mean set size 2.76. Kept as research notes; the released translator is the earlier simpler version.

## 4. What the translator outputs and uncertainty

Fields: `ctype`, `type_confidence`, `type_top3`, `depth_est_m`, `state` (shallow/mid/deep), `vowel` (a/i/mixed),
`direction_ast`, `direction_ast_conf`, `duration_est_s`, `duration_rule_dir`, `direction_final`,
`spectral_peak_hz`, `register`, `social_context`, and six-language interpretation strings.

Register/social labels are heuristics derived from our behavioural typing (social core, deep fast descent,
long ornamented, low-addressivity), not independent measurements from a single WAV. Every sentence carries
a disclaimer: probabilistic acoustic interpretation, not a proven translation.

## 5. Reproducibility commands

```bash
# 1) rebuild log-mel features from DSWP audio + metadata/join.csv
python build_mel_dataset.py --audio-dir /path/to/dswp_audio --labels metadata/join.csv --out mel_dataset.npz
# 2) train the CNN encoder + type probe (uses MPS if available)
python train_cnn_type.py --mel mel_dataset.npz --epochs 20
# 3) fit AST auxiliary probes from the released AST embeddings and metadata
python train_ast_probes.py
# 4) print CV metrics for the frozen AST probes and the frozen CNN probe
python evaluate_cv.py
# 5) run the translator
python whale_translator.py /path/to/clip.wav --json
```

Model files hash/commits: see repository history; original datasets are not redistributed here.

## 6. Codex update (2026-12-21, see docs/CODEX_UPDATE.md)

- Click-detector v3 (phase features): recall 435/599; accepted >0.5 rises 325/382 → 379/436; MSE 0.1825 → 0.1487.
- v4 (15 features + noise augmentation): originals 441/599, mixtures 387/599; accepted 389/449, 338/398.
- Two-regime first pause: <60 ms & 8–10 clicks → 38/39 descent; <60 ms & ≥12 clicks → 44/44 at surface;
  extended rule 998/1300 = 76.8% vs 955/1300.
- Echo depth: 75/104 ≤5 m (86/104 incl. head), 92/104 ≤10 m, median abs error 1.98 m, 90th pct 27.7 m.
- AST audit: length-only 95/108; zeros with old length 85/108; full file 107/108 random vs 99/108 time-block
  ⇒ our AST auxiliary probe metrics (R² .884, acc .989 etc.) are same-session/inflated; not cross-session proof.
- S05 SegmentWhale role-prediction gain explained by a trivial next-number rule (3782/3794); invalid as transfer evidence.
