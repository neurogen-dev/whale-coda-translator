# Whale Coda Translator

**A research prototype that turns one sperm-whale coda recording (WAV) into a structured acoustic interpretation and a six-language text readout.**

> **Исследование продолжается · Research in progress.** This repository is an exploratory tool built on reused public data. It is **not** a proven translation of whale language. The latest independent check by Codex (2026-12-21) is summarised in [docs/CODEX_UPDATE.md](docs/CODEX_UPDATE.md) and supersedes several optimistic earlier model readings.

[Upstream research project](https://github.com/DenisSergeevitch/whales2human) · [Evidence & formulas](docs/EVIDENCE_AND_FORMULAS.md) · [Data sources & credits](docs/SOURCES.md) · [Release v0.1.0](https://github.com/neurogen-dev/whale-coda-translator/releases/tag/v0.1.0)

## What it does

WAV → acoustic features → model probes → structured JSON + natural-language interpretation in:

**Русский · English · Português · Español · العربية · 中文**

The readout contains:
- coda type (e.g. `1+1+3`, `5R1`) with confidence and top-3 alternatives;
- estimated depth and state (`shallow / mid / deep`);
- vowel-like quality (`a / i / mixed`);
- movement direction (`down / level / up`) with confidence;
- behavioural register (social core, deep fast descent, long ornamented, low-addressivity);
- social-context heuristic;
- a short interpretation sentence in the six languages, with a disclaimer.

## Architecture (released model)

```
WAV ──► log-mel 64×124 ──► small CNN encoder (64-d) ──► logistic linear probe ──► coda type
WAV ──► AST (AudioSet, 86M, frozen) ──► 768-d embedding ──► Ridge/logistic probes ──► depth, vowel, direction
WAV duration ──► rule fallback (<0.5 s descent; >1.4 s ascent) ──► direction sanity check
coda type ──► register / social-context heuristic ──► templates in ru/en/pt/es/ar/zh
```

- **Type head**: CNN encoder (`audio_cnn_final.pt`) + linear probe (`cnn_probe.joblib`), 19 frequent coda types (≥5 clips).
- **Auxiliary heads**: AST (`MIT/ast-finetuned-audioset-10-10-0.4593`, downloaded from Hugging Face, not redistributed) + `ast_aux_probes.joblib` (depth Ridge, vowel logistic, direction logistic).
- **Size**: small; runs on CPU or Apple MPS. Models are in this repository; the AST base model is fetched automatically by `transformers`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python whale_translator.py /path/to/clip.wav                 # all six languages
python whale_translator.py clip.wav --lang ru,en             # selected languages
python whale_translator.py clip.wav --json                   # JSON features + texts
```

DSWP clips have 0.5 s padding on both sides; for numeric clip filenames the duration is estimated as `wav_duration − 1.0 s`. For arbitrary audio an active-envelope fallback is used.

### Example (clip 1206; known ATWOOD coda: 1+1+3, shallow, vowel i)

```text
Состояние: мелководье (≈≤10 м); гласноподобный оттенок: i-подобный (мелководный);
движение: ровное движение / неопределённо; тип коды: 1+1+3 (уверенность 67%);
регистр: социальное ядро (контакт/обмен); социальный контекст: вероятно социальное
взаимодействие/контакт. Вероятностная интерпретация по акустике; не доказанный перевод.
```

Full six-language outputs are in [examples.json](examples.json).

## Model evidence — read the caveats

| Component | Metric | Honest status |
|---|---|---|
| Coda type CNN trained from scratch, 19 classes, 1360 clips | StratifiedKFold acc **0.651**, balanced acc **0.235**; GroupKFold by unit acc 0.430, balanced 0.101 | Honest CV (encoder retrained inside each fold). Weak balanced performance. |
| Released type head (CNN encoder + logistic probe) | probe CV acc **0.679**, balanced **0.594** | **Optimistic**: probe CV used frozen embeddings from an encoder trained on all clips. |
| AST linear probe for coda type | acc 0.547, balanced 0.394 | AST encoder frozen; honest CV. Not selected. |
| AST depth probe | log10-depth CV R² **0.884** | 94 ATWOOD clips, one session — **does not establish cross-session generalisation**. |
| AST shallow/deep probe | acc **0.989**, AUC 0.992 (n=92) | Same. |
| AST vowel probe | acc **0.914**, AUC 0.967 (n=93) | Same. |
| AST direction probe | 3-class acc **0.989** (n=94) | Same. |
| First-interval rule (Codex, independent) | held-out tuning **951/1300 = 73.2%** vs 54.7% majority; lead-check on 934 rows **75.5%** | Descriptive; not proof of a word/command. |
| Codex AST audit (2026-12-21) | length-only 95/108; zeros with old length 85/108; full file 107/108 random vs 99/108 time-block | **AST scores are inflated by file length/silence/background**; see below. |

Full formulas, numbers and sources: [docs/EVIDENCE_AND_FORMULAS.md](docs/EVIDENCE_AND_FORMULAS.md).

### Important update by Codex (2026-12-21)

Codex independently retrained and audited the signal models in a separate journal. Key points for this translator:

- **AST audit**: a classifier using only file length got **95/108**; zeros with the old file length got **85/108**; the full recording got 107/108 with random split but 99/108 with time-block split. Our AST depth/vowel/direction probes (trained on one ATWOOD session) almost certainly exploit duration/background/session cues. Treat them as **within-session readouts, not a translation**.
- **Click-detector updates by Codex**: v3 adds phase-coherence features (0.5–2, 2–4, 4–8 kHz): recall 435/599 unchanged, accepted >0.5 rises 325/382 → **379/436** (86.9%), MSE 0.1825 → 0.1487. v4 adds noise/contrast features and noise-augmentation training: **441/599** originals, **387/599** mixtures; accepted 389/449 and 338/398. Default stays v3; v4 via `--robust`.
- **Two-regime first-pause rule**: pause <60 ms with 8–10 clicks → descent 38/39 (median 73.5 m); pause <60 ms with ≥12 clicks → all 44 at surface (0.1–5.91 m, median 3.63 m). Re-defining direction for that long-click regime gives **998/1300 = 76.8%** (vs 955/1300).
- **Echo-based depth estimate without pressure**: using broadband echo delays, NOAA profile and receiver motion: 75/104 within 5 m (86/104 including head position), 92/104 within 10 m, median absolute error 1.98 m; automatic abstention keeps 91/196, 86/91 within 10 m. Not evidence of intentional coding.
- **S05 role-label correction**: the apparent S05 transfer gain (0.7062 → 0.7020 bits) was an artifact: a trivial rule “current number >1 → next number=1” matches 3782/3794 transitions. Do not read individual roles from `SegmentWhale`.

See [docs/CODEX_UPDATE.md](docs/CODEX_UPDATE.md) for the detailed numbers and links.

## Remote training run (2026-12-21, RTX 4090)

- **Host:** `192.168.1.100`, Windows 11 Pro, 64 GB RAM, **NVIDIA RTX 4090 24 GB**, driver 621.47 / CUDA UMD 13.5.
- **Storage:** 512 GB ADATA SX8200PNP NVMe, Linux partition reformatted **NTFS `D:`** (`WhaleData`, 511.7 GB free); the 300 MB EFI partition was left untouched.
- **Environment:** Python 3.10, **torch 2.14.1+cu130** (CUDA 13.0), transformers 5.20.2; venv on `D:\whale-research\venv`.
- **Data:** DSWP/WhAM audio `1503 files, 585 MB`; CESCAB glider clips `3.65 GB` + annotation table; log-mel cache `1382×64×124`.
- **Training:** CNN type encoder, **1,360 clips / 19 classes / 20 epochs** on the 4090; saved `D:\whale-research\models\audio_cnn_final.pt`, `cnn_probe.joblib`, `ast_aux_probes.joblib`.
- **AST probes:** depth log10 R² 0.884 (n=94), vowel acc 0.914 (AUC 0.967, n=93), shallow/deep acc 0.989 (AUC 0.992, n=92), direction acc 0.989/balanced 0.986 (n=94) — same-session ATWOOD, exploratory.
- **Windows note:** console is cp1251; use `chcp 65001` and `PYTHONIOENCODING=utf-8` (or `--json` written as UTF-8) to print Russian/Arabic/Chinese.

## Training / reproducing

The repository includes trainer code and derived metadata, but **no raw audio or primary annotation tables**.

```bash
# 1. Build log-mel features (needs DSWP audio from Hugging Face and metadata/join.csv)
python build_mel_dataset.py --audio-dir /path/to/dswp_audio --labels metadata/join.csv --out mel_dataset.npz

# 2. Train the CNN type encoder + logistic probe (reproduces audio_cnn_final.pt + cnn_probe.joblib)
python train_cnn_type.py --mel mel_dataset.npz --epochs 20

# 3. Fit AST auxiliary probes from the released AST embeddings and metadata
python train_ast_probes.py

# 4. Print cross-validated metrics
python evaluate_cv.py

# 5. Run the translator
python whale_translator.py /path/to/clip.wav --json
```

## Repository map

- `whale_translator.py` — CLI, model loading, feature extraction and six-language templates
- `extract_mel.py` — log-mel feature extractor (32 kHz, 64 mels, 2.0 s window from 0.30 s)
- `build_mel_dataset.py` — build the clip dataset from `join.csv` + DSWP audio
- `train_cnn_type.py` — train the CNN type encoder and logistic probe
- `train_ast_probes.py` — fit depth/vowel/direction probes on AST embeddings
- `evaluate_cv.py` — print CV metrics for the probes
- `audio_cnn_final.pt` — small CNN type encoder (released model)
- `cnn_probe.joblib` — type logistic probe
- `ast_aux_probes.joblib` — AST depth/vowel/direction probes
- `metadata/` — derived tables (`join.csv`, `phon_behav.csv`, `whale_meta.csv`); no raw data
- `embeddings/` — cached AST embeddings (768-d) and CNN embeddings for reproducibility
- `docs/` — sources/credits, evidence & formulas, research report, Codex update
- `examples.json` — example six-language output

## Limitations (must-read)

- **Not a translation.** The model estimates behavioural/phonological correlates of codas; it does not decode a lexicon, grammar, or intent.
- **One coda per input.** Sequence/ABA structure, turn-taking and social context require multiple clips or metadata; the `register/social_context` fields are heuristic mappings from coda type.
- **AST auxiliary probes were fit on 94 ATWOOD clips from one session.** Codex's audit shows duration/silence/background can drive high scores. Expect lower performance on new whales/days.
- **Type classifier** is trained on 19 frequent types; rare/new types are not recognised (check `type_top3` and confidence in JSON).
- **48 kHz towed recordings** have a known alignment/first-interval extraction problem (Codex) and should not be trusted for sound-behaviour claims.
- **No sex comparison** is possible with the current coda datasets (all identified individuals are female); age effects were not significant in small samples.
- Research prototype; no clinical/ecological decisions should rely on it without independent validation.

## Data sources

No audio is redistributed. We use:
- **S01** Dominica dialogues/DominicaCodas (Sharma et al. 2024; CC BY 4.0) — coda types, timings;
- **S07 / DSWP audio** (WhAM, Paradise et al. 2025; CC BY 4.0) — WAV clips;
- **S06** Jacobs et al. 2024 (J. Exp. Biol.; Mendeley v2, CC BY 4.0) — depth/orientation tags;
- **Beguš et al. 2025** Open Mind (DOI 10.1162/OPMI.a.252; data OSF 9t6qu) — vowel spectral labels;
- **Assayag et al. 2026** Bioacoustics (DOI 10.1080/09524622.2026.2684665) — dyadic sequences (for register heuristics);
- **AST** (Gong et al. 2021; `MIT/ast-finetuned-audioset-10-10-0.4593` on Hugging Face, not redistributed).
Full credits, links and terms: [docs/SOURCES.md](docs/SOURCES.md).

## Citation / attribution

If you use this repository, cite the original data teams and also link to this tool. Suggested:

> *Whale Coda Translator* (2026), neurogen-dev and contributors, https://github.com/neurogen-dev/whale-coda-translator . Exploratory reanalysis; data from the original teams credited in `docs/SOURCES.md`.

**Harness: Empatra Studio · Model: DeepSeek V4.1 Flash (1214).**

## Research continues

This is a living prototype. Next steps: honest cross-session validation of AST/aux heads, improved type classification with pretrained audio encoders (BEATs/EAT/WhAM), sequence-level readout (A-B-A motifs, dialogue rhythm), and stronger uncertainty/calibration. See [docs/RESEARCH_REPORT.md](docs/RESEARCH_REPORT.md) for the wider decoding synthesis and open questions.

**Исследование продолжается.**

---
*Code: MIT (see LICENSE). Derived metadata and weights are provided for reproducibility; original whale data retain their own terms and credit.*
