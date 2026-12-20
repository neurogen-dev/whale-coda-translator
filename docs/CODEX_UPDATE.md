# Codex update — 2026-12-21 (independent retraining, audit and new models)

Codex maintains an independent journal (`INDEPENDENT.md`, currently ~4,500 lines) that reads the shared
tables without editing them. The following are the current results that directly affect this repository.
All are exploratory; most data were reused for several questions.

## 1. Click-detector neural networks (fine-tuned / retrained)

- **Version 3** adds three phase-coherence features (0.5–2, 2–4, 4–8 kHz) to the 7 existing candidate features.
  With forced choice recall is unchanged at **435/599**; accepted (>0.5 weight) rises from 325/382 to
  **379/436 (86.9%)**; best-candidate weighted MSE falls 0.1825 → **0.1487**.
- **Version 4** adds 5 noise/contrast features (15 total), three small networks (16, 8 hidden units) and
  noise-augmented training on mixtures with real 2018 recordings (+6/0/−6 dB).
  - originals **441/599**; accepted **389/449**
  - mixtures **387/599**; accepted **338/398**
  - default remains v3; v4 is available via `wav --robust`.
- Robustness: at 0 dB mixtures v4+aug improved 125→136/200; at −6 dB 106→112/198; at +6 dB lost one (139 vs 140/201).
  No recalibration of weights as confidence is claimed.

## 2. First inter-click interval — two regimes (refines the 73% rule)

| Condition | Observation | Days | Whales |
|---|---|---|---:|
| first pause 80–100 ms | 141 descents / 151; median depth 140 m | 9 | 11 |
| first pause <60 ms, 8–10 clicks | 38 descents / 39; median 73.5 m | 8 | 8 |
| first pause <60 ms, ≥12 clicks | all 44 at surface (0.1–5.91 m; median 3.63 m) | 4 | 4 |

Outside ATWOOD the three conditions give 111/120, 34/35 and 11/11. Re-defining direction for the long-click
regime (<60 ms and ≥12 clicks → “low vertical speed”) raises held-out accuracy to **998/1300 = 76.8%**
(mean class recall 71.5%) vs 955/1300 for the single-pause rule. A prompt-prefix acoustic rule using the first
0.5 s + 0.25 s later gives 104/108 correct on 108 ATWOOD clips (4 errors at the end of one ascent),
but it was tuned and tested on the same session → same-session CV only.

## 3. Echo-based depth estimate (no pressure sensor in the model)

From broadband echo delays (35–400 ms after each click), dynamic-programming trajectory and NOAA sound-speed
profile: **75/104** within 5 m (86/104 including head-position correction), **92/104** within 10 m, median
absolute error **1.98 m** (90th percentile 27.7 m). Own codas 49/50 within 10 m; foreign codas 43/54.
Automatic abstention (requires ≥3 codas in ±12 s, median excess ≥8 dB, recovered speed ≥0.8 m/s) keeps 91/196,
86/91 within 10 m. Without abstention outside the validation depth range median error is 153.5 m.
→ acoustic path/echo is a distinct source of predictable context, not proof of intentional coding.

## 4. AST audit — critical for our translator's auxiliary probes

Codex repeated AST feature extraction and linear-probe direction classification on 108 ATWOOD clips
(three classes: descent / low vertical speed / ascent), using the verified AST weights. Results:

| Input | Random 5-fold, /108 | Time-block split, /108 | 14 new clips |
|---|---:|---:|---:|
| only file length, no AST | 95 | 88 | 11 |
| zeros with old file length | 85 | 85 | 11 |
| first 450 ms before coda | 92 | 68 | 9 |
| last 450 ms of file | 101 | 89 | 14 |
| 28 ms Hann window around first click | 100 | 89 | 10 |
| whole recording | 107 | 99 | 12 |

**Even silence with the old file length gives 85/108 correct.** The full recording's 107/108 cannot be
interpreted as translation quality; duration, padding, background and tail echo leak the session/state.
Our AST probes (depth log10 R²=.884; shallow/deep .989; vowel .914; direction .989 on 94 ATWOOD clips) are
therefore **within-session, inflated by duration/background/session cues** and not validated across
whales/days. Do not treat them as cross-session decoders. The duration-based rule fallback in the translator
remains valid only within the regimes documented by Codex.

## 5. Other new findings affecting interpretation

- **Joint dive starts (section 17)**: after role-aware matching and shift controls, descents show
  53 coincidences within 250 ms vs 19.8 expected (8/8 days); low vertical speed 117 vs 54.5 (7/7 days);
  ascent 14 vs 10.2 (2/3 days). With body-motion-phase control the effect weakens (paired p=.029; single-tag p=.087):
  temporal coordination is real, but an arbitrary shared rhythm / command is not established.
- **S05 `SegmentWhale` correction**: in 3782/3794 non-overlapping transitions the next local number is 1;
  a trivial rule “current >1 → next=1” matches 3782/3794. The earlier S05 role-prediction loss
  0.7062 → 0.7020 bits was therefore an artifact; individual roles cannot be read from this field.
- **48 kHz towed audio**: time shift/scaling did not restore alignment (mean rank .501 at 48 kHz vs .909 at 44.1 kHz);
  excluded from sound-behaviour arguments.
- **Echo evidence (section 14)**: first-click echo tests: own codas 49/50 positive (median +15.94 dB) plus
  29/29 additional own codas; reverse-time control 18/47 and 20/54. Other-whale codas also show +14.49 dB
  (47/55), compatible with echoes from nearby/deeper sources.
- **32.5 Hz array periodic artifact (section 22)**: 250/255 very fast windows line up with multiples of
  30.769 ms; treated as a recorder/array warning, not yet a whale signal.
- **Leakage/overlap (sections 23–24)**: 13 of 20 additional WAVs share raw samples with training WAVs;
  one detector failure was caused by a click from another whale (predicted 154 ms vs annotated 374.3 ms).

## Links

- Independent journal: `INDEPENDENT.md` in the research workspace (Codex, 2026-12-21; sections 1–24).
- Upstream data/credit ledger: https://github.com/DenisSergeevitch/whales2human/blob/main/SOURCES.md
- AST model: https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593
