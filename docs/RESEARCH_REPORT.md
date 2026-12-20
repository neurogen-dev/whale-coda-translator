# Research report — decoded layers and open questions (2026-12-21)

> **Исследование продолжается / Research continues.** This is a synthesis of exploratory analyses on public
> sperm-whale coda data. It is not a linguistic translation; causal claims require new experiments.

## The key: acoustic resonance is a depth/state gauge

- Human-labelled vowel `a` vs `i` and the spectral peak `f1pk` track depth. Median depth: a = **71.7 m**, i = **6.95 m**;
  `MI(vowel; shallow/deep)=0.242 bits`. Within ATWOOD depth alone predicts vowel with acc **0.958** (AUC 0.979).
- Spearman(f1pk, depth) = **0.808** (n=904). Fit: `f1pk ≈ 3829 + 1108·ln(P_atm)`, R² = **0.604**.
  Raw-audio check on 94 ATWOOD clips: corr(peak, depth) = **0.597** (independent of hand labels).
- Reading: pressure/air-sac volume changes the resonance. Whether the signal is intentionally a “depth word”
  is unresolved; as a state channel it is reliable.

## Second key: tempo/duration encodes movement

- Spearman(duration, speed) = **−0.653**; tempo vs speed = −0.592.
- Descending vs ascending from duration alone (GroupKFold by whale): AUC **0.892 / 0.947 / 0.961**
  for |speed| >0.2 / 0.3 / 0.5 m/s.
- Single-coda 4-state dive-cycle decoder from acoustics: acc **0.646**, balanced **0.615** (majority 0.301).
- Codex first-interval rule: <230 ms → descent; 230–450 ms → slow/level; >450 ms → ascent;
  951/1300 = **73.2%** after held-out threshold tuning vs majority 54.7%; lead verification 75.5% on 934 rows.
- Two-regime refinement (Codex): pause <60 ms + ≥12 clicks → all 44 at surface; extended rule 998/1300 = **76.8%**.

## Social/context layers

- **Clan/unit dialect**: rhythm features → clan acc **0.773** (balanced 0.708; majority .258) on rq3;
  MI(clan; coda type)=**2.016 bits**; ETP acc 0.864 (balanced .809), MI .775 bits. Unit MI .798 bits.
- **Social context**: short (≤4-click) codas are association-heavy (logistic coef +1.077 after depth/whale);
  1+1+3/4R2 more likely in exchanges; 5R1/8R/9i more solo; response/addressivity values are type-specific
  beyond depth/duration/tag (type effect p=9e−8).
- **Listener response**: after a fast partner coda (<0.5 s), the focal whale accelerates downward
  +0.105 m/s (permutation p=.002); type-specific effects survive duration control (F=6.62, p=6e−11).
  Caveat: shared dive phase/own motion not fully excluded.
- **Role in dialogue**: initiators use more fast codas; responders use 1+1+3; acoustic-only role classifier AUC .758.
- **Turn-taking**: consecutive response latencies anti-correlate (Spearman −.301; ABAB subset −.384;
  partial after duration/tag −.420). Replicated in S01 dialogues (−.311/−.384).
- **Prosody matching**: residual ICI-slope correlations between adjacent different whales +.139 vs null .005.

## Structure

- Persistence dominates: next type mostly repeats previous (Assayag .821; ETP repeat-last .499) and order≥2
  backoff does not improve overall accuracy.
- **A–B–A return motif** beyond Markov-1: P(a=c | a≠b,b≠c)=.520 (Assayag per whale) vs surrogate .293;
  ETP .301 vs .121; survives depth control (.513). Inserted B tends to have more clicks (70% vs 46%, p=.0009)
  and rhythmically related prefix. ABA is not a clear phrase boundary (response .364 vs .396).
- **Kin/vertical transmission**: all three known mother–daughter pairs are among the most similar repertoires
  (JS distance 2–15th percentile).

## What is not decoded

- No lexicon, no overall grammar ≥2, no proof that a listener uses a coda as a command.
- Sex differences cannot be tested: all identified whales in the coda datasets are female.
- Age effects not significant (n=7–12, coarse birth-year bounds).
- Amplitude/binaural metadata mostly recording-rig; 48 kHz towed files have alignment issues.
- The translator's register/social labels are heuristics from coda type, not direct measurements.
- **Codex's 2026-12-21 AST audit**: file length/silence alone yields 85–95/108 correct; the AST auxiliary
  probe scores in our model are within-session and inflated by duration/background/session cues.

## Open questions / next tests

1. Independent encounters / new days for resonance→depth and duration→direction; cross-whale and cross-clan tests.
2. Listeners with independent tracks: does a coda change the recipient's future trajectory beyond own prior motion?
3. Sequence-level readout: A–B–A motifs, turn-taking rhythm, social context; combine with pretrained audio encoders
   (BEATs/EAT/WhAM) and honest group/time splits.
4. Causal tests/playback; separate air-sac physics from active signalling.
5. Cross-population dialect and possible maternal transmission.

## Credits

Original data teams are credited in `docs/SOURCES.md`. This synthesis is an independent reanalysis and does not
imply endorsement by the original authors. Codex's independent journal supplied the first-interval law,
click-detector updates, echo analysis, AST audit and corrections.
