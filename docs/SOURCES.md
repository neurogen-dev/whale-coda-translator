# Sources, credits and licences

We do not redistribute raw audio or primary annotation tables. The model was trained from public
research data; please obtain these from the original stewards and follow their terms.

- **S01 — Dominica dialogues / DominicaCodas** — Pratyusha Sharma, Shane Gero, Roger Payne, David F. Gruber,
  Daniela Rus, Antonio Torralba, Jacob Andreas (2024), *Contextual and combinatorial structure in sperm whale
  vocalisations*, Nature Communications, https://doi.org/10.1038/s41467-024-47221-8 ;
  repository https://github.com/Project-CETI/sw-combinatoriality (code/data; paper CC BY 4.0).
  We use `DominicaCodas.csv` coda types and `sperm-whale-dialogues.csv` timings for context analyses.
- **S02 — WhAM / DSWP audio** — Orr Paradise, Pranav Muralikrishnan, Liangyuan Chen, Hugo Flores García,
  Bryan Pardo, Roee Diamant, David F. Gruber, Shane Gero, Shafi Goldwasser (2025), *WhAM: Towards A Translative
  Model of Sperm Whale Vocalization*, arXiv:2512.02206 / NeurIPS 2025; dataset https://huggingface.co/datasets/orrp/DSWP
  (CC BY 4.0), collected by the Dominica Sperm Whale Project. We use audio clips and the public clip→coda mapping.
- **S06 — depth and posture** — Ellen Jacobs, Shane Gero, Chloe Malinka, Pernille Tønnesen, Kristian Beedholm,
  Stacy DeRuiter, Peter Teglberg Madsen (2024), *The active space of sperm whale codas*, J. Exp. Biol.,
  https://doi.org/10.1242/jeb.246442 ; Mendeley Data v2 https://doi.org/10.17632/msvscjgtfp.2 (CC BY 4.0).
  We use 10 Hz pressure/orientation tags for depth/speed labels.
- **Phonology (Beguš et al. 2025)** — Gašper Beguš, Ronald L. Sprouse, Andrej Leban, Miles Silva, Shane Gero,
  *Vowel- and Diphthong-Like Spectral Patterns in Sperm Whale Codas*, Open Mind (2025),
  https://doi.org/10.1162/OPMI.a.252 ; data OSF https://osf.io/9t6qu .
  We use coda-level human vowel labels (`handv`) and spectral peak features for depth/vowel probes.
- **Assayag et al. 2026** — Maor Assayag, Shane Gero, Orr Paradise, Roee Diamant, *Exploring statistical
  relations between coda sequences of Dominica sperm whale pairs*, Bioacoustics 35(4):472–500 (2026),
  https://doi.org/10.1080/09524622.2026.2684665 ; repository
  https://github.com/MaorAssayag/coda-sequences-relations-and-prediction . We use the dyadic sequence table for
  the register/social-context heuristics and broader decoding analyses.
- **AST** — Yuan Gong, Yu-An Chung, James Glass (2021), *AST: Audio Spectrogram Transformer*, arXiv:2104.01778;
  pretrained weights `MIT/ast-finetuned-audioset-10-10-0.4593` on Hugging Face
  https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593 (used frozen, not redistributed here).
- **S05 birth encounter** — Aluma et al. (2025/2026) Scientific Reports, https://doi.org/10.1038/s41598-025-27438-3 ;
  Haifa annotation workbook / event timeline (Supplementary MOESM1/MOESM9). Used for event-context analyses in the research report.
- **Other public corpora** used in the broader synthesis (not required by the translator):
  Bermant et al. 2019 ETP codas (Scientific Reports; MOESM3), whale-coda-dynamics rq3 data,
  Project CETI sw-combinatoriality, S01/S02/S03. See `docs/EVIDENCE_AND_FORMULAS.md`.

Code and model weights in this repository are released under MIT (see `LICENSE`). Derived metadata
(`metadata/*.csv`, `embeddings/*.npy`) are provided for reproducibility; original data retain their own terms.
