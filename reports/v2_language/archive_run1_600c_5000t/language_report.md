# NeuroGenesis V2 — Acoustic Language Cortex Experiments (10 Personas)

## 1. Architecture & Anti-Cheating Guarantees
- **9th Brain Region (`AcousticLanguageCortex`)** added onto the `v2-exp` champion genome (`s4_g00081_i042`):
  - **A1 Primary Auditory Spiking Cortex** (`72` AdEx neurons, tonotopic sustained/onset/offset receptive fields + lateral spectral-contrast normalization)
  - **STG Self-Organizing Lexical Cortex** (`320` sparse k-WTA spiking assemblies, `k=4`, intrinsic homeostatic thresholds + Slow Semantic metaplastic consolidation)
  - **Predictive Sequence Cortex** (local delta transition synapses generating `NE` acoustic surprise)
  - **Vocal Motor Spiking Cortex + DIVA Loop** (`64` spiking motor neurons driving a continuous 40-D multi-gesture vocal tract; learns strictly from self-hearing babble + intrinsic auditory resonance `DA` + scalar caregiver warmth)
- **Zero tokenization, zero backpropagation, zero letter/word labels or motor targets inside the brain.**
- **10 Realistic Human Speaker Personas** (7 training + 3 disjoint unseen visitors: `marcus_bass_unseen`, `chloe_soprano_unseen`, `liam_casual_unseen`) with distinct vocal-tract formant scaling (`0.87x..1.14x`), pitch (`F0`), tempo (`0.82x..1.28x`), spectral tilt, breathiness, coarticulation, prosody contour, and per-utterance jitter.

## 2. Experiment 1 — Acoustic Alphabet Learning & Next-Letter Prediction
- **Scale**: `600` alphabet cycles (`14,672` spoken letters heard) in `65.06s`.
- **Self-Organized Representation**: `22/26` unique lead STG assemblies (`73` consolidated neurons).

| Evaluation Condition | Top-1 Next-Letter Acc | Top-3 Next-Letter Acc |
|---|---:|---:|
| **7 Training Personas (Seen Voices)** | **60.2%** | **77.1%** |
| **3 Unseen Visitor Personas (Held-Out Voices)** | **56.0%** | **73.0%** |
| Shuffled-Order Control (Unseen Voices) | 2.7% | 12.7% |
| No-Plasticity Control (Unseen Voices) | 0.0% | 0.0% |
| Random Chance | 3.8% | 11.5% |

### Autonomous 5-Step Mental Recitation (Unseen Voices, Given 1 Spoken Letter)
- Given **`A`** (marcus_bass_unseen): expected `B -> C -> D -> E -> F` | brain predicted **`W -> C -> E -> A -> D`** (1/5)
- Given **`F`** (chloe_soprano_unseen): expected `G -> H -> I -> J -> K` | brain predicted **`Z -> H -> Y -> Z -> E`** (1/5)
- Given **`H`** (liam_casual_unseen): expected `I -> J -> K -> L -> M` | brain predicted **`Y -> G -> D -> M -> N`** (0/5)
- Given **`M`** (marcus_bass_unseen): expected `N -> O -> P -> Q -> R` | brain predicted **`N -> O -> P -> W -> X`** (3/5)
- Given **`O`** (chloe_soprano_unseen): expected `P -> Q -> R -> S -> T` | brain predicted **`V -> W -> X -> Y -> Z`** (0/5)
- Given **`U`** (liam_casual_unseen): expected `V -> W -> X -> Y -> Z` | brain predicted **`W -> X -> Y -> Z -> E`** (0/5)

![Exp 1 Learning Curves](figures/fig1_exp1_alphabet_learning.png)
![Exp 1 Confusion Matrix](figures/fig2_exp1_alphabet_matrix.png)

## 3. Experiment 2 — Talking to It Like a Human Baby (Emergent Speech)
- **Scale**: `5,000` caregiver-infant turns (`11,264` total vocalizations) across 12 words & 7 caregiver personas in `247.05s`.

| Condition | Prompted Sim (Unseen Voices) | Prompted Proto-Word Rate | Exact Word Match | Spontaneous Quiet Sim | Spontaneous Proto-Word Rate |
|---|---:|---:|---:|---:|---:|
| **Talked-To Baby (Interactive Social DA)** | **0.492** | **0.0%** | **0.0%** | **0.494** | **18.8%** |
| Intrinsic-Only Baby (Listen + Self-Hearing, Zero Parent Reward) | 0.371 | 0.0% | 0.0% | 0.360 | 0.0% |
| Unexposed Babble-Only Control (Never Heard Speech) | 0.361 | 0.0% | 0.0% | 0.337 | 0.0% |

### Verbatim Final Vocal Replies to Unseen Personas (External Interpretation Layer)
| Caregiver Word (Unseen Voice) | Brain Vocalization | Decoded Phonemes | Babble Stage | Closest Word | DTW Sim |
|---|---|---|---|---|---:|
| `mama` (marcus_bass_unseen) | **`"bluhlbuh"`** | `B L AH L B AH` | variegated_babble | `baba` | 0.525 |
| `dada` (chloe_soprano_unseen) | **`"vuhvuh"`** | `V AH V AH` | variegated_babble | `dada` | 0.512 |
| `baba` (liam_casual_unseen) | **`"ruh"`** | `R AH` | canonical_babble | `baba` | 0.512 |
| `hi` (marcus_bass_unseen) | **`"huhvjdv"`** | `HH AH V JH D V` | variegated_babble | `hot` | 0.452 |
| `no` (chloe_soprano_unseen) | **`"ndl"`** | `N D L` | marginal_babble | `no` | 0.557 |
| `yes` (liam_casual_unseen) | **`"gdehvthsh"`** | `G D EH V TH SH` | variegated_babble | `yes` | 0.522 |
| `bye` (marcus_bass_unseen) | **`"mluhdg"`** | `M L AH D G` | variegated_babble | `bye` | 0.455 |
| `hot` (chloe_soprano_unseen) | **`"thhuhahuhthh"`** | `TH HH AH AA AH TH HH` | variegated_babble | `hot` | 0.476 |
| `cool` (liam_casual_unseen) | **`"tthlmb"`** | `T TH L M B` | marginal_babble | `cool` | 0.481 |
| `up` (marcus_bass_unseen) | **`"vuhvuh"`** | `V AH V AH` | variegated_babble | `dada` | 0.422 |
| `more` (chloe_soprano_unseen) | **`"mluhv"`** | `M L AH V` | variegated_babble | `more` | 0.486 |
| `good` (liam_casual_unseen) | **`"dvd"`** | `D V D` | marginal_babble | `good` | 0.507 |

### Spontaneous Quiet-Time Utterances (Zero Prompt!)
- **`"uhvhv"`** (`AH V HH V`) — stage=`marginal_babble`, closest=`up` (sim=0.462)
- **`"thl"`** (`TH L`) — stage=`proto_word`, closest=`cool` (sim=0.564)
- **`"uhh"`** (`AH HH`) — stage=`proto_word`, closest=`up` (sim=0.560)
- **`"vuhv"`** (`V AH V`) — stage=`variegated_babble`, closest=`baba` (sim=0.506)
- **`"lvuh"`** (`L V AH`) — stage=`variegated_babble`, closest=`baba` (sim=0.507)
- **`"huhahuhdjdv"`** (`HH AH AA AH D JH D V`) — stage=`variegated_babble`, closest=`hot` (sim=0.460)
- **`"thvl"`** (`TH V L`) — stage=`marginal_babble`, closest=`cool` (sim=0.549)
- **`"dvd"`** (`D V D`) — stage=`marginal_babble`, closest=`good` (sim=0.499)

### Continual Learning Check (Alphabet Retention After 5,000 Baby-Talk Turns)
- Unseen-3 Alphabet Next-Letter Accuracy after Exp 2: **Top-1 = `32.0%`**, **Top-3 = `44.7%`** (vs `56.0%` / `73.0%` right after Exp 1).

![Exp 2 Developmental Trajectory](figures/fig3_exp2_baby_development.png)
![Exp 2 Emergent Words](figures/fig4_exp2_emergent_words.png)

## 4. Interactive Harness & Playable Audio
- **Talk to the trained organism directly**:
  ```bash
  .venv/bin/python -m ng.v2.language_harness --checkpoint checkpoints/language/exp2_baby_talk_brain.npz
  ```
- **Playable 16 kHz WAV recordings**:
  - `reports/v2_language/audio/exp1_10_personas_letter_A.wav`
  - `reports/v2_language/audio/exp2_early_babble.wav`
  - `reports/v2_language/audio/exp2_mid_babble.wav`
  - `reports/v2_language/audio/exp2_late_conversation.wav`
  - `reports/v2_language/audio/exp2_spontaneous_speech.wav`
