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
- **Scale**: `2000` alphabet cycles (`49,085` spoken letters heard) in `172.87s`.
- **Self-Organized Representation**: `21/26` unique lead STG assemblies (`87` consolidated neurons).

| Evaluation Condition | Top-1 Next-Letter Acc | Top-3 Next-Letter Acc |
|---|---:|---:|
| **7 Training Personas (Seen Voices)** | **62.5%** | **76.4%** |
| **3 Unseen Visitor Personas (Held-Out Voices)** | **53.3%** | **72.7%** |
| Shuffled-Order Control (Unseen Voices) | 3.3% | 13.3% |
| No-Plasticity Control (Unseen Voices) | 0.0% | 0.0% |
| Random Chance | 3.8% | 11.5% |

### Autonomous 5-Step Mental Recitation (Unseen Voices, Given 1 Spoken Letter)
- Given **`A`** (marcus_bass_unseen): expected `B -> C -> D -> E -> F` | brain predicted **`W -> T -> D -> H -> G`** (1/5)
- Given **`F`** (chloe_soprano_unseen): expected `G -> H -> I -> J -> K` | brain predicted **`G -> H -> B -> Z -> E`** (2/5)
- Given **`H`** (liam_casual_unseen): expected `I -> J -> K -> L -> M` | brain predicted **`B -> D -> U -> V -> Q`** (0/5)
- Given **`M`** (marcus_bass_unseen): expected `N -> O -> P -> Q -> R` | brain predicted **`N -> O -> P -> Q -> F`** (4/5)
- Given **`O`** (chloe_soprano_unseen): expected `P -> Q -> R -> S -> T` | brain predicted **`P -> Q -> R -> S -> Y`** (4/5)
- Given **`U`** (liam_casual_unseen): expected `V -> W -> X -> Y -> Z` | brain predicted **`R -> X -> B -> D -> U`** (0/5)

![Exp 1 Learning Curves](figures/fig1_exp1_alphabet_learning.png)
![Exp 1 Confusion Matrix](figures/fig2_exp1_alphabet_matrix.png)

## 3. Experiment 2 — Talking to It Like a Human Baby (Emergent Speech)
- **Scale**: `20,000` caregiver-infant turns (`44,320` total vocalizations) across 12 words & 7 caregiver personas in `628.23s`.

| Condition | Prompted Sim (Unseen Voices) | Prompted Proto-Word Rate | Exact Word Match | Spontaneous Quiet Sim | Spontaneous Proto-Word Rate |
|---|---:|---:|---:|---:|---:|
| **Talked-To Baby (Interactive Social DA)** | **0.515** | **16.7%** | **8.3%** | **0.530** | **37.5%** |
| Intrinsic-Only Baby (Listen + Self-Hearing, Zero Parent Reward) | 0.407 | 0.0% | 0.0% | 0.396 | 0.0% |
| Unexposed Babble-Only Control (Never Heard Speech) | 0.363 | 0.0% | 0.0% | 0.346 | 0.0% |

### Verbatim Final Vocal Replies to Unseen Personas (External Interpretation Layer)
| Caregiver Word (Unseen Voice) | Brain Vocalization | Decoded Phonemes | Babble Stage | Closest Word | DTW Sim |
|---|---|---|---|---|---:|
| `mama` (marcus_bass_unseen) | **`"mluhluh"`** | `M L AH L AH` | variegated_babble | `mama` | 0.543 |
| `dada` (chloe_soprano_unseen) | **`"jvuhvuh"`** | `JH V AH V AH` | variegated_babble | `dada` | 0.551 |
| `baba` (liam_casual_unseen) | **`"luhlmluh"`** | `L AH L M L AH` | proto_word | `mama` | 0.589 |
| `hi` (marcus_bass_unseen) | **`"vuhv"`** | `V AH V` | variegated_babble | `hot` | 0.397 |
| `no` (chloe_soprano_unseen) | **`"nl"`** | `N L` | proto_word | `no` | 0.628 |
| `yes` (liam_casual_unseen) | **`"dehdth"`** | `D EH D TH` | variegated_babble | `yes` | 0.520 |
| `bye` (marcus_bass_unseen) | **`"vd"`** | `V D` | marginal_babble | `bye` | 0.443 |
| `hot` (chloe_soprano_unseen) | **`"huhhthv"`** | `HH AH HH TH V` | variegated_babble | `hot` | 0.452 |
| `cool` (liam_casual_unseen) | **`"thvl"`** | `TH V L` | marginal_babble | `cool` | 0.546 |
| `up` (marcus_bass_unseen) | **`"v"`** | `V` | marginal_babble | `up` | 0.427 |
| `more` (chloe_soprano_unseen) | **`"mluhln"`** | `M L AH L N` | variegated_babble | `more` | 0.552 |
| `good` (liam_casual_unseen) | **`"dld"`** | `D L D` | marginal_babble | `good` | 0.535 |

### Spontaneous Quiet-Time Utterances (Zero Prompt!)
- **`"vuhvuh"`** (`V AH V AH`) — stage=`proto_word`, closest=`dada` (sim=0.572)
- **`"muhln"`** (`M AH L N`) — stage=`variegated_babble`, closest=`more` (sim=0.508)
- **`"muhnmuh"`** (`M AH N M AH`) — stage=`proto_word`, closest=`mama` (sim=0.605)
- **`"vd"`** (`V D`) — stage=`marginal_babble`, closest=`bye` (sim=0.442)
- **`"dld"`** (`D L D`) — stage=`marginal_babble`, closest=`good` (sim=0.525)
- **`"huhhthv"`** (`HH AH HH TH V`) — stage=`variegated_babble`, closest=`hot` (sim=0.456)
- **`"dehth"`** (`D EH TH`) — stage=`variegated_babble`, closest=`yes` (sim=0.527)
- **`"vuhvuh"`** (`V AH V AH`) — stage=`variegated_babble`, closest=`dada` (sim=0.551)

### Continual Learning Check (Alphabet Retention After 20,000 Baby-Talk Turns)
- Unseen-3 Alphabet Next-Letter Accuracy after Exp 2: **Top-1 = `46.0%`**, **Top-3 = `61.3%`** (vs `53.3%` / `72.7%` right after Exp 1).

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
