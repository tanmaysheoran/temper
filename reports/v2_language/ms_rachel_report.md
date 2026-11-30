# Experiment 3 — 60-Minute Real-Audio Immersion (Ms. Rachel)

- **Source**: `files/vidssave.com Baby Learning With Ms Rachel - First Words, Songs and Nursery Rhymes for Babies - Toddler Videos 48kbps.mp4` (`60.34` min, decoded to 16 kHz mono PCM via GStreamer).
- **Immersion Scale**: `2,090` real spoken utterances + `3,006` intrinsic vocal responses during natural pauses (`104.8s` wall-clock).
- **Zero transcripts, zero ASR, zero parent-warmth oracle**: both Ms. Rachel's real voice and the brain's own vocal tract pass through the exact same calibrated 24-band FFT Mel Cochlea.

## Before vs After 60 Minutes of Ms. Rachel
| Metric | Before (Run 2 Brain) | After 60m Ms. Rachel | Unexposed Control (After) |
|---|---:|---:|---:|
| Held-Out Real Ms. Rachel Familiarity | 0.147 | **0.727** | 0.147 |
| Held-Out Real Ms. Rachel Surprise (NE) | 1.277 | **0.717** | 1.275 |
| Real-Voice Intrinsic Self-Match | 0.647 | **0.431** | 0.660 |
| Real-to-Real Acoustic DTW Sim | 0.125 | **0.130** | 0.125 |
| Consolidated STG Units (of 320) | 140 | **276** (+136) | 140 |
| Run 2 12-Word Prompted DTW Retention | 0.487 | **0.508** | — |
| Run 2 Spontaneous Speech DTW Retention | 0.528 | **0.385** | — |
| Exp 1 Alphabet Retention (Unseen 3) | 44.0% / 60.0% | **47.3% / 60.7%** | — |

## Verbatim Vocal Replies to Held-Out Real Ms. Rachel Clips (After 60m)
| Timestamp | Familiarity | Brain Vocal Reply | Phonemes | Stage | Self-Match | Real DTW |
|---:|---:|---|---|---|---:|---:|
| 3434.6s | 0.707 | **`"thuhawuhpbuh"`** | `TH AH AO UH P B UH` | variegated_babble | 0.592 | 0.130 |
| 3436.7s | 0.725 | **`"hehh"`** | `HH EH HH` | variegated_babble | 0.400 | 0.113 |
| 3438.9s | 0.682 | **`"thuhduh"`** | `TH AH D AH` | variegated_babble | 0.498 | 0.132 |
| 3441.5s | 0.620 | **`"lbv"`** | `L B V` | marginal_babble | 0.615 | 0.288 |
| 3442.1s | 0.649 | **`"luhv"`** | `L AH V` | variegated_babble | 0.503 | 0.128 |
| 3444.7s | 0.659 | **`"uhduhr"`** | `AH D AH R` | variegated_babble | 0.372 | 0.131 |
| 3446.2s | 0.587 | **`"thuhuhtheh"`** | `TH AH UH TH EH` | variegated_babble | 0.502 | 0.142 |
| 3448.4s | 0.862 | **`"uhduh"`** | `AH D AH` | variegated_babble | 0.659 | 0.155 |

## Spontaneous Quiet-Time Speech (Before vs After Ms. Rachel)
- **Before**: `"mluhln"` (more 0.55), `"luhluh"` (mama 0.57), `"vuhv"` (hot 0.39), `"luhluh"` (mama 0.58), `"luhlmluh"` (mama 0.55), `"mnuhahuhmuh"` (mama 0.60)
- **After**: `"ldihdbn"` (good 0.38), `"uhduh"` (dada 0.41), `"thuhm"` (cool 0.39), `"nuhnmnuh"` (mama 0.54), `"ldihdbn"` (good 0.39), `"b"` (up 0.32)

![Exp 3 Ms Rachel Immersion](figures/fig5_exp3_ms_rachel.png)
