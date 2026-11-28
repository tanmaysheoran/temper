"""Continuous articulatory acoustic synthesizer, 24-band cochleagram, and WAV renderer.

Zero tokenization: language enters the organism strictly as continuous time-varying
24-band cochleagram frames derived from physical articulatory/formant acoustics
(voicing, pitch F0, formants F1/F2/F3, frication, nasality, amplitude energy),
with realistic speaker pitch, vocal-tract formant scaling, tempo jitter, and noise.

Also provides a continuous vocal-tract renderer so the organism's vocal motor cortex
can babble and hear its own produced acoustics through the exact same cochlea, and
export real playable 16 kHz WAV audio files via Python's stdlib ``wave`` module.
"""
from __future__ import annotations

import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

COCHLEA_BANDS = 24
ARTIC_DIM = 8  # [voicing, f0, f1, f2, f3, frication, nasality, energy]

# Mel-spaced auditory filterbank center frequencies spanning 120 Hz -> 6400 Hz
def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=float) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=float) / 2595.0) - 1.0)


COCHLEA_CENTERS_MEL = np.linspace(float(_hz_to_mel(120.0)), float(_hz_to_mel(6400.0)), COCHLEA_BANDS)
COCHLEA_CENTERS_HZ = _mel_to_hz(COCHLEA_CENTERS_MEL)
COCHLEA_BAND_WIDTH_MEL = float((COCHLEA_CENTERS_MEL[-1] - COCHLEA_CENTERS_MEL[0]) / (COCHLEA_BANDS - 1)) * 1.15

# Normalization ranges for continuous articulatory parameters
F0_RANGE = (110.0, 320.0)
F1_RANGE = (240.0, 920.0)
F2_RANGE = (650.0, 2650.0)
F3_RANGE = (1700.0, 3450.0)


def _norm(val: float, lo: float, hi: float) -> float:
    return float(np.clip((val - lo) / max(1e-9, hi - lo), 0.0, 1.0))


def _denorm(val: np.ndarray | float, lo: float, hi: float) -> np.ndarray:
    return lo + np.clip(np.asarray(val, dtype=float), 0.0, 1.0) * (hi - lo)


# Articulatory targets for English phonemes (formants in Hz, converted to normalized 8-D vectors):
# Each entry: (voicing, f0_bias, f1_hz, f2_hz, f3_hz, frication, nasality, energy, duration_frames, fric_center_hz)
# Note: fric_center_hz is implicit in f3_hz for high-frequency sibilants vs low/diffuse fricatives so the
# 8-D articulatory space alone carries full acoustic distinguishability!
_RAW_PHONEME_SPECS: dict[str, tuple[float, float, float, float, float, float, float, float, int]] = {
    # Silence / pause
    "SIL": (0.00, 0.40, 450.0, 1400.0, 2500.0, 0.00, 0.00, 0.00, 2),
    # Monophthong vowels (distinct F1/F2/F3 acoustic landmarks)
    "IY":  (0.98, 0.55, 280.0, 2380.0, 3050.0, 0.02, 0.02, 0.92, 4),  # beet / ee
    "IH":  (0.96, 0.52, 400.0, 2000.0, 2650.0, 0.02, 0.02, 0.88, 3),  # bit
    "EH":  (0.96, 0.50, 560.0, 1850.0, 2550.0, 0.02, 0.02, 0.90, 3),  # bet
    "AE":  (0.96, 0.48, 720.0, 1750.0, 2450.0, 0.02, 0.03, 0.92, 4),  # bat
    "AA":  (0.98, 0.46, 820.0, 1150.0, 2450.0, 0.01, 0.02, 0.95, 4),  # father / ah
    "AO":  (0.96, 0.45, 600.0,  880.0, 2400.0, 0.01, 0.02, 0.92, 4),  # bought / aw
    "UH":  (0.95, 0.48, 450.0, 1080.0, 2350.0, 0.02, 0.02, 0.86, 3),  # book
    "UW":  (0.97, 0.52, 310.0,  820.0, 2250.0, 0.02, 0.03, 0.90, 4),  # boot / oo
    "AH":  (0.94, 0.48, 630.0, 1320.0, 2450.0, 0.02, 0.03, 0.85, 3),  # but / uh
    "ER":  (0.95, 0.49, 490.0, 1360.0, 1780.0, 0.03, 0.02, 0.88, 4),  # bird / er (low F3!)
    # Stops / plosives (distinct VOT voicing + place-of-articulation F2/F3 locus!)
    "P":   (0.04, 0.58, 300.0,  760.0, 1950.0, 0.34, 0.00, 0.62, 2),  # unvoiced bilabial
    "B":   (0.72, 0.42, 290.0,  780.0, 2000.0, 0.14, 0.05, 0.68, 2),  # voiced bilabial
    "T":   (0.04, 0.62, 330.0, 1820.0, 2950.0, 0.48, 0.00, 0.66, 2),  # unvoiced alveolar
    "D":   (0.72, 0.44, 320.0, 1800.0, 2780.0, 0.16, 0.04, 0.70, 2),  # voiced alveolar
    "K":   (0.04, 0.60, 340.0, 2350.0, 2450.0, 0.40, 0.00, 0.65, 2),  # unvoiced velar
    "G":   (0.74, 0.43, 330.0, 2280.0, 2380.0, 0.15, 0.04, 0.70, 2),  # voiced velar
    # Fricatives & affricates (high frication, distinct spectral center via F2/F3 + voicing)
    "F":   (0.05, 0.55, 420.0, 1180.0, 2200.0, 0.62, 0.00, 0.55, 3),  # unvoiced labiodental
    "V":   (0.68, 0.44, 400.0, 1200.0, 2250.0, 0.48, 0.02, 0.62, 3),  # voiced labiodental
    "TH":  (0.05, 0.55, 460.0, 1550.0, 2600.0, 0.58, 0.00, 0.50, 3),  # unvoiced dental
    "S":   (0.03, 0.65, 380.0, 2100.0, 3380.0, 0.96, 0.00, 0.76, 3),  # sharp high sibilant
    "Z":   (0.68, 0.46, 370.0, 2080.0, 3320.0, 0.84, 0.02, 0.78, 3),  # voiced sibilant
    "SH":  (0.04, 0.60, 400.0, 1950.0, 2650.0, 0.90, 0.00, 0.74, 3),  # mid-high postalveolar
    "HH":  (0.06, 0.54, 650.0, 1450.0, 2450.0, 0.54, 0.00, 0.52, 2),  # glottal aspirate /h/
    "CH":  (0.04, 0.64, 360.0, 2050.0, 2850.0, 0.82, 0.00, 0.74, 3),  # unvoiced affricate
    "JH":  (0.70, 0.45, 350.0, 2020.0, 2800.0, 0.62, 0.02, 0.76, 3),  # voiced affricate
    # Nasals (strong nasality + low F1 + distinct F2 place)
    "M":   (0.88, 0.45, 280.0,  960.0, 2200.0, 0.02, 0.94, 0.74, 3),  # bilabial nasal
    "N":   (0.88, 0.47, 290.0, 1680.0, 2550.0, 0.02, 0.90, 0.74, 3),  # alveolar nasal
    # Liquids & glides
    "L":   (0.92, 0.48, 370.0, 1020.0, 2750.0, 0.03, 0.14, 0.80, 3),  # lateral (high F3, low F2)
    "R":   (0.92, 0.47, 410.0, 1260.0, 1740.0, 0.03, 0.04, 0.82, 3),  # rhotic (very low F3!)
    "W":   (0.93, 0.47, 310.0,  720.0, 2200.0, 0.02, 0.04, 0.80, 3),  # labiovelar glide
    "Y":   (0.93, 0.53, 290.0, 2320.0, 3000.0, 0.04, 0.02, 0.82, 3),  # palatal glide
}

# Diphthongs expanded as two-target smooth formant glides (true time-varying trajectories!)
DIPHTHONGS: dict[str, tuple[str, str]] = {
    "EY": ("EH", "IY"),  # say / A
    "AY": ("AA", "IY"),  # hi / I
    "OW": ("AO", "UW"),  # no / O
    "AW": ("AA", "UW"),  # now
    "OY": ("AO", "IY"),  # boy
}

PHONEME_LIST: tuple[str, ...] = tuple(_RAW_PHONEME_SPECS.keys())
VOWEL_PHONEMES: frozenset[str] = frozenset({"IY", "IH", "EH", "AE", "AA", "AO", "UH", "UW", "AH", "ER"})
CONSONANT_PHONEMES: frozenset[str] = frozenset(p for p in PHONEME_LIST if p not in VOWEL_PHONEMES and p != "SIL")

PHONEME_VECTORS: dict[str, np.ndarray] = {}
PHONEME_DURATIONS: dict[str, int] = {}
for _p, (_v, _f0, _f1, _f2, _f3, _fr, _na, _en, _dur) in _RAW_PHONEME_SPECS.items():
    PHONEME_VECTORS[_p] = np.array(
        [
            _v,
            _f0,
            _norm(_f1, *F1_RANGE),
            _norm(_f2, *F2_RANGE),
            _norm(_f3, *F3_RANGE),
            _fr,
            _na,
            _en,
        ],
        dtype=float,
    )
    PHONEME_DURATIONS[_p] = int(_dur)

PHONEME_MATRIX = np.stack([PHONEME_VECTORS[p] for p in PHONEME_LIST])  # [P, 8]

# Spoken English letter names (A..Z) as phoneme trajectories (no IDs ever go into the brain!)
ALPHABET_LETTERS: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
ALPHABET_PHONEMES: dict[str, tuple[str, ...]] = {
    "A": ("EY",),
    "B": ("B", "IY"),
    "C": ("S", "IY"),
    "D": ("D", "IY"),
    "E": ("IY", "IY"),
    "F": ("EH", "F"),
    "G": ("JH", "IY"),
    "H": ("EY", "CH"),
    "I": ("AY",),
    "J": ("JH", "EY"),
    "K": ("K", "EY"),
    "L": ("EH", "L"),
    "M": ("EH", "M"),
    "N": ("EH", "N"),
    "O": ("OW",),
    "P": ("P", "IY"),
    "Q": ("K", "Y", "UW"),
    "R": ("AA", "R"),
    "S": ("EH", "S"),
    "T": ("T", "IY"),
    "U": ("Y", "UW"),
    "V": ("V", "IY"),
    "W": ("D", "AH", "B", "L", "Y", "UW"),
    "X": ("EH", "K", "S"),
    "Y": ("W", "AY"),
    "Z": ("Z", "IY"),
}

# Rich infant-directed & grounded caregiver vocabulary (phonetic transcriptions)
WORD_LEXICON: dict[str, tuple[str, ...]] = {
    # Classic early infant-directed words
    "mama":  ("M", "AA", "M", "AH"),
    "dada":  ("D", "AA", "D", "AH"),
    "baba":  ("B", "AA", "B", "AH"),
    "papa":  ("P", "AA", "P", "AH"),
    "baby":  ("B", "EY", "B", "IY"),
    "hi":    ("HH", "AY"),
    "hello": ("HH", "EH", "L", "OW"),
    "bye":   ("B", "AY"),
    "yes":   ("Y", "EH", "S"),
    "no":    ("N", "OW"),
    "more":  ("M", "AO", "R"),
    "up":    ("AH", "P"),
    "down":  ("D", "AW", "N"),
    "good":  ("G", "UH", "D"),
    "yay":   ("Y", "EY"),
    "oh":    ("OW",),
    "ah":    ("AA",),
    "ooh":   ("UW",),
    "hey":   ("HH", "EY"),
    "me":    ("M", "IY"),
    "you":   ("Y", "UW"),
    "we":    ("W", "IY"),
    "go":    ("G", "OW"),
    "see":   ("S", "IY"),
    "look":  ("L", "UH", "K"),
    "here":  ("HH", "IY", "R"),
    "now":   ("N", "AW"),
    "come":  ("K", "AH", "M"),
    "play":  ("P", "L", "EY"),
    "nice":  ("N", "AY", "S"),
    "love":  ("L", "AH", "V"),
    "sweet": ("S", "W", "IY", "T"),
    "listen":("L", "IH", "S", "EH", "N"),
    "say":   ("S", "EY"),
    "talk":  ("T", "AO", "K"),
    "word":  ("W", "ER", "D"),
    "sound": ("S", "AW", "N", "D"),
    # Grounded NeuroGenesis thermal/world words
    "hot":   ("HH", "AA", "T"),
    "cold":  ("K", "OW", "L", "D"),
    "cool":  ("K", "UW", "L"),
    "warm":  ("W", "AO", "R", "M"),
    "air":   ("EH", "R"),
    "fan":   ("F", "AE", "N"),
    "heat":  ("HH", "IY", "T"),
    "on":    ("AA", "N"),
    "off":   ("AO", "F"),
    "light": ("L", "AY", "T"),
    "power": ("P", "AW", "ER"),
    "vent":  ("V", "EH", "N", "T"),
    "room":  ("R", "UW", "M"),
    "ok":    ("OW", "K", "EY"),
    "okay":  ("OW", "K", "EY"),
    "so":    ("S", "OW"),
    "too":   ("T", "UW"),
    "very":  ("V", "EH", "R", "IY"),
    "job":   ("JH", "AA", "B"),
    "little":("L", "IH", "T", "AH", "L"),
    "one":   ("W", "AH", "N"),
    "two":   ("T", "UW"),
    "three": ("TH", "R", "IY"),
    "who":   ("HH", "UW"),
    "what":  ("W", "AH", "T"),
    "are":   ("AA", "R"),
    "is":    ("IH", "Z"),
    "it":    ("IH", "T"),
    "a":     ("AH",),
    "the":   ("D", "AH"),
    "to":    ("T", "UW"),
    "in":    ("IH", "N"),
    "my":    ("M", "AY"),
    "name":  ("N", "EY", "M"),
    "neuro": ("N", "UW", "R", "OW"),
}

# Fallback grapheme-to-phoneme mapping so ANY arbitrary user text works in the harness
_DIGRAPH_G2P: dict[str, tuple[str, ...]] = {
    "sh": ("SH",), "ch": ("CH",), "th": ("TH",), "ph": ("F",), "wh": ("W",),
    "ng": ("N",), "ck": ("K",), "qu": ("K", "W"),
    "ee": ("IY",), "ea": ("IY",), "oo": ("UW",), "ou": ("AW",), "ow": ("OW",),
    "ai": ("EY",), "ay": ("EY",), "oi": ("OY",), "oy": ("OY",), "er": ("ER",),
    "ir": ("ER",), "ur": ("ER",), "ar": ("AA", "R"), "or": ("AO", "R"),
}
_CHAR_G2P: dict[str, tuple[str, ...]] = {
    "a": ("AE",), "b": ("B",), "c": ("K",), "d": ("D",), "e": ("EH",),
    "f": ("F",), "g": ("G",), "h": ("HH",), "i": ("IH",), "j": ("JH",),
    "k": ("K",), "l": ("L",), "m": ("M",), "n": ("N",), "o": ("AA",),
    "p": ("P",), "q": ("K",), "r": ("R",), "s": ("S",), "t": ("T",),
    "u": ("AH",), "v": ("V",), "w": ("W",), "x": ("K", "S"), "y": ("Y",), "z": ("Z",),
}


@dataclass(frozen=True)
class SpeakerProfile:
    """Continuous physical speaker persona (pitch, vocal tract, timbre, prosody, articulation, noise)."""
    name: str = "neutral"
    f0_shift: float = 0.0            # additive shift in normalized F0 space
    tract_scale: float = 1.0         # vocal-tract formant multiplier (0.86 deep bass .. 1.15 bright soprano)
    tempo_scale: float = 1.0         # speaking-rate duration multiplier (0.78 fast .. 1.30 slow)
    noise_std: float = 0.03          # ambient acoustic noise
    prosody_expressive: float = 0.04 # pitch contour amplitude
    prosody_style: str = "arch"      # "arch", "rising", "falling", "flat", "bouncy"
    spectral_tilt: float = 0.0       # -0.35 dark/warm low-heavy .. +0.35 bright/crisp high-heavy
    breathiness: float = 0.0         # glottal aspiration hiss added to voiced speech (0..0.35)
    coarticulation: float = 0.22     # articulatory smoothing / casual slurring (0.12 crisp .. 0.38 casual)
    f1_bias: float = 0.0             # subtle regional/individual vowel height shift
    f2_bias: float = 0.0             # subtle regional/individual vowel frontness shift
    nasal_bias: float = 0.0          # subtle individual nasality coloring
    glottal_richness: float = 1.0    # harmonic richness in synthesized waveform (0.6 mellow .. 1.4 reedy)
    vibrato_depth: float = 0.0       # subtle F0 pitch wobble (0..0.04)
    held_out: bool = False           # True for the 3 unseen test visitor personas


# 10 realistic human speaker personas: 7 everyday/training personas + 3 held-out unseen test personas
SPEAKER_PERSONAS: tuple[SpeakerProfile, ...] = (
    # --- 7 Training / Everyday Family & Caregiver Personas ---
    SpeakerProfile(
        name="maya_motherese",
        f0_shift=0.18, tract_scale=1.09, tempo_scale=1.18, noise_std=0.025,
        prosody_expressive=0.16, prosody_style="arch", spectral_tilt=0.10,
        breathiness=0.05, coarticulation=0.16, f1_bias=0.02, f2_bias=0.02,
        nasal_bias=0.01, glottal_richness=0.95, vibrato_depth=0.01, held_out=False,
    ),
    SpeakerProfile(
        name="david_baritone",
        f0_shift=-0.18, tract_scale=0.90, tempo_scale=1.06, noise_std=0.030,
        prosody_expressive=0.06, prosody_style="falling", spectral_tilt=-0.18,
        breathiness=0.04, coarticulation=0.22, f1_bias=-0.02, f2_bias=-0.02,
        nasal_bias=0.00, glottal_richness=1.20, vibrato_depth=0.005, held_out=False,
    ),
    SpeakerProfile(
        name="priya_brisk",
        f0_shift=0.09, tract_scale=1.05, tempo_scale=0.83, noise_std=0.028,
        prosody_expressive=0.10, prosody_style="rising", spectral_tilt=0.14,
        breathiness=0.02, coarticulation=0.15, f1_bias=0.00, f2_bias=0.03,
        nasal_bias=0.02, glottal_richness=1.05, vibrato_depth=0.005, held_out=False,
    ),
    SpeakerProfile(
        name="omar_relaxed",
        f0_shift=-0.08, tract_scale=0.95, tempo_scale=0.96, noise_std=0.040,
        prosody_expressive=0.04, prosody_style="flat", spectral_tilt=-0.08,
        breathiness=0.12, coarticulation=0.33, f1_bias=-0.01, f2_bias=-0.03,
        nasal_bias=0.03, glottal_richness=0.85, vibrato_depth=0.008, held_out=False,
    ),
    SpeakerProfile(
        name="elena_grandma",
        f0_shift=-0.02, tract_scale=1.02, tempo_scale=1.28, noise_std=0.035,
        prosody_expressive=0.13, prosody_style="arch", spectral_tilt=-0.12,
        breathiness=0.16, coarticulation=0.24, f1_bias=0.01, f2_bias=-0.01,
        nasal_bias=0.04, glottal_richness=0.78, vibrato_depth=0.030, held_out=False,
    ),
    SpeakerProfile(
        name="kenji_crisp",
        f0_shift=-0.04, tract_scale=0.98, tempo_scale=0.98, noise_std=0.022,
        prosody_expressive=0.07, prosody_style="falling", spectral_tilt=0.18,
        breathiness=0.01, coarticulation=0.14, f1_bias=-0.01, f2_bias=0.02,
        nasal_bias=0.00, glottal_richness=1.15, vibrato_depth=0.004, held_out=False,
    ),
    SpeakerProfile(
        name="sofia_playful",
        f0_shift=0.20, tract_scale=1.12, tempo_scale=0.90, noise_std=0.032,
        prosody_expressive=0.18, prosody_style="bouncy", spectral_tilt=0.12,
        breathiness=0.06, coarticulation=0.20, f1_bias=0.03, f2_bias=0.04,
        nasal_bias=0.02, glottal_richness=1.00, vibrato_depth=0.012, held_out=False,
    ),
    # --- 3 Disjoint Held-Out Unseen Visitor Personas (NEVER heard during training!) ---
    SpeakerProfile(
        name="marcus_bass_unseen",
        f0_shift=-0.24, tract_scale=0.87, tempo_scale=1.16, noise_std=0.042,
        prosody_expressive=0.05, prosody_style="falling", spectral_tilt=-0.22,
        breathiness=0.10, coarticulation=0.25, f1_bias=-0.03, f2_bias=-0.03,
        nasal_bias=0.01, glottal_richness=1.30, vibrato_depth=0.010, held_out=True,
    ),
    SpeakerProfile(
        name="chloe_soprano_unseen",
        f0_shift=0.24, tract_scale=1.14, tempo_scale=0.82, noise_std=0.038,
        prosody_expressive=0.15, prosody_style="rising", spectral_tilt=0.22,
        breathiness=0.07, coarticulation=0.18, f1_bias=0.02, f2_bias=0.04,
        nasal_bias=0.02, glottal_richness=0.90, vibrato_depth=0.012, held_out=True,
    ),
    SpeakerProfile(
        name="liam_casual_unseen",
        f0_shift=-0.05, tract_scale=0.96, tempo_scale=0.92, noise_std=0.058,
        prosody_expressive=0.06, prosody_style="flat", spectral_tilt=-0.05,
        breathiness=0.14, coarticulation=0.35, f1_bias=0.02, f2_bias=-0.02,
        nasal_bias=0.06, glottal_richness=0.88, vibrato_depth=0.015, held_out=True,
    ),
)

PERSONA_BY_NAME: dict[str, SpeakerProfile] = {p.name: p for p in SPEAKER_PERSONAS}
TRAIN_PERSONAS: tuple[SpeakerProfile, ...] = tuple(p for p in SPEAKER_PERSONAS if not p.held_out)
UNSEEN_PERSONAS: tuple[SpeakerProfile, ...] = tuple(p for p in SPEAKER_PERSONAS if p.held_out)


def jitter_persona(
    persona: SpeakerProfile,
    rng: np.random.Generator,
    *,
    infant_directed: bool = False,
) -> SpeakerProfile:
    """Apply natural within-speaker utterance-to-utterance variability (no two utterances are identical!)."""
    f0 = float(np.clip(persona.f0_shift + rng.normal(0.0, 0.035), -0.32, 0.34))
    tract = float(np.clip(persona.tract_scale * rng.uniform(0.975, 1.025), 0.83, 1.18))
    tempo = float(np.clip(persona.tempo_scale * rng.uniform(0.91, 1.10), 0.72, 1.42))
    noise = float(np.clip(persona.noise_std * rng.uniform(0.75, 1.35), 0.01, 0.09))
    tilt = float(np.clip(persona.spectral_tilt + rng.normal(0.0, 0.04), -0.35, 0.35))
    breath = float(np.clip(persona.breathiness + rng.normal(0.0, 0.025), 0.0, 0.30))
    coart = float(np.clip(persona.coarticulation + rng.normal(0.0, 0.03), 0.10, 0.40))
    pros = float(np.clip(persona.prosody_expressive * rng.uniform(0.75, 1.30), 0.01, 0.25))
    if infant_directed:
        # When any persona speaks to a baby, pitch lifts warmly, pace slows slightly, prosody widens
        f0 = float(np.clip(f0 + 0.07, -0.30, 0.35))
        tempo = float(np.clip(tempo * 1.08, 0.75, 1.45))
        pros = float(np.clip(pros + 0.06, 0.04, 0.26))
    return SpeakerProfile(
        name=persona.name,
        f0_shift=f0,
        tract_scale=tract,
        tempo_scale=tempo,
        noise_std=noise,
        prosody_expressive=pros,
        prosody_style=persona.prosody_style,
        spectral_tilt=tilt,
        breathiness=breath,
        coarticulation=coart,
        f1_bias=float(persona.f1_bias + rng.normal(0.0, 0.01)),
        f2_bias=float(persona.f2_bias + rng.normal(0.0, 0.01)),
        nasal_bias=float(np.clip(persona.nasal_bias + rng.normal(0.0, 0.01), 0.0, 0.15)),
        glottal_richness=float(np.clip(persona.glottal_richness * rng.uniform(0.92, 1.08), 0.55, 1.45)),
        vibrato_depth=persona.vibrato_depth,
        held_out=persona.held_out,
    )


def sample_speaker(
    rng: np.random.Generator,
    *,
    held_out: bool = False,
    infant_directed: bool = False,
    persona_name: str | None = None,
) -> SpeakerProfile:
    """Sample one of the 10 realistic human personas with natural per-utterance acoustic jitter."""
    if persona_name is not None and persona_name in PERSONA_BY_NAME:
        base = PERSONA_BY_NAME[persona_name]
    else:
        pool = UNSEEN_PERSONAS if held_out else TRAIN_PERSONAS
        base = pool[int(rng.integers(len(pool)))]
    return jitter_persona(base, rng, infant_directed=infant_directed)


def text_to_phonemes(text: str, *, letter_mode: bool = False) -> list[str]:
    """Convert raw text (or single/multiple spoken letter names) into a phoneme sequence.

    This lives strictly in the external Acoustic World / Caregiver frontend — the organism
    never sees text or phoneme labels, only the resulting continuous 24-band cochleagram.
    """
    cleaned = "".join(ch if (ch.isalpha() or ch.isspace()) else " " for ch in text.strip())
    if not cleaned:
        return ["SIL"]

    if letter_mode:
        out: list[str] = []
        letters = [ch.upper() for ch in cleaned if ch.isalpha()]
        for idx, ch in enumerate(letters):
            if ch in ALPHABET_PHONEMES:
                out.extend(ALPHABET_PHONEMES[ch])
                if idx + 1 < len(letters):
                    out.append("SIL")
        return out or ["SIL"]

    words = cleaned.lower().split()
    phones: list[str] = []
    for wi, w in enumerate(words):
        if wi > 0:
            phones.append("SIL")
        if len(w) == 1 and w.upper() in ALPHABET_PHONEMES and w not in ("a", "i"):
            phones.extend(ALPHABET_PHONEMES[w.upper()])
            continue
        if w in WORD_LEXICON:
            phones.extend(WORD_LEXICON[w])
            continue
        # Rule-based grapheme-to-phoneme fallback for any novel word
        i = 0
        while i < len(w):
            if i + 2 <= len(w) and w[i : i + 2] in _DIGRAPH_G2P:
                phones.extend(_DIGRAPH_G2P[w[i : i + 2]])
                i += 2
            else:
                phones.extend(_CHAR_G2P.get(w[i], ("AH",)))
                i += 1
    return phones or ["SIL"]


def phonemes_to_articulatory(
    phonemes: list[str] | tuple[str, ...],
    speaker: SpeakerProfile | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Expand a phoneme sequence into a smooth coarticulated [T, 8] articulatory trajectory."""
    sp = speaker or SpeakerProfile()
    expanded: list[tuple[str, int]] = []
    for p in phonemes:
        if p in DIPHTHONGS:
            p1, p2 = DIPHTHONGS[p]
            expanded.append((p1, max(2, int(round(2.5 * sp.tempo_scale)))))
            expanded.append((p2, max(2, int(round(2.5 * sp.tempo_scale)))))
        elif p in PHONEME_VECTORS:
            base_dur = PHONEME_DURATIONS[p]
            dur = max(1, int(round(base_dur * sp.tempo_scale)))
            if rng is not None and dur >= 2 and p != "SIL":
                dur = max(1, dur + int(rng.choice([-1, 0, 0, 1])))
            expanded.append((p, dur))

    if not expanded:
        return np.zeros((2, ARTIC_DIM), dtype=float)

    frames: list[np.ndarray] = []
    for p, dur in expanded:
        vec = PHONEME_VECTORS[p].copy()
        if p != "SIL":
            # Apply speaker vocal-tract formant scaling, pitch shift, accent coloring, & breathiness
            f1 = float(_denorm(vec[2], *F1_RANGE)) * sp.tract_scale
            f2 = float(_denorm(vec[3], *F2_RANGE)) * sp.tract_scale
            f3 = float(_denorm(vec[4], *F3_RANGE)) * sp.tract_scale
            vec[1] = float(np.clip(vec[1] + sp.f0_shift, 0.04, 0.98))
            vec[2] = float(np.clip(_norm(f1, *F1_RANGE) + sp.f1_bias, 0.0, 1.0))
            vec[3] = float(np.clip(_norm(f2, *F2_RANGE) + sp.f2_bias, 0.0, 1.0))
            vec[4] = _norm(f3, *F3_RANGE)
            if vec[0] > 0.35:
                # Breathy speakers blend soft aspiration into voiced segments
                vec[5] = float(np.clip(vec[5] + 0.45 * sp.breathiness, 0.0, 1.0))
                vec[6] = float(np.clip(vec[6] + sp.nasal_bias, 0.0, 1.0))
        for _ in range(dur):
            frames.append(vec.copy())

    traj = np.stack(frames, axis=0)  # [T, 8]
    T = traj.shape[0]

    # Speaker-specific coarticulation smoothing (crisp narrator vs casual relaxed speaker!)
    if T >= 3:
        alpha = float(np.clip(sp.coarticulation, 0.08, 0.42))
        smooth = traj.copy()
        smooth[1:-1] = alpha * traj[:-2] + (1.0 - 2.0 * alpha) * traj[1:-1] + alpha * traj[2:]
        traj[:, 1:6] = smooth[:, 1:6]
        traj[:, 6] = (1.0 - 1.5 * alpha) * traj[:, 6] + (1.5 * alpha) * smooth[:, 6]

    # Speaker-specific prosody contour (arch, rising, falling, flat, bouncy) + vibrato!
    if T >= 2:
        t_axis = np.linspace(0.0, 1.0, T)
        voiced_mask = traj[:, 0] > 0.25
        if sp.prosody_style == "rising":
            contour = (t_axis - 0.35) * 1.15
        elif sp.prosody_style == "falling":
            contour = (0.55 - t_axis) * 1.10
        elif sp.prosody_style == "bouncy":
            contour = np.sin(2.0 * math.pi * t_axis) * 0.85 + 0.35 * np.sin(math.pi * t_axis)
        elif sp.prosody_style == "flat":
            contour = 0.25 * (0.5 - t_axis)
        else:  # "arch" (warm infant-directed contour)
            contour = np.sin(math.pi * t_axis)
        vibrato = sp.vibrato_depth * np.sin(2.0 * math.pi * 2.5 * t_axis) if sp.vibrato_depth > 0 else 0.0
        traj[voiced_mask, 1] = np.clip(
            traj[voiced_mask, 1] + sp.prosody_expressive * contour[voiced_mask] + (vibrato[voiced_mask] if isinstance(vibrato, np.ndarray) else 0.0),
            0.04,
            0.98,
        )

    if rng is not None and sp.noise_std > 0.0:
        jitter = rng.normal(0.0, sp.noise_std * 0.45, size=traj.shape)
        active = (traj[:, 7] > 0.05)[:, None]
        traj = np.clip(traj + jitter * active, 0.0, 1.0)

    return traj


def articulatory_to_cochleagram(
    artic_traj: np.ndarray,
    *,
    noise_std: float = 0.0,
    spectral_tilt: float = 0.0,
    breathiness: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render continuous [T, 8] articulatory parameters into a [T, 24] mel-spaced cochleagram.

    Each frame maps physical voicing, F0, F1/F2/F3 formants, frication noise, nasality,
    spectral tilt, breathiness, and amplitude energy onto 24 mel-spaced auditory bands.
    """
    traj = np.atleast_2d(np.asarray(artic_traj, dtype=float))
    T = traj.shape[0]
    voicing = np.clip(traj[:, 0], 0.0, 1.0)[:, None]
    f0_hz = _denorm(traj[:, 1], *F0_RANGE)[:, None]
    f1_hz = _denorm(traj[:, 2], *F1_RANGE)[:, None]
    f2_hz = _denorm(traj[:, 3], *F2_RANGE)[:, None]
    f3_hz = _denorm(traj[:, 4], *F3_RANGE)[:, None]
    frication = np.clip(traj[:, 5], 0.0, 1.0)[:, None]
    nasality = np.clip(traj[:, 6], 0.0, 1.0)[:, None]
    energy = np.clip(traj[:, 7], 0.0, 1.0)[:, None]

    bands_mel = COCHLEA_CENTERS_MEL[None, :]  # [1, 24]
    f0_mel = _hz_to_mel(f0_hz)
    f1_mel = _hz_to_mel(f1_hz)
    f2_mel = _hz_to_mel(f2_hz)
    f3_mel = _hz_to_mel(f3_hz)

    def _band_bump(center_mel: np.ndarray, width_mel: float) -> np.ndarray:
        return np.exp(-0.5 * ((bands_mel - center_mel) / width_mel) ** 2)

    # Voiced harmonic source excites F0, F1, F2, F3 resonances
    f0_comp = 0.42 * voicing * _band_bump(f0_mel, 115.0)
    f1_comp = (0.35 + 0.85 * voicing) * _band_bump(f1_mel, 130.0)
    f2_comp = (0.28 + 0.80 * voicing) * _band_bump(f2_mel, 155.0)
    f3_comp = (0.20 + 0.55 * voicing) * _band_bump(f3_mel, 175.0)

    # Nasal murmur adds strong low-frequency resonance (~260 Hz)
    nasal_mel = float(_hz_to_mel(260.0))
    nasal_comp = 0.85 * nasality * _band_bump(np.full((T, 1), nasal_mel), 120.0)

    # Frication turbulence peaks in high bands modulated by place-of-articulation (F2/F3!)
    fric_center_hz = 1200.0 + 1.45 * np.maximum(0.0, f3_hz - 1650.0) + 0.45 * np.maximum(0.0, f2_hz - 1000.0)
    fric_center_mel = _hz_to_mel(np.clip(fric_center_hz, 1200.0, 6200.0))
    fric_comp = 1.05 * frication * _band_bump(fric_center_mel, 270.0)
    # Diffuse broadband aspiration + speaker breathiness
    asp_comp = (0.25 * frication * (1.0 - 0.6 * voicing) + 0.35 * breathiness * voicing) * _band_bump(
        np.full((T, 1), float(_hz_to_mel(2600.0))), 520.0
    )

    spec = energy * (f0_comp + f1_comp + f2_comp + f3_comp + nasal_comp + fric_comp + asp_comp)
    # Speaker spectral tilt (darker low-heavy voice vs brighter high-heavy voice)
    if abs(spectral_tilt) > 1e-6:
        band_pos = np.linspace(-1.0, 1.0, COCHLEA_BANDS)[None, :]
        spec = spec * np.exp(float(spectral_tilt) * band_pos)

    # Logarithmic cochlear compression (Stevens' power law / compressive basilar membrane)
    coch = np.log1p(2.2 * np.maximum(0.0, spec)) / math.log(3.2)

    if noise_std > 0.0 and rng is not None:
        coch = coch + rng.normal(0.0, noise_std, size=coch.shape)

    return np.clip(coch, 0.0, 1.5)


def synthesize_utterance(
    text: str,
    *,
    letter_mode: bool = False,
    speaker: SpeakerProfile | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Synthesize (cochleagram [T, 24], artic_traj [T, 8], phonemes) for spoken text."""
    sp = speaker or SpeakerProfile()
    phones = text_to_phonemes(text, letter_mode=letter_mode)
    artic = phonemes_to_articulatory(phones, speaker=sp, rng=rng)
    coch = articulatory_to_cochleagram(
        artic,
        noise_std=sp.noise_std,
        spectral_tilt=sp.spectral_tilt,
        breathiness=sp.breathiness,
        rng=rng,
    )
    return coch, artic, phones


def synthesize_waveform(
    artic_traj: np.ndarray,
    *,
    speaker: SpeakerProfile | None = None,
    sample_rate: int = 16000,
    frame_ms: float = 45.0,
    seed: int = 0,
) -> np.ndarray:
    """Render a continuous [T, 8] articulatory trajectory into a real playable 16 kHz audio waveform.

    Incorporates persona-specific glottal harmonic richness, spectral tilt, and breathiness
    so different personas genuinely sound like distinct human voices in the output waveform.
    """
    sp = speaker or SpeakerProfile()
    traj = np.atleast_2d(np.asarray(artic_traj, dtype=float))
    T = traj.shape[0]
    n_per_frame = max(160, int(round(sample_rate * frame_ms / 1000.0)))
    n_samples = T * n_per_frame
    if n_samples == 0:
        return np.zeros(1, dtype=np.float32)

    t_frame = np.linspace(0.0, 1.0, T)
    t_samp = np.linspace(0.0, 1.0, n_samples)
    up = np.stack([np.interp(t_samp, t_frame, traj[:, d]) for d in range(ARTIC_DIM)], axis=1)

    voicing = np.clip(up[:, 0], 0.0, 1.0)
    f0 = _denorm(up[:, 1], *F0_RANGE)
    f1 = _denorm(up[:, 2], *F1_RANGE)
    f2 = _denorm(up[:, 3], *F2_RANGE)
    f3 = _denorm(up[:, 4], *F3_RANGE)
    frication = np.clip(up[:, 5], 0.0, 1.0)
    nasality = np.clip(up[:, 6], 0.0, 1.0)
    energy = np.clip(up[:, 7], 0.0, 1.0)

    phase0 = 2.0 * math.pi * np.cumsum(f0) / float(sample_rate)
    voiced_sig = np.zeros(n_samples, dtype=float)
    tilt_exp = max(0.04, 0.14 - 0.18 * sp.spectral_tilt)
    richness = float(np.clip(sp.glottal_richness, 0.5, 1.5))
    for h in range(1, 18):
        hf = h * f0
        g1 = np.exp(-0.5 * ((hf - f1) / 140.0) ** 2)
        g2 = 0.72 * np.exp(-0.5 * ((hf - f2) / 210.0) ** 2)
        g3 = 0.40 * np.exp(-0.5 * ((hf - f3) / 290.0) ** 2)
        gn = 0.65 * nasality * np.exp(-0.5 * ((hf - 260.0) / 110.0) ** 2)
        tilt = (1.0 / (1.0 + tilt_exp * (h ** (1.0 / richness))))
        amp = tilt * (0.18 + g1 + g2 + g3 + gn)
        voiced_sig += amp * np.sin(h * phase0)

    rng = np.random.default_rng(seed)
    white = rng.normal(0.0, 1.0, size=n_samples)
    fric_hz = np.clip(1200.0 + 1.45 * np.maximum(0.0, f3 - 1650.0) + 0.45 * np.maximum(0.0, f2 - 1000.0), 1100.0, 5800.0)
    fric_phase = 2.0 * math.pi * np.cumsum(fric_hz) / float(sample_rate)
    kernel = np.ones(15, dtype=float) / 15.0
    env_noise = np.convolve(white, kernel, mode="same")
    fric_sig = 2.2 * env_noise * np.sin(fric_phase) + 0.28 * white
    breath_sig = sp.breathiness * 0.45 * white * voicing

    sig = energy * (voicing * voiced_sig + 0.85 * frication * fric_sig + breath_sig)
    fade = min(120, n_samples // 8)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade)
        sig[:fade] *= ramp
        sig[-fade:] *= ramp[::-1]

    peak = float(np.max(np.abs(sig)))
    if peak > 1e-6:
        sig = 0.82 * sig / peak
    return sig.astype(np.float32)


def write_wav(path: Path | str, audio: np.ndarray, sample_rate: int = 16000) -> Path:
    """Write float32 [-1, 1] audio to a standard 16-bit mono PCM WAV file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.asarray(audio, dtype=float), -1.0, 1.0)
    int16 = (pcm * 32767.0).astype("<i2")
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(int16.tobytes())
    return p


def concat_waveforms(clips: list[np.ndarray], *, gap_ms: float = 180.0, sample_rate: int = 16000) -> np.ndarray:
    """Concatenate multiple audio clips with brief silence gaps between utterances."""
    if not clips:
        return np.zeros(1, dtype=np.float32)
    gap = np.zeros(max(1, int(round(sample_rate * gap_ms / 1000.0))), dtype=np.float32)
    parts: list[np.ndarray] = []
    for i, c in enumerate(clips):
        if i > 0:
            parts.append(gap)
        parts.append(np.asarray(c, dtype=np.float32))
    return np.concatenate(parts)


# Precomputed 24-band triangular mel filterbank for real-audio FFT -> cochleagram conversion
_MEL_FB_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _get_mel_filterbank(sample_rate: int = 16000, n_fft: int = 1024) -> np.ndarray:
    """Return [n_fft//2 + 1, 24] triangular mel filterbank aligned to COCHLEA_CENTERS_HZ."""
    key = (int(sample_rate), int(n_fft))
    if key in _MEL_FB_CACHE:
        return _MEL_FB_CACHE[key]
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    freqs_mel = _hz_to_mel(freqs)
    # Use smooth Gaussian/triangular mel bands matching COCHLEA_CENTERS_MEL
    centers = COCHLEA_CENTERS_MEL
    step = float(centers[1] - centers[0])
    fb = np.zeros((freqs.size, COCHLEA_BANDS), dtype=float)
    for b in range(COCHLEA_BANDS):
        c = float(centers[b])
        lo = c - 1.25 * step
        hi = c + 1.25 * step
        up = (freqs_mel - lo) / max(1e-6, c - lo)
        dn = (hi - freqs_mel) / max(1e-6, hi - c)
        w = np.maximum(0.0, np.minimum(up, dn))
        s = float(w.sum())
        if s > 1e-9:
            w /= s
        fb[:, b] = w
    _MEL_FB_CACHE[key] = fb
    return fb


def waveform_to_cochleagram(
    audio: np.ndarray,
    *,
    sample_rate: int = 16000,
    frame_ms: float = 45.0,
    n_fft: int = 1024,
) -> np.ndarray:
    """Convert any real 16 kHz mono waveform into a calibrated [T, 24] mel-spaced cochleagram.

    Matches the frequency centers (120 Hz -> 6400 Hz), frame rate (~45 ms), and logarithmic
    [0, 1.35] amplitude range of ``articulatory_to_cochleagram`` so real human speech (e.g.
    Ms. Rachel) and the organism's own synthesized vocal-tract waveform share the exact same ear.
    """
    sig = np.asarray(audio, dtype=np.float32).ravel()
    if sig.size == 0:
        return np.zeros((2, COCHLEA_BANDS), dtype=float)

    # Mild pre-emphasis (like outer/middle ear transfer function) boosts upper formants & fricatives
    if sig.size > 1:
        sig = np.concatenate([sig[:1], sig[1:] - 0.90 * sig[:-1]])

    # Utterance-level automatic gain control (AGC — like auditory reflex / basilar compression)
    rms = float(np.sqrt(np.mean(sig * sig)))
    if rms > 1e-5:
        sig = sig * (0.14 / rms)
        np.clip(sig, -1.5, 1.5, out=sig)

    hop = max(160, int(round(sample_rate * frame_ms / 1000.0)))
    if sig.size < n_fft:
        sig = np.pad(sig, (0, n_fft - sig.size))
    n_frames = max(1, 1 + (sig.size - n_fft) // hop)
    # Vectorized framing via stride trick
    stride = sig.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        sig, shape=(n_frames, n_fft), strides=(hop * stride, stride)
    )
    window = np.hanning(n_fft).astype(np.float32)
    spec_mag = np.abs(np.fft.rfft(frames * window[None, :], axis=1)) / math.sqrt(n_fft)
    fb = _get_mel_filterbank(sample_rate=sample_rate, n_fft=n_fft)
    mel_e = spec_mag @ fb  # [T, 24]
    # Compressive cochlear log-scaling calibrated so real human speech & synthesized waveforms
    # match articulatory_to_cochleagram's dynamic range (mean ~0.45, p95 ~1.10, max <= 1.45)!
    coch = np.log1p(95.0 * np.maximum(0.0, mel_e)) / math.log(12.0)
    coch = np.where(coch < 0.05, 0.0, coch)
    return np.clip(coch, 0.0, 1.45)


def segment_audio_utterances(
    audio: np.ndarray,
    *,
    sample_rate: int = 16000,
    frame_ms: float = 45.0,
    min_utt_sec: float = 0.22,
    max_utt_sec: float = 2.80,
    min_pause_sec: float = 0.18,
) -> list[dict[str, Any]]:
    """Pure acoustic energy VAD splitting a continuous recording into natural spoken utterances & pauses.

    Zero ASR, zero transcripts — relies solely on short-time RMS energy envelope and local
    energy troughs (splitting long singing passages at soft beats so each chunk stays phrase-sized).
    """
    sig = np.asarray(audio, dtype=np.float32).ravel()
    hop = max(160, int(round(sample_rate * frame_ms / 1000.0)))
    n_frames = sig.size // hop
    if n_frames == 0:
        return []
    blocks = sig[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))

    # Adaptive noise floor from quiet 20th percentile
    noise_floor = float(np.percentile(rms, 20))
    thr = max(0.012, noise_floor * 2.0 + 0.008)
    active = rms > thr

    min_f = max(3, int(round(min_utt_sec * 1000.0 / frame_ms)))
    max_f = max(min_f + 4, int(round(max_utt_sec * 1000.0 / frame_ms)))
    pause_f = max(3, int(round(min_pause_sec * 1000.0 / frame_ms)))

    raw_spans: list[tuple[int, int]] = []
    in_utt = False
    start_f = 0
    quiet_run = 0
    for i in range(n_frames):
        if active[i]:
            if not in_utt:
                in_utt = True
                start_f = i
            quiet_run = 0
        else:
            if in_utt:
                quiet_run += 1
                if quiet_run >= pause_f:
                    end_f = i - quiet_run + 1
                    if end_f - start_f >= min_f:
                        raw_spans.append((start_f, end_f))
                    in_utt = False
                    quiet_run = 0
    if in_utt and n_frames - start_f >= min_f:
        raw_spans.append((start_f, n_frames))

    # Split overly long continuous spans (e.g. songs) gently at their lowest-energy local trough
    spans: list[tuple[int, int]] = []
    for s, e in raw_spans:
        cur = s
        while e - cur > max_f:
            search_lo = cur + max(min_f, max_f // 2)
            search_hi = min(e - min_f, cur + max_f)
            if search_hi <= search_lo:
                cut = cur + max_f
            else:
                cut = search_lo + int(np.argmin(rms[search_lo:search_hi]))
            spans.append((cur, cut))
            cur = cut
        if e - cur >= min_f:
            spans.append((cur, e))

    utterances: list[dict[str, Any]] = []
    for idx, (s, e) in enumerate(spans):
        next_s = spans[idx + 1][0] if idx + 1 < len(spans) else n_frames
        pause_after = max(0.0, (next_s - e) * hop / float(sample_rate))
        s_samp = max(0, (s - 1) * hop)
        e_samp = min(sig.size, (e + 1) * hop)
        utterances.append({
            "index": idx,
            "start_sec": round(s * hop / float(sample_rate), 3),
            "end_sec": round(e * hop / float(sample_rate), 3),
            "duration_sec": round((e - s) * hop / float(sample_rate), 3),
            "pause_after_sec": round(pause_after, 3),
            "audio": sig[s_samp:e_samp],
        })
    return utterances


# Precomputed canonical reference cochleagrams for external interpretation/evaluation ONLY
# (NEVER exposed to the neural organism!)
def build_canonical_references(
    items: dict[str, tuple[str, ...]] | None = None,
    *,
    letter_mode: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build noise-free reference cochleagram & articulatory summaries for the external interpreter."""
    refs: dict[str, dict[str, Any]] = {}
    if items is None:
        source = ALPHABET_PHONEMES if letter_mode else WORD_LEXICON
    else:
        source = items
    sp = SpeakerProfile(f0_shift=0.0, tract_scale=1.0, tempo_scale=1.0, noise_std=0.0, prosody_expressive=0.0)
    for key, phones in source.items():
        artic = phonemes_to_articulatory(list(phones), speaker=sp, rng=None)
        coch = articulatory_to_cochleagram(artic, noise_std=0.0, rng=None)
        refs[key] = {
            "phonemes": tuple(phones),
            "artic": artic,
            "coch": coch,
            "summary": cochleagram_summary(coch),
        }
    return refs


def cochleagram_summary(coch: np.ndarray, n_segments: int = 4) -> np.ndarray:
    """Fixed-length temporal acoustic fingerprint (onset / early / mid / offset cochleagram pools).

    Used strictly by the external AcousticInterpreter for comparing variable-length trajectories
    (e.g. scoring acoustic similarity between a baby vocalization and caregiver words).
    """
    c = np.atleast_2d(np.asarray(coch, dtype=float))
    # Trim leading/trailing near-silence frames
    energy = c.mean(axis=1)
    active = np.flatnonzero(energy > 0.04)
    if active.size > 0:
        c = c[active[0] : active[-1] + 1]
    T = c.shape[0]
    edges = np.linspace(0, T, n_segments + 1)
    segs = []
    for i in range(n_segments):
        lo = int(math.floor(edges[i]))
        hi = max(lo + 1, int(math.ceil(edges[i + 1])))
        segs.append(c[lo:min(T, hi)].mean(axis=0))
    return np.concatenate(segs)


def acoustic_dtw_similarity(coch_a: np.ndarray, coch_b: np.ndarray) -> float:
    """Honest, duration-sensitive acoustic similarity in [0, 1] between two cochleagrams via DTW.

    Uses zero-mean spectral-shape correlation (speaker-tilt invariant) PLUS raw band energy L2
    and temporal-length matching so short gibberish blurs (e.g. 'v') cannot score artificially high
    against multi-syllable words (e.g. 'mama' or 'dada').
    """
    a = np.atleast_2d(np.asarray(coch_a, dtype=float))
    b = np.atleast_2d(np.asarray(coch_b, dtype=float))
    ea = np.flatnonzero(a.mean(axis=1) > 0.04)
    eb = np.flatnonzero(b.mean(axis=1) > 0.04)
    if ea.size == 0 or eb.size == 0:
        return 0.0
    a = a[ea[0] : ea[-1] + 1]
    b = b[eb[0] : eb[-1] + 1]
    na, nb = a.shape[0], b.shape[0]

    # Per-frame zero-mean spectral contrast (captures formant peaks, frication & nasality sharply!)
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    acn = ac / np.maximum(1e-5, np.linalg.norm(ac, axis=1, keepdims=True))
    bcn = bc / np.maximum(1e-5, np.linalg.norm(bc, axis=1, keepdims=True))
    shape_dist = 0.5 * (1.0 - np.clip(acn @ bcn.T, -1.0, 1.0))  # in [0, 1]

    # Also compare band-level energy differences
    l2_dist = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2) / math.sqrt(COCHLEA_BANDS)
    cost = 0.65 * shape_dist + 0.35 * np.clip(l2_dist * 2.2, 0.0, 1.5)

    dp = np.full((na + 1, nb + 1), 1e9, dtype=float)
    dp[0, 0] = 0.0
    for i in range(1, na + 1):
        ci = cost[i - 1]
        for j in range(1, nb + 1):
            dp[i, j] = ci[j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    mean_cost = dp[na, nb] / max(1, max(na, nb))

    # Temporal extent match (a 3-frame grunt cannot match a 14-frame 2-syllable word)
    dur_ratio = min(na, nb) / max(1.0, float(max(na, nb)))
    sim = math.exp(-3.1 * mean_cost) * (0.20 + 0.80 * (dur_ratio ** 0.75))
    return float(np.clip(sim, 0.0, 1.0))
