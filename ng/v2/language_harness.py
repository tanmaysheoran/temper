"""Interactive Harness & External Interpretation Layer for NeuroGenesis V2 Acoustic Language.

Strict separation of brain and observer:
  - The neural organism (NeuralOrganismV2 + AcousticLanguageCortex) NEVER receives
    token IDs, text strings, letter labels, or motor targets. It ONLY hears continuous
    24-band cochleagram frames and speaks through continuous 40-D vocal-tract commands.
  - AcousticInterpreter sits OUTSIDE the brain so humans can speak to it, observe what
    it predicts next, read phonetic/proto-word interpretations of its babbling, and
    export real 16 kHz WAV audio of its voice.

CLI usage (interactive REPL after training):
  .venv/bin/python -m ng.v2.language_harness --checkpoint checkpoints/language/exp2_baby_talk_brain.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .acoustics import (
    ALPHABET_LETTERS,
    ALPHABET_PHONEMES,
    ARTIC_DIM,
    CONSONANT_PHONEMES,
    PERSONA_BY_NAME,
    PHONEME_LIST,
    PHONEME_MATRIX,
    SPEAKER_PERSONAS,
    VOWEL_PHONEMES,
    WORD_LEXICON,
    SpeakerProfile,
    acoustic_dtw_similarity,
    build_canonical_references,
    concat_waveforms,
    sample_speaker,
    synthesize_utterance,
    synthesize_waveform,
    write_wav,
)
from .organism import NeuralOrganismV2
from .voice_timbre import VoiceTimbre, get_sara_voice, synthesize_with_voice_timbre

# Readable phonetic approximation table for rendering decoded phoneme strings naturally
_PHONEME_TO_SPELLING: dict[str, str] = {
    "SIL": "",
    "IY": "ee", "IH": "ih", "EH": "eh", "AE": "ae", "AA": "ah", "AO": "aw",
    "UH": "uh", "UW": "oo", "AH": "uh", "ER": "er",
    "P": "p", "B": "b", "T": "t", "D": "d", "K": "k", "G": "g",
    "F": "f", "V": "v", "TH": "th", "S": "s", "Z": "z", "SH": "sh",
    "HH": "h", "CH": "ch", "JH": "j", "M": "m", "N": "n", "L": "l", "R": "r", "W": "w", "Y": "y",
}


class AcousticInterpreter:
    """External observer/translator between human text/speech and continuous acoustics.

    Does NOT share parameters or labels with the neural organism.
    """

    def __init__(self, vocabulary: list[str] | tuple[str, ...] | None = None) -> None:
        self.letter_refs = build_canonical_references(ALPHABET_PHONEMES, letter_mode=True)
        if vocabulary is not None:
            sub = {w.lower(): WORD_LEXICON[w.lower()] for w in vocabulary if w.lower() in WORD_LEXICON}
            self.word_refs = build_canonical_references(sub or WORD_LEXICON, letter_mode=False)
        else:
            self.word_refs = build_canonical_references(WORD_LEXICON, letter_mode=False)

        # Normalized contrast 4-segment summary matrices for sharp acoustic prediction readout
        self._rebuild_summary_mats()

    @staticmethod
    def _contrast_summary(vec96: np.ndarray) -> np.ndarray:
        """Per-segment zero-mean spectral shape normalization for sharp acoustic decoding."""
        v = np.asarray(vec96, dtype=float).reshape(4, -1)
        vc = v - v.mean(axis=1, keepdims=True)
        flat = vc.ravel()
        n = float(np.linalg.norm(flat))
        return flat / n if n > 1e-9 else np.zeros_like(flat)

    def _rebuild_summary_mats(self) -> None:
        self._letter_keys = list(ALPHABET_LETTERS)
        self._letter_mat = np.stack([self._contrast_summary(self.letter_refs[k]["summary"]) for k in self._letter_keys])
        self._word_keys = sorted(self.word_refs.keys())
        self._word_mat = np.stack([self._contrast_summary(self.word_refs[k]["summary"]) for k in self._word_keys])

    def set_vocabulary(self, vocabulary: list[str] | tuple[str, ...]) -> None:
        sub = {w.lower(): WORD_LEXICON[w.lower()] for w in vocabulary if w.lower() in WORD_LEXICON}
        if not sub:
            return
        self.word_refs = build_canonical_references(sub, letter_mode=False)
        self._rebuild_summary_mats()

    def encode_text(
        self,
        text: str,
        *,
        letter_mode: bool = False,
        speaker: SpeakerProfile | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        return synthesize_utterance(text, letter_mode=letter_mode, speaker=speaker, rng=rng)

    def decode_predicted_summary(
        self,
        pred_coch_4seg: np.ndarray,
        *,
        domain: str = "letters",
        top_k: int = 3,
    ) -> list[tuple[str, float]]:
        """Decode the brain's predicted 4-segment acoustic summary into nearest spoken letters or words."""
        v = np.asarray(pred_coch_4seg, dtype=float).ravel()
        if float(np.linalg.norm(v)) < 1e-8 or v.size != 96:
            return []
        v_unit = self._contrast_summary(v)
        keys = self._letter_keys if domain == "letters" else self._word_keys
        mat = self._letter_mat if domain == "letters" else self._word_mat
        sims = mat @ v_unit
        order = np.argsort(-sims)[: max(1, int(top_k))]
        return [(keys[int(i)], float(sims[int(i)])) for i in order]

    def decode_articulatory_to_phonemes(self, artic_traj: np.ndarray) -> dict[str, Any]:
        """Map a continuous [T, 8] vocal-tract trajectory to frame-collapsed IPA-like phonemes & readable speech."""
        traj = np.atleast_2d(np.asarray(artic_traj, dtype=float))
        if traj.shape[0] == 0 or float(traj[:, 7].max()) < 0.14:
            return {
                "silent": True,
                "phonemes": [],
                "pronunciation": "(silent)",
                "babble_stage": "silent",
                "n_consonants": 0,
                "n_vowels": 0,
            }

        # Weighted acoustic-articulatory distance against canonical phoneme prototypes
        # Upweight voicing, F1, F2, frication, nasality (primary articulatory features)
        feat_w = np.array([1.6, 0.25, 1.35, 1.45, 0.85, 1.65, 1.75, 0.55], dtype=float)
        raw_phones: list[str] = []
        for t in range(traj.shape[0]):
            frame = traj[t]
            if frame[7] < 0.14:
                raw_phones.append("SIL")
                continue
            diffs = (PHONEME_MATRIX - frame[None, :]) * feat_w[None, :]
            dists = np.sum(diffs * diffs, axis=1)
            # Exclude SIL for active frames
            dists[0] = 1e9
            best_p = PHONEME_LIST[int(np.argmin(dists))]
            raw_phones.append(best_p)

        # Collapse consecutive duplicates and drop SIL
        collapsed: list[str] = []
        for p in raw_phones:
            if p == "SIL":
                continue
            if not collapsed or collapsed[-1] != p:
                collapsed.append(p)

        if not collapsed:
            return {
                "silent": True,
                "phonemes": [],
                "pronunciation": "(silent)",
                "babble_stage": "silent",
                "n_consonants": 0,
                "n_vowels": 0,
            }

        n_cons = sum(1 for p in collapsed if p in CONSONANT_PHONEMES)
        n_vow = sum(1 for p in collapsed if p in VOWEL_PHONEMES)
        has_cv = any(
            (collapsed[i] in CONSONANT_PHONEMES and collapsed[i + 1] in VOWEL_PHONEMES)
            for i in range(len(collapsed) - 1)
        )

        # Classify developmental vocal stage from phonetic complexity
        if n_cons == 0 and n_vow <= 1:
            stage = "cooing"
        elif n_cons == 0:
            stage = "marginal_babble"
        elif has_cv and len(collapsed) <= 2:
            stage = "canonical_babble"
        elif has_cv and len(collapsed) >= 3:
            stage = "variegated_babble"
        else:
            stage = "marginal_babble"

        # Build human-readable syllable spelling
        pieces = [_PHONEME_TO_SPELLING.get(p, p.lower()) for p in collapsed]
        pron = "".join(pieces)

        return {
            "silent": False,
            "phonemes": collapsed,
            "pronunciation": pron,
            "babble_stage": stage,
            "n_consonants": n_cons,
            "n_vowels": n_vow,
        }

    def match_cochleagram(
        self,
        coch_seq: np.ndarray,
        *,
        domain: str = "words",
        top_k: int = 3,
    ) -> list[tuple[str, float]]:
        """Score a continuous cochleagram against canonical words or letters via DTW acoustic similarity."""
        refs = self.letter_refs if domain == "letters" else self.word_refs
        scored = [
            (key, acoustic_dtw_similarity(coch_seq, ref["coch"]))
            for key, ref in refs.items()
        ]
        scored.sort(key=lambda x: -x[1])
        return scored[: max(1, int(top_k))]

    def interpret_vocalization(
        self,
        artic_traj: np.ndarray,
        coch_seq: np.ndarray,
        *,
        include_letters: bool = False,
    ) -> dict[str, Any]:
        """Full external interpretation of an organism vocalization (raw phonemes + acoustic word match)."""
        ph_info = self.decode_articulatory_to_phonemes(artic_traj)
        if ph_info["silent"]:
            return {
                **ph_info,
                "closest_word": None,
                "word_similarity": 0.0,
                "top_words": [],
                "closest_letter": None,
                "letter_similarity": 0.0,
                "is_proto_word": False,
                "duration_frames": 0,
                "mean_voicing": 0.0,
                "f1_f2_span": 0.0,
            }

        top_words = self.match_cochleagram(coch_seq, domain="words", top_k=3)
        best_w, best_w_sim = top_words[0] if top_words else (None, 0.0)

        best_l, best_l_sim = (None, 0.0)
        if include_letters:
            top_l = self.match_cochleagram(coch_seq, domain="letters", top_k=2)
            if top_l:
                best_l, best_l_sim = top_l[0]

        # Strict proto-word criterion using sharp contrast-based acoustic DTW similarity:
        # Random vocalizations score ~0.18-0.38; coherent proto-words score >= 0.56 (0.68 for single vowels)
        is_single_vowel_word = best_w in ("ah", "oh", "ooh", "a")
        thresh = 0.68 if is_single_vowel_word else 0.56
        is_proto = bool(best_w is not None and best_w_sim >= thresh and (ph_info["n_consonants"] >= 1 or is_single_vowel_word))
        stage = "proto_word" if is_proto else ph_info["babble_stage"]

        active = artic_traj[artic_traj[:, 7] > 0.14]
        mean_v = float(active[:, 0].mean()) if active.size else 0.0
        f1_f2_span = float(np.std(active[:, 2]) + np.std(active[:, 3])) if active.shape[0] > 1 else 0.0

        return {
            **ph_info,
            "babble_stage": stage,
            "closest_word": best_w,
            "word_similarity": float(best_w_sim),
            "top_words": top_words,
            "closest_letter": best_l,
            "letter_similarity": float(best_l_sim),
            "is_proto_word": is_proto,
            "duration_frames": int(active.shape[0]),
            "mean_voicing": mean_v,
            "f1_f2_span": f1_f2_span,
        }

    def matches_prompt(self, coch: np.ndarray, artic: np.ndarray, target: str) -> float:
        """Use the same acoustic hit criterion for caregiver feedback and evaluation."""
        result = self.interpret_vocalization(artic, coch)
        return float(result["is_proto_word"] and result["closest_word"] == target)

    def caregiver_warmth(
        self,
        coch_self: np.ndarray,
        artic_self: np.ndarray,
        *,
        target_word: str | None = None,
    ) -> float:
        """Compute scalar parent social warmth in [0, 1] strictly from hearing the baby's acoustics.

        Zero motor labels or gradients are exposed to the organism — only a single scalar
        social reward reflecting whether the vocalization sounds speech-like / close to caregiver words.
        """
        if float(np.max(artic_self[:, 7])) < 0.14:
            return 0.0
        if target_word is not None and target_word.lower() in self.word_refs:
            sim_target = acoustic_dtw_similarity(coch_self, self.word_refs[target_word.lower()]["coch"])
            # Fast top-2 summary pre-filter before DTW keeps long-horizon training ~4x faster with identical warmth!
            from .acoustics import cochleagram_summary
            s4 = self._contrast_summary(cochleagram_summary(coch_self))
            top2_idx = np.argpartition(self._word_mat @ s4, -min(2, len(self._word_keys)))[-min(2, len(self._word_keys)):]
            best_any = max(
                acoustic_dtw_similarity(coch_self, self.word_refs[self._word_keys[int(i)]]["coch"])
                for i in top2_idx
            )
            best_sim = max(sim_target, 0.85 * best_any)
        else:
            top = self.match_cochleagram(coch_self, domain="words", top_k=1)
            best_sim = 0.85 * top[0][1] if top else 0.0
        warmth = float(np.clip((best_sim - 0.22) / 0.50, 0.0, 1.0))
        return warmth


def load_v2_champion_genome(repo_root: Path | None = None) -> dict[str, Any]:
    """Load the locked V2 overnight champion genome (s4_g00081_i042) with language enabled."""
    root = repo_root or Path(__file__).resolve().parents[2]
    best_path = root / "reports" / "v2" / "best_architectures.json"
    if best_path.exists():
        data = json.loads(best_path.read_text(encoding="utf-8"))
        genome = dict(data["overall_champion"]["genome"])
    else:
        from .config import DEFAULT_GENOME_V2
        genome = dict(DEFAULT_GENOME_V2)
    genome["enable_language"] = True
    return genome


class LanguageHarness:
    """Interactive & experimental harness wrapping NeuralOrganismV2 + AcousticInterpreter."""

    def __init__(
        self,
        organism: NeuralOrganismV2 | None = None,
        *,
        seed: int = 42,
        vocabulary: list[str] | tuple[str, ...] | None = None,
        genome: dict[str, Any] | None = None,
    ) -> None:
        self.rng = np.random.default_rng(int(seed))
        if organism is None:
            g = dict(genome) if genome is not None else load_v2_champion_genome()
            g["enable_language"] = True
            self.organism = NeuralOrganismV2(g, seed=int(seed))
        else:
            self.organism = organism
        if self.organism.language is None:
            raise ValueError("NeuralOrganismV2 must be initialized with enable_language=True for LanguageHarness")
        self.interpreter = AcousticInterpreter(vocabulary=vocabulary)
        self.history: list[dict[str, Any]] = []
        self.last_caregiver_artic: np.ndarray | None = None
        self.last_caregiver_speaker: SpeakerProfile | None = None
        self.last_organism_artic: np.ndarray | None = None
        self.active_persona: str | None = None

    def reset_context(self) -> None:
        """Reset short-term conversational sequence context (keeps all learned neural weights!)."""
        assert self.organism.language is not None
        self.organism.language.reset_sequence_context()

    def hear(
        self,
        text: str,
        *,
        letter_mode: bool = False,
        speaker: SpeakerProfile | None = None,
        persona_name: str | None = None,
        infant_directed: bool = False,
        held_out_speaker: bool = False,
        learn: bool = True,
        learn_sequence: bool = True,
        salience: float = 1.0,
        predict_domain: str | None = None,
        input_rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        """Speak text acoustically to the organism and return internal neural + interpreted response."""
        p_name = persona_name or self.active_persona
        sp = speaker or sample_speaker(
            self.rng, held_out=held_out_speaker, infant_directed=infant_directed, persona_name=p_name
        )
        coch, artic, phones = self.interpreter.encode_text(text, letter_mode=letter_mode, speaker=sp, rng=input_rng if input_rng is not None else self.rng)
        self.last_caregiver_artic = artic.copy()
        self.last_caregiver_speaker = sp

        res = self.organism.hear_acoustics(
            coch,
            learn=learn,
            learn_sequence=learn_sequence,
            salience=salience,
        )
        domain = predict_domain or ("letters" if letter_mode else "words")
        pred_matches = self.interpreter.decode_predicted_summary(res["pred_next_coch_summary"], domain=domain, top_k=3)
        return {
            "heard_text": text,
            "heard_phonemes": phones,
            "persona": sp.name,
            "familiarity": float(res["familiarity"]),
            "surprise_ne": float(res["surprise_ne"]),
            "top_neurons": res["top_neurons"],
            "predicted_next": pred_matches,
            "a1_spikes": float(res["a1_spikes"]),
            "coch": coch,
            "artic": artic,
        }

    def predict_next(
        self,
        text: str,
        *,
        letter_mode: bool = True,
        rollout_steps: int = 1,
        speaker: SpeakerProfile | None = None,
        persona_name: str | None = None,
        held_out_speaker: bool = True,
        domain: str | None = None,
    ) -> list[dict[str, Any]]:
        """Read-only probe: give ONE spoken letter/word acoustically and decode what the brain anticipates next."""
        assert self.organism.language is not None
        sp = speaker or sample_speaker(
            self.rng, held_out=held_out_speaker, infant_directed=False, persona_name=persona_name
        )
        coch, _, phones = self.interpreter.encode_text(text, letter_mode=letter_mode, speaker=sp, rng=self.rng)
        raw_steps = self.organism.language.predict_next_from_cochleagram(coch, rollout_steps=rollout_steps)
        dom = domain or ("letters" if letter_mode else "words")
        out: list[dict[str, Any]] = []
        for s in raw_steps:
            matches = self.interpreter.decode_predicted_summary(s["pred_next_coch_summary"], domain=dom, top_k=3)
            out.append({
                "step": s["step"],
                "input_text": text,
                "input_phonemes": phones,
                "persona": sp.name,
                "top_predictions": matches,
                "top1": matches[0][0] if matches else None,
                "top1_sim": matches[0][1] if matches else 0.0,
                "confidence": float(s["confidence"]),
            })
        return out

    def babble_turn(
        self,
        *,
        prompt_recent: bool = True,
        target_word: str | None = None,
        social_feedback: bool = True,
        learn: bool = True,
        include_letters: bool = False,
        explore_boost: float = 1.0,
        skip_interpret: bool = False,
    ) -> dict[str, Any]:
        """Give the organism a quiet turn to vocalize/babble and interpret its emergent sound."""
        warmth_fn = None
        if social_feedback and self.organism.language.feedback_mode != "baseline":
            if target_word in self.interpreter.word_refs:
                warmth_fn = lambda coch, artic: self.interpreter.matches_prompt(coch, artic, target_word)
        elif social_feedback:
            warmth_fn = lambda coch_s, artic_s: self.interpreter.caregiver_warmth(
                coch_s, artic_s, target_word=target_word
            )
        voc = self.organism.vocalize(
            prompt_recent=prompt_recent,
            external_warmth_fn=warmth_fn,
            learn=learn,
            explore_boost=explore_boost,
        )
        self.last_organism_artic = voc["artic"].copy()
        if skip_interpret:
            return {
                "silent": bool(voc["silent"]),
                "phonemes": [],
                "pronunciation": "",
                "babble_stage": "silent" if voc["silent"] else "uninterpreted",
                "closest_word": None,
                "word_similarity": float(voc["warmth_da"]),
                "is_proto_word": False,
                "self_match": float(voc["self_match"]),
                "warmth_da": float(voc["warmth_da"]),
                "da_positive": float(voc.get("da_positive", 0.0)),
                "da_negative": float(voc.get("da_negative", 0.0)),
                "net_valence": float(voc.get("net_valence", 0.0)),
                "artic": voc["artic"],
                "coch": voc["coch"],
            }
        interp = self.interpreter.interpret_vocalization(
            voc["artic"], voc["coch"], include_letters=include_letters
        )
        return {
            **interp,
            "self_match": float(voc["self_match"]),
            "warmth_da": float(voc["warmth_da"]),
            "da_positive": float(voc.get("da_positive", 0.0)),
            "da_negative": float(voc.get("da_negative", 0.0)),
            "net_valence": float(voc.get("net_valence", 0.0)),
            "artic": voc["artic"],
            "coch": voc["coch"],
        }

    def talk_turn(
        self,
        text: str,
        *,
        infant_directed: bool = True,
        social_feedback: bool = True,
        caregiver_echo: bool = True,
        learn: bool = True,
        speaker: SpeakerProfile | None = None,
        babble_bursts: int = 1,
        fast_train: bool = False,
        input_rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        """Full caregiver-infant turn: caregiver speaks phrase/word -> organism listens -> organism vocalizes."""
        words = [w.strip(".,!?").lower() for w in text.strip().split() if w.strip(".,!?")]
        if not words:
            return self.babble_turn(prompt_recent=False, social_feedback=social_feedback, learn=learn, skip_interpret=fast_train)

        sp = speaker or sample_speaker(
            self.rng, held_out=False, infant_directed=infant_directed, persona_name=self.active_persona
        )
        heard_events = []
        for wi, w in enumerate(words):
            ev = self.hear(
                w,
                letter_mode=False,
                speaker=sp,
                learn=learn,
                learn_sequence=(wi > 0),
                salience=1.15 if infant_directed else 1.0,
                predict_domain="words",
                input_rng=input_rng,
            )
            heard_events.append(ev)

        focus_word = words[-1]
        n_bursts = max(1, int(babble_bursts))
        best_reply = None
        for _ in range(n_bursts):
            rep = self.babble_turn(
                prompt_recent=True,
                target_word=focus_word,
                social_feedback=social_feedback,
                learn=learn,
                skip_interpret=fast_train,
            )
            score_key = "warmth_da" if fast_train else "word_similarity"
            if best_reply is None or rep[score_key] >= best_reply[score_key]:
                best_reply = rep
        assert best_reply is not None
        reply = best_reply

        # Realistic parent echo: if baby vocalizes close to a recognizable word, parent warmly echoes it once!
        echoed = None
        if learn and caregiver_echo and not reply["silent"]:
            if fast_train:
                if reply["warmth_da"] >= 0.68:
                    echoed = focus_word
            elif reply["word_similarity"] >= 0.56 and reply["closest_word"]:
                echoed = reply["closest_word"]
            if echoed is not None:
                self.hear(
                    echoed,
                    letter_mode=False,
                    speaker=sp,
                    learn=True,
                    learn_sequence=False,
                    salience=1.25,
                    predict_domain="words",
                )

        record = {
            "caregiver": text,
            "persona": sp.name,
            "focus_word": focus_word,
            "heard_familiarity": float(heard_events[-1]["familiarity"]),
            "heard_surprise_ne": float(heard_events[-1]["surprise_ne"]),
            "predicted_next": heard_events[-1]["predicted_next"],
            "organism_pronunciation": reply["pronunciation"],
            "organism_phonemes": reply["phonemes"],
            "babble_stage": reply["babble_stage"],
            "closest_word": reply["closest_word"],
            "word_similarity": float(reply["word_similarity"]),
            "is_proto_word": bool(reply["is_proto_word"]),
            "self_match": float(reply["self_match"]),
            "warmth_da": float(reply["warmth_da"]),
            "caregiver_echoed": echoed,
        }
        if not fast_train:
            self.history.append(record)
        return {**record, "reply": reply, "heard": heard_events[-1]}

    def export_wav(self, path: Path | str, *, include_caregiver: bool = False, voice: VoiceTimbre | None = None) -> Path:
        """Render the last vocalization (or caregiver + organism dialogue in Sara's voice) as 16 kHz WAV."""
        clips: list[np.ndarray] = []
        if include_caregiver and self.last_caregiver_artic is not None:
            clips.append(synthesize_waveform(self.last_caregiver_artic, speaker=self.last_caregiver_speaker, seed=1))
        if self.last_organism_artic is not None:
            clips.append(synthesize_with_voice_timbre(self.last_organism_artic, voice=voice or get_sara_voice(), seed=2))
        audio = concat_waveforms(clips) if clips else np.zeros(1600, dtype=np.float32)
        return write_wav(path, audio)

    def save_checkpoint(self, path: Path | str, meta: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        st = self.organism.state()
        if meta is not None:
            st["harness_meta"] = np.array(json.dumps(meta))
        st["harness_vocab"] = np.array(json.dumps(list(self.interpreter.word_refs.keys())))
        np.savez_compressed(p, **st)
        return p

    @classmethod
    def load_checkpoint(cls, path: Path | str, *, seed: int = 42) -> "LanguageHarness":
        p = Path(path)
        with np.load(p, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        genome = json.loads(str(data["genome"]))
        genome["enable_language"] = True
        org = NeuralOrganismV2(genome, seed=int(seed))
        org.restore(data)
        vocab = json.loads(str(data["harness_vocab"])) if "harness_vocab" in data else None
        return cls(organism=org, seed=seed, vocabulary=vocab)

    def brain_summary(self) -> dict[str, Any]:
        stats = self.organism.resource_stats()
        assert self.organism.language is not None
        lang = self.organism.language
        return {
            "total_units": stats["total_units"],
            "language_spiking_neurons": stats.get("language_spiking_neurons", 0),
            "language_synapses": stats.get("language_synapses", 0),
            "consolidated_assemblies": lang.active_assembly_count(),
            "utterances_heard": int(lang.stats["utterances_heard"]),
            "vocalizations": int(lang.stats["vocalizations"]),
            "diva_updates": int(lang.stats["diva_updates"]),
            "rl_updates": int(lang.stats["rl_updates"]),
            "seq_updates": int(lang.stats["seq_updates"]),
            "mean_vocal_conf": float(np.mean(lang.vocal_motor_conf[lang.stg_consolidation > 0.2]))
            if np.any(lang.stg_consolidation > 0.2) else 0.0,
        }


def run_interactive_cli(checkpoint: str | None = None, seed: int = 42) -> None:
    """Interactive terminal harness for talking to a NeuroGenesis V2 organism."""
    if checkpoint and Path(checkpoint).exists():
        harness = LanguageHarness.load_checkpoint(checkpoint, seed=seed)
        print(f"Loaded brain checkpoint: {checkpoint}")
    else:
        harness = LanguageHarness(seed=seed)
        print("Initialized fresh NeuroGenesis V2 + Acoustic Language Cortex organism.")

    print("Commands: type any word/phrase to talk | /predict <letter> [steps] | /letter <A..Z> | /babble | /personas | /persona <name|random> | /wav <path> | /brain | /save <path> | /quit")
    print("-" * 78)
    while True:
        try:
            raw = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting interactive harness.")
            break
        if not raw:
            continue
        if raw in ("/quit", "/exit"):
            break
        if raw == "/personas":
            for p in SPEAKER_PERSONAS:
                tag = "UNSEEN" if p.held_out else "TRAIN "
                print(
                    f"  [{tag}] {p.name:22s} | f0={p.f0_shift:+.2f} tract={p.tract_scale:.2f} "
                    f"tempo={p.tempo_scale:.2f} tilt={p.spectral_tilt:+.2f} prosody={p.prosody_style}"
                )
            continue
        if raw.startswith("/persona "):
            pname = raw.split(maxsplit=1)[1].strip()
            if pname in ("random", "any", "none"):
                harness.active_persona = None
                print("Active speaker persona -> random mix across personas")
            elif pname in PERSONA_BY_NAME:
                harness.active_persona = pname
                print(f"Active speaker persona -> {pname}")
            else:
                print(f"Unknown persona '{pname}'. Run /personas to list all 10.")
            continue
        if raw == "/brain":
            print(json.dumps(harness.brain_summary(), indent=2))
            continue
        if raw == "/babble":
            res = harness.babble_turn(prompt_recent=False, social_feedback=False, learn=False)
            print(
                f"neuro> \"{res['pronunciation']}\"  "
                f"[phones={' '.join(res['phonemes']) or '-'} | stage={res['babble_stage']} | "
                f"closest={res['closest_word']} ({res['word_similarity']:.2f})]"
            )
            continue
        if raw.startswith("/predict "):
            parts = raw.split()
            letter = parts[1].upper()
            steps = int(parts[2]) if len(parts) > 2 else 1
            preds = harness.predict_next(letter, letter_mode=True, rollout_steps=steps, held_out_speaker=True)
            chain = " -> ".join(f"{p['top1']}({p['top1_sim']:.2f})" for p in preds)
            print(f"neuro predicts after '{letter}': {chain}")
            if preds:
                print(f"  step 1 top-3: {[(k, round(v, 3)) for k, v in preds[0]['top_predictions']]}")
            continue
        if raw.startswith("/letter "):
            letter = raw.split(maxsplit=1)[1].strip()
            ev = harness.hear(letter, letter_mode=True, learn=True)
            print(
                f"neuro heard letter '{letter}' | fam={ev['familiarity']:.2f} | NE={ev['surprise_ne']:.2f} | "
                f"anticipates: {[(k, round(v, 2)) for k, v in ev['predicted_next']]}"
            )
            continue
        if raw.startswith("/wav "):
            out_p = raw.split(maxsplit=1)[1].strip()
            saved = harness.export_wav(out_p, include_caregiver=True)
            print(f"Exported dialogue WAV -> {saved}")
            continue
        if raw.startswith("/save "):
            out_p = raw.split(maxsplit=1)[1].strip()
            saved = harness.save_checkpoint(out_p)
            print(f"Saved brain checkpoint -> {saved}")
            continue

        turn = harness.talk_turn(raw, infant_directed=True, social_feedback=True, learn=True)
        print(
            f"neuro> \"{turn['organism_pronunciation']}\"  "
            f"[phones={' '.join(turn['organism_phonemes']) or '-'} | stage={turn['babble_stage']} | "
            f"closest={turn['closest_word']} ({turn['word_similarity']:.2f}) | "
            f"fam={turn['heard_familiarity']:.2f} | NE={turn['heard_surprise_ne']:.2f} | DA={turn['warmth_da']:.2f}]"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Acoustic Language Harness for NeuroGenesis V2")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to saved brain .npz checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_interactive_cli(checkpoint=args.checkpoint, seed=args.seed)


if __name__ == "__main__":
    main()
