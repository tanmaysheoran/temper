"""Long-Run Simulation Suite for NeuroGenesis V2 Acoustic Language Cortex (9th Brain Region).

Runs two comprehensive, multi-persona acoustic developmental experiments with controls,
checkpoints, playable 16 kHz WAV audio recordings, figures, and a Markdown scientific report:

  Experiment 1 (Alphabet):
    - 10 realistic human speaker personas (7 training personas + 3 disjoint unseen test personas)
    - Zero tokenization, zero backprop, zero letter labels sent to the brain
    - 500 full alphabet cycles (~13,000 spoken letters, ~140,000+ spiking A1 ticks)
    - Tracks Top-1 / Top-3 next-letter prediction on unseen speakers, multi-step inner
      recitation, per-persona robustness, plus shuffled-order & no-plasticity controls.

  Experiment 2 (Talking Words Like to a Human Baby):
    - Continues from the trained Exp 1 brain (testing continual development + alphabet retention)
    - 4,500 interactive caregiver-infant turns (~10,000+ vocalizations) across 7 caregiver personas
    - Compares Talked-To (interactive social warmth) vs Intrinsic-Only (listening + self-hearing
      only, zero parent reward) vs Babble-Only Control (unexposed silent world)
    - Probes spontaneous quiet-time speech, unseen-persona conversation, emergent proto-words,
      developmental babble stage progression, and exports playable WAV timelines.

Usage:
  .venv/bin/python -m ng.v2.language_experiments
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .acoustics import (
    ALPHABET_LETTERS,
    SPEAKER_PERSONAS,
    TRAIN_PERSONAS,
    UNSEEN_PERSONAS,
    concat_waveforms,
    sample_speaker,
    synthesize_utterance,
    synthesize_waveform,
    write_wav,
)
from .config import DEFAULT_GENOME_V2
from .language_harness import LanguageHarness, load_v2_champion_genome
from .organism import NeuralOrganismV2

BABY_VOCAB: tuple[str, ...] = (
    "mama", "dada", "baba", "hi", "no", "yes", "bye", "hot", "cool", "up", "more", "good",
)
BABY_PHRASES: tuple[str, ...] = (
    "hi mama", "hi dada", "mama hi", "bye bye", "no no", "too hot", "so cool", "good job", "more up", "hi baba",
)


def _eval_alphabet(harness: LanguageHarness, personas: tuple[Any, ...], repeats: int = 1) -> dict[str, Any]:
    """Evaluate single-letter acoustic next-letter prediction across a persona pool (read-only)."""
    top1 = 0
    top3 = 0
    total = 0
    conf_sum = 0.0
    per_persona: dict[str, dict[str, float]] = {}
    confusion = np.zeros((26, 26), dtype=int)
    per_transition: dict[str, dict[str, Any]] = {}

    for p in personas:
        p_t1 = p_t3 = p_tot = 0
        for _ in range(repeats):
            for i in range(25):
                ch = ALPHABET_LETTERS[i]
                nxt = ALPHABET_LETTERS[i + 1]
                pred = harness.predict_next(ch, letter_mode=True, persona_name=p.name, rollout_steps=1)[0]
                t1 = pred["top1"]
                top3_keys = [k for k, _ in pred["top_predictions"]]
                hit1 = int(t1 == nxt)
                hit3 = int(nxt in top3_keys)
                top1 += hit1
                top3 += hit3
                total += 1
                p_t1 += hit1
                p_t3 += hit3
                p_tot += 1
                conf_sum += float(pred["top1_sim"])
                if t1 in ALPHABET_LETTERS:
                    confusion[i, ALPHABET_LETTERS.index(t1)] += 1
                tr_key = f"{ch}->{nxt}"
                entry = per_transition.setdefault(tr_key, {"hits": 0, "total": 0, "preds": []})
                entry["hits"] += hit1
                entry["total"] += 1
                if len(entry["preds"]) < 6:
                    entry["preds"].append(t1)
        per_persona[p.name] = {
            "top1": p_t1 / max(1, p_tot),
            "top3": p_t3 / max(1, p_tot),
            "held_out": bool(p.held_out),
        }

    # Check unique self-organized lead STG assemblies across the 26 letters (canonical probe)
    assert harness.organism.language is not None
    lang = harness.organism.language
    leads = []
    for ch in ALPHABET_LETTERS:
        coch, _, _ = harness.interpreter.encode_text(ch, letter_mode=True)
        aud, _, _ = lang._extract_auditory_repr(coch, learn_a1=False)
        z, idx, _ = lang._activate_stg(aud, recruit_novel=False)
        leads.append(int(idx[int(np.argmax(z[idx]))]) if idx.size else -1)

    return {
        "top1": top1 / max(1, total),
        "top3": top3 / max(1, total),
        "mean_pred_sim": conf_sum / max(1, total),
        "unique_lead_assemblies": len(set(x for x in leads if x >= 0)),
        "consolidated_units": lang.active_assembly_count(),
        "per_persona": per_persona,
        "confusion": confusion.tolist(),
        "per_transition": {
            k: {"acc": v["hits"] / max(1, v["total"]), "sample_preds": v["preds"]}
            for k, v in per_transition.items()
        },
    }


def _eval_recitation(harness: LanguageHarness, starts: tuple[str, ...] = ("A", "H", "M", "O", "V"), steps: int = 5) -> list[dict[str, Any]]:
    """Probe autonomous multi-step inner recitation given ONE spoken letter from an unseen persona."""
    out = []
    for idx, ch in enumerate(starts):
        p = UNSEEN_PERSONAS[idx % len(UNSEEN_PERSONAS)]
        roll = harness.predict_next(ch, letter_mode=True, persona_name=p.name, rollout_steps=steps)
        start_i = ALPHABET_LETTERS.index(ch)
        expected = [ALPHABET_LETTERS[start_i + k + 1] for k in range(steps) if start_i + k + 1 < 26]
        predicted = [r["top1"] for r in roll[: len(expected)]]
        exact_steps = sum(1 for a, b in zip(expected, predicted) if a == b)
        out.append({
            "start": ch,
            "persona": p.name,
            "expected": expected,
            "predicted": predicted,
            "step_matches": exact_steps,
            "total_steps": len(expected),
        })
    return out


def run_experiment1_alphabet(
    *,
    n_cycles: int = 500,
    seed: int = 2026,
    out_dir: Path,
    ckpt_dir: Path,
) -> tuple[LanguageHarness, dict[str, Any]]:
    """Run Experiment 1: Long multi-persona acoustic alphabet learning & next-letter prediction."""
    t0 = time.time()
    print(f"\n=== EXPERIMENT 1: ACOUSTIC ALPHABET LEARNING ({n_cycles} cycles, 10 personas) ===")
    genome = load_v2_champion_genome()
    harness = LanguageHarness(seed=seed, genome=genome)

    # Export a reference WAV showing all 10 personas speaking the letter "A"
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    persona_clips = []
    demo_rng = np.random.default_rng(seed + 99)
    for p in SPEAKER_PERSONAS:
        sp = sample_speaker(demo_rng, persona_name=p.name)
        _, artic, _ = synthesize_utterance("A", letter_mode=True, speaker=sp, rng=demo_rng)
        persona_clips.append(synthesize_waveform(artic, speaker=sp, seed=1))
    write_wav(audio_dir / "exp1_10_personas_letter_A.wav", concat_waveforms(persona_clips, gap_ms=220.0))

    # Dynamically space evaluation checkpoints cleanly for both short and long horizons
    base_pts = [0, 10, 25, 50, 100, 200, 350, 600, 1000, 1500, 2000, 2500, 3000, n_cycles]
    eval_points = sorted({ep for ep in base_pts if ep <= n_cycles})
    trajectory: list[dict[str, Any]] = []

    def _record(cycle: int) -> None:
        tr = _eval_alphabet(harness, TRAIN_PERSONAS, repeats=1)
        un = _eval_alphabet(harness, UNSEEN_PERSONAS, repeats=2)
        snap = {
            "cycle": cycle,
            "utterances_heard": int(harness.organism.language.stats["utterances_heard"]),  # type: ignore[union-attr]
            "train_top1": tr["top1"],
            "train_top3": tr["top3"],
            "unseen_top1": un["top1"],
            "unseen_top3": un["top3"],
            "unique_lead_assemblies": un["unique_lead_assemblies"],
            "consolidated_units": un["consolidated_units"],
        }
        trajectory.append(snap)
        print(
            f"  [Exp1 cycle {cycle:3d}/{n_cycles}] heard={snap['utterances_heard']:5d} | "
            f"Train7 top1={snap['train_top1']:.3f} top3={snap['train_top3']:.3f} | "
            f"Unseen3 top1={snap['unseen_top1']:.3f} top3={snap['unseen_top3']:.3f} | "
            f"assemblies={snap['unique_lead_assemblies']}/26 ({snap['consolidated_units']} units)"
        )

    _record(0)
    rng = np.random.default_rng(seed + 1)
    for ep in range(1, n_cycles + 1):
        harness.reset_context()
        # Mix consistent-speaker alphabet runs AND speaker-switching runs (like parents taking turns!)
        if ep % 3 == 0:
            # Random speaker switch mid-alphabet forces speaker-invariant transition learning!
            for ch in ALPHABET_LETTERS:
                p = TRAIN_PERSONAS[int(rng.integers(len(TRAIN_PERSONAS)))]
                harness.hear(ch, letter_mode=True, persona_name=p.name, learn=True, learn_sequence=True)
        else:
            p = TRAIN_PERSONAS[(ep - 1) % len(TRAIN_PERSONAS)]
            # Occasionally start mid-alphabet (random slice) so transitions don't rely on starting at A
            start_idx = 0 if (ep % 4 != 0) else int(rng.integers(0, 18))
            for ch in ALPHABET_LETTERS[start_idx:]:
                harness.hear(ch, letter_mode=True, persona_name=p.name, learn=True, learn_sequence=True)

        if ep in eval_points:
            _record(ep)

    # Final rich evaluation across all 10 personas (repeats=3 for tight estimates)
    final_train = _eval_alphabet(harness, TRAIN_PERSONAS, repeats=3)
    final_unseen = _eval_alphabet(harness, UNSEEN_PERSONAS, repeats=4)
    recitations = _eval_recitation(harness, starts=("A", "F", "H", "M", "O", "U"), steps=5)

    # Controls: (1) Shuffled-order control (120 cycles), (2) Plasticity-disabled control
    ctrl_shuf = LanguageHarness(seed=seed + 101, genome=genome)
    shuf_rng = np.random.default_rng(seed + 202)
    for ep in range(120):
        ctrl_shuf.reset_context()
        p = TRAIN_PERSONAS[ep % len(TRAIN_PERSONAS)]
        order = list(ALPHABET_LETTERS)
        shuf_rng.shuffle(order)
        for ch in order:
            ctrl_shuf.hear(ch, letter_mode=True, persona_name=p.name, learn=True, learn_sequence=True)
    shuf_unseen = _eval_alphabet(ctrl_shuf, UNSEEN_PERSONAS, repeats=2)

    org_noplast = NeuralOrganismV2(genome, seed=seed + 303, interventions={"disable_plasticity": True})
    ctrl_noplast = LanguageHarness(organism=org_noplast, seed=seed + 303)
    for ep in range(25):
        ctrl_noplast.reset_context()
        p = TRAIN_PERSONAS[ep % len(TRAIN_PERSONAS)]
        for ch in ALPHABET_LETTERS:
            ctrl_noplast.hear(ch, letter_mode=True, persona_name=p.name, learn=True, learn_sequence=True)
    noplast_unseen = _eval_alphabet(ctrl_noplast, UNSEEN_PERSONAS, repeats=1)

    ckpt_path = harness.save_checkpoint(
        ckpt_dir / "exp1_alphabet_brain.npz",
        meta={"experiment": "exp1_alphabet", "cycles": n_cycles, "seed": seed},
    )

    elapsed = time.time() - t0
    results = {
        "experiment": "exp1_alphabet",
        "seed": seed,
        "cycles": n_cycles,
        "elapsed_sec": round(elapsed, 2),
        "checkpoint": str(ckpt_path),
        "personas": [
            {
                "name": p.name, "held_out": p.held_out, "f0_shift": p.f0_shift,
                "tract_scale": p.tract_scale, "tempo_scale": p.tempo_scale,
                "prosody_style": p.prosody_style, "spectral_tilt": p.spectral_tilt,
            }
            for p in SPEAKER_PERSONAS
        ],
        "brain_summary": harness.brain_summary(),
        "trajectory": trajectory,
        "final_train7": final_train,
        "final_unseen3": final_unseen,
        "inner_recitations": recitations,
        "controls": {
            "chance_top1": 1.0 / 26.0,
            "chance_top3": 3.0 / 26.0,
            "shuffled_order_unseen3_top1": shuf_unseen["top1"],
            "shuffled_order_unseen3_top3": shuf_unseen["top3"],
            "no_plasticity_unseen3_top1": noplast_unseen["top1"],
            "no_plasticity_unseen3_top3": noplast_unseen["top3"],
        },
    }
    (out_dir / "exp1_alphabet_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(
        f"  Exp 1 DONE in {elapsed:.1f}s | Train7: top1={final_train['top1']:.3f} top3={final_train['top3']:.3f} | "
        f"Unseen3: top1={final_unseen['top1']:.3f} top3={final_unseen['top3']:.3f} | "
        f"Shuffled Ctrl: top1={shuf_unseen['top1']:.3f} | Saved -> {ckpt_path}"
    )
    return harness, results


def _probe_baby_conversation(harness: LanguageHarness, vocab: tuple[str, ...]) -> dict[str, Any]:
    """Evaluate organism's vocal replies to unseen personas + spontaneous quiet-time speech (read-only)."""
    prompted_rows = []
    stage_counts: Counter[str] = Counter()
    sims = []
    exact_word_hits = 0
    proto_hits = 0

    for idx, w in enumerate(vocab):
        p = UNSEEN_PERSONAS[idx % len(UNSEEN_PERSONAS)]
        harness.active_persona = p.name
        turn = harness.talk_turn(w, infant_directed=True, social_feedback=False, caregiver_echo=False, learn=False)
        stage_counts[turn["babble_stage"]] += 1
        sims.append(float(turn["word_similarity"]))
        matched_target = bool(turn["closest_word"] == w and turn["is_proto_word"])
        exact_word_hits += int(matched_target)
        proto_hits += int(turn["is_proto_word"])
        prompted_rows.append({
            "prompt": w,
            "persona": p.name,
            "pronunciation": turn["organism_pronunciation"],
            "phonemes": turn["organism_phonemes"],
            "stage": turn["babble_stage"],
            "closest_word": turn["closest_word"],
            "similarity": round(float(turn["word_similarity"]), 4),
            "is_proto_word": bool(turn["is_proto_word"]),
            "matched_prompt_word": matched_target,
            "self_match": round(float(turn["self_match"]), 4),
        })

    # Spontaneous quiet-time vocalizations (ZERO prompt — tests if baby initiates speech on its own!)
    spontaneous_rows = []
    spont_sims = []
    spont_protos = 0
    for _ in range(16):
        rep = harness.babble_turn(prompt_recent=False, social_feedback=False, learn=False)
        spont_sims.append(float(rep["word_similarity"]))
        spont_protos += int(rep["is_proto_word"])
        spontaneous_rows.append({
            "pronunciation": rep["pronunciation"],
            "phonemes": rep["phonemes"],
            "stage": rep["babble_stage"],
            "closest_word": rep["closest_word"],
            "similarity": round(float(rep["word_similarity"]), 4),
            "is_proto_word": bool(rep["is_proto_word"]),
        })

    harness.active_persona = None
    return {
        "prompted_mean_sim": float(np.mean(sims)) if sims else 0.0,
        "prompted_proto_rate": proto_hits / max(1, len(vocab)),
        "prompted_exact_word_rate": exact_word_hits / max(1, len(vocab)),
        "spontaneous_mean_sim": float(np.mean(spont_sims)) if spont_sims else 0.0,
        "spontaneous_proto_rate": spont_protos / max(1, len(spontaneous_rows)),
        "stage_counts": dict(stage_counts),
        "prompted_samples": prompted_rows,
        "spontaneous_samples": spontaneous_rows,
    }


def run_experiment2_baby_talk(
    exp1_ckpt: Path,
    *,
    n_turns: int = 4500,
    seed: int = 2026,
    out_dir: Path,
    ckpt_dir: Path,
) -> tuple[LanguageHarness, dict[str, Any]]:
    """Run Experiment 2: Long infant-directed baby-talk simulation + Intrinsic-Only & Unexposed Controls."""
    t0 = time.time()
    print(f"\n=== EXPERIMENT 2: INFANT-DIRECTED BABY TALK ({n_turns} turns, 10 personas, 12 words) ===")
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    # 1. Primary organism: continues directly from Exp 1 Alphabet Brain!
    baby = LanguageHarness.load_checkpoint(exp1_ckpt, seed=seed + 10)
    baby.interpreter.set_vocabulary(list(BABY_VOCAB))

    # 2. Intrinsic-Only Condition: hears the exact same caregiver speech, ZERO parent social warmth DA!
    baby_intrinsic = LanguageHarness.load_checkpoint(exp1_ckpt, seed=seed + 20)
    baby_intrinsic.interpreter.set_vocabulary(list(BABY_VOCAB))

    # 3. Unexposed Babble-Only Control: identical brain, babbles the same amount, NEVER hears caregiver speech!
    ctrl_unexposed = LanguageHarness.load_checkpoint(exp1_ckpt, seed=seed + 30)
    ctrl_unexposed.interpreter.set_vocabulary(list(BABY_VOCAB))

    base_t = [0, 200, 600, 1500, 3000, 5000, 8000, 12000, 16000, 20000, 25000, n_turns]
    eval_points = sorted({t for t in base_t if t <= n_turns})
    trajectory: list[dict[str, Any]] = []
    stage_wav_clips: dict[str, list[np.ndarray]] = {"early": [], "mid": [], "late": []}

    def _snapshot(turn: int) -> None:
        p_main = _probe_baby_conversation(baby, BABY_VOCAB)
        p_intr = _probe_baby_conversation(baby_intrinsic, BABY_VOCAB)
        p_ctrl = _probe_baby_conversation(ctrl_unexposed, BABY_VOCAB)
        row = {
            "turn": turn,
            "vocalizations": int(baby.organism.language.stats["vocalizations"]),  # type: ignore[union-attr]
            "main_prompted_sim": p_main["prompted_mean_sim"],
            "main_proto_rate": p_main["prompted_proto_rate"],
            "main_exact_rate": p_main["prompted_exact_word_rate"],
            "main_spont_sim": p_main["spontaneous_mean_sim"],
            "main_spont_proto_rate": p_main["spontaneous_proto_rate"],
            "main_stages": p_main["stage_counts"],
            "intrinsic_prompted_sim": p_intr["prompted_mean_sim"],
            "intrinsic_proto_rate": p_intr["prompted_proto_rate"],
            "intrinsic_spont_sim": p_intr["spontaneous_mean_sim"],
            "unexposed_spont_sim": p_ctrl["spontaneous_mean_sim"],
            "unexposed_proto_rate": p_ctrl["spontaneous_proto_rate"],
            "sample_prompted": p_main["prompted_samples"][:6],
            "sample_spontaneous": p_main["spontaneous_samples"][:5],
        }
        trajectory.append(row)
        samples_str = ", ".join(f"{s['prompt']}->'{s['pronunciation']}'({s['similarity']:.2f})" for s in p_main["prompted_samples"][:4])
        print(
            f"  [Exp2 turn {turn:4d}/{n_turns}] "
            f"TalkedTo sim={p_main['prompted_mean_sim']:.3f} proto={p_main['prompted_proto_rate']:.2f} "
            f"spont={p_main['spontaneous_mean_sim']:.3f} | "
            f"IntrinsicOnly={p_intr['prompted_mean_sim']:.3f} | "
            f"UnexposedCtrl={p_ctrl['spontaneous_mean_sim']:.3f} | {samples_str}"
        )

    _snapshot(0)
    rng = np.random.default_rng(seed + 77)

    # Record a few early raw babble clips right near turn 1..15
    for turn in range(1, n_turns + 1):
        # Pick caregiver persona (all 7 training personas take turns talking to the baby!)
        persona = TRAIN_PERSONAS[int(rng.integers(len(TRAIN_PERSONAS)))]
        # Mix single-word warm repetition (80%) and short 2-word infant-directed phrases (20%)
        if rng.random() < 0.80:
            # Slightly higher early frequency on classic infant words (mama/dada/baba/hi/no/hot)
            if turn < n_turns // 3 and rng.random() < 0.55:
                utt = BABY_VOCAB[int(rng.integers(6))]
            else:
                utt = BABY_VOCAB[int(rng.integers(len(BABY_VOCAB)))]
        else:
            utt = BABY_PHRASES[int(rng.integers(len(BABY_PHRASES)))]

        # 1. Primary Talked-To Baby (interactive caregiver speech + warm social contingency)
        baby.active_persona = persona.name
        t_main = baby.talk_turn(
            utt, infant_directed=True, social_feedback=True, caregiver_echo=True, learn=True,
            babble_bursts=2, fast_train=True,
        )
        # Periodic solitary "crib babbling" (no prompt, pure self-practice from internal Slow Memory!)
        if turn % 5 == 0:
            baby.babble_turn(prompt_recent=False, social_feedback=False, learn=True, skip_interpret=True)

        # Capture audio timeline clips at Early / Mid stages
        if turn in (5, 10, 15, 20, 25):
            stage_wav_clips["early"].append(synthesize_waveform(t_main["reply"]["artic"], seed=turn))
        elif turn in (n_turns // 3, n_turns // 3 + 5, n_turns // 3 + 10, n_turns // 3 + 15):
            stage_wav_clips["mid"].append(synthesize_waveform(t_main["reply"]["artic"], seed=turn))

        # 2. Intrinsic-Only Baby (same caregiver speech, ZERO parent warmth reward!)
        baby_intrinsic.active_persona = persona.name
        baby_intrinsic.talk_turn(
            utt, infant_directed=True, social_feedback=False, caregiver_echo=False, learn=True,
            babble_bursts=2, fast_train=True,
        )
        if turn % 5 == 0:
            baby_intrinsic.babble_turn(prompt_recent=False, social_feedback=False, learn=True, skip_interpret=True)

        # 3. Unexposed Babble-Only Control (NEVER hears any caregiver speech — only babbles & hears itself!)
        ctrl_unexposed.babble_turn(prompt_recent=False, social_feedback=False, learn=True, skip_interpret=True)
        ctrl_unexposed.babble_turn(prompt_recent=False, social_feedback=False, learn=True, skip_interpret=True)

        if turn in eval_points:
            _snapshot(turn)

    baby.active_persona = None
    baby_intrinsic.active_persona = None

    # Final detailed probes across all 12 words (on UNSEEN personas!) + spontaneous speech
    final_main = _probe_baby_conversation(baby, BABY_VOCAB)
    final_intr = _probe_baby_conversation(baby_intrinsic, BABY_VOCAB)
    final_ctrl = _probe_baby_conversation(ctrl_unexposed, BABY_VOCAB)

    # Continual learning check: did 4,500 turns of baby talk erase Experiment 1's alphabet?
    alphabet_after_exp2 = _eval_alphabet(baby, UNSEEN_PERSONAS, repeats=2)

    # Export playable WAV audio timeline!
    if stage_wav_clips["early"]:
        write_wav(audio_dir / "exp2_early_babble.wav", concat_waveforms(stage_wav_clips["early"], gap_ms=240.0))
    if stage_wav_clips["mid"]:
        write_wav(audio_dir / "exp2_mid_babble.wav", concat_waveforms(stage_wav_clips["mid"], gap_ms=240.0))

    # Export Late dialogue WAV (Unseen caregiver speaks -> Organism responds!) & Spontaneous speech WAV
    late_dialogue_clips = []
    coch_showcase: dict[str, Any] = {}
    best_word_row = max(final_main["prompted_samples"], key=lambda r: r["similarity"])
    for w in ("mama", "dada", "hi", "hot", "no", "cool"):
        p = UNSEEN_PERSONAS[0]
        baby.active_persona = p.name
        res = baby.talk_turn(w, infant_directed=True, social_feedback=False, caregiver_echo=False, learn=False)
        if baby.last_caregiver_artic is not None:
            late_dialogue_clips.append(synthesize_waveform(baby.last_caregiver_artic, speaker=p, seed=1))
        late_dialogue_clips.append(synthesize_waveform(res["reply"]["artic"], seed=2))
        if w == best_word_row["prompt"] or not coch_showcase:
            coch_showcase = {
                "word": w,
                "persona": p.name,
                "pronunciation": res["organism_pronunciation"],
                "similarity": float(res["word_similarity"]),
                "caregiver_coch": res["heard"]["coch"].tolist(),
                "organism_coch": res["reply"]["coch"].tolist(),
            }
    write_wav(audio_dir / "exp2_late_conversation.wav", concat_waveforms(late_dialogue_clips, gap_ms=260.0))

    spont_clips = []
    for i in range(6):
        rep = baby.babble_turn(prompt_recent=False, social_feedback=False, learn=False)
        spont_clips.append(synthesize_waveform(rep["artic"], seed=100 + i))
    write_wav(audio_dir / "exp2_spontaneous_speech.wav", concat_waveforms(spont_clips, gap_ms=260.0))
    baby.active_persona = None

    ckpt_path = baby.save_checkpoint(
        ckpt_dir / "exp2_baby_talk_brain.npz",
        meta={"experiment": "exp2_baby_talk", "turns": n_turns, "vocab": list(BABY_VOCAB), "seed": seed},
    )

    elapsed = time.time() - t0
    results = {
        "experiment": "exp2_baby_talk",
        "seed": seed,
        "turns": n_turns,
        "vocab": list(BABY_VOCAB),
        "elapsed_sec": round(elapsed, 2),
        "checkpoint": str(ckpt_path),
        "brain_summary": baby.brain_summary(),
        "trajectory": trajectory,
        "final_talked_to": final_main,
        "final_intrinsic_only": final_intr,
        "final_unexposed_control": final_ctrl,
        "alphabet_retention_after_exp2_unseen3": {
            "top1": alphabet_after_exp2["top1"],
            "top3": alphabet_after_exp2["top3"],
        },
        "cochleagram_showcase": coch_showcase,
    }
    (out_dir / "exp2_baby_talk_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(
        f"  Exp 2 DONE in {elapsed:.1f}s | TalkedTo sim={final_main['prompted_mean_sim']:.3f} "
        f"(proto={final_main['prompted_proto_rate']:.2f}, exact={final_main['prompted_exact_word_rate']:.2f}) | "
        f"Spont={final_main['spontaneous_mean_sim']:.3f} | IntrinsicOnly={final_intr['prompted_mean_sim']:.3f} | "
        f"UnexposedCtrl={final_ctrl['spontaneous_mean_sim']:.3f} | "
        f"Alphabet Retention Unseen3: top1={alphabet_after_exp2['top1']:.3f} top3={alphabet_after_exp2['top3']:.3f}"
    )
    return baby, results


def generate_figures_and_report(exp1: dict[str, Any], exp2: dict[str, Any], out_dir: Path) -> Path:
    """Create 4 publication-style matplotlib figures and a complete honest scientific Markdown report."""
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: Exp 1 Alphabet Learning Curves & 10-Persona Generalization ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    traj1 = exp1["trajectory"]
    xs = [r["cycle"] for r in traj1]
    ax1.plot(xs, [r["train_top1"] for r in traj1], "o-", lw=2.2, color="#1f77b4", label="7 Train Personas (Top-1)")
    ax1.plot(xs, [r["train_top3"] for r in traj1], "s--", lw=1.6, color="#6baed6", label="7 Train Personas (Top-3)")
    ax1.plot(xs, [r["unseen_top1"] for r in traj1], "o-", lw=2.4, color="#d62728", label="3 Unseen Personas (Top-1)")
    ax1.plot(xs, [r["unseen_top3"] for r in traj1], "s--", lw=1.6, color="#fb9a99", label="3 Unseen Personas (Top-3)")
    ax1.axhline(exp1["controls"]["shuffled_order_unseen3_top1"], ls=":", lw=1.5, color="#555555", label="Shuffled-Order Ctrl (Top-1)")
    ax1.axhline(1.0 / 26.0, ls="-.", lw=1.2, color="#999999", label="Chance (1/26 = 3.8%)")
    ax1.set_title("Exp 1: Acoustic Next-Letter Prediction Learning Curve", fontweight="bold")
    ax1.set_xlabel("Alphabet Cycles (10-Persona Acoustic Stream)")
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(-0.02, 1.05)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.2, loc="lower right")

    all_p = {}
    all_p.update(exp1["final_train7"]["per_persona"])
    all_p.update(exp1["final_unseen3"]["per_persona"])
    names = [p["name"] for p in exp1["personas"]]
    vals1 = [all_p[n]["top1"] for n in names]
    vals3 = [all_p[n]["top3"] for n in names]
    colors = ["#d62728" if all_p[n]["held_out"] else "#1f77b4" for n in names]
    y_pos = np.arange(len(names))
    ax2.barh(y_pos, vals3, color=colors, alpha=0.30, label="Top-3")
    ax2.barh(y_pos, vals1, color=colors, alpha=0.90, label="Top-1")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([n.replace("_", " ") for n in names], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 1.05)
    ax2.set_xlabel("Next-Letter Accuracy (Blue = 7 Train, Red = 3 Unseen)")
    ax2.set_title("Per-Persona Robustness Across All 10 Voices", fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig1_path = fig_dir / "fig1_exp1_alphabet_learning.png"
    fig.savefig(fig1_path, dpi=150)
    plt.close(fig)

    # --- Figure 2: 26x26 Unseen-Persona Next-Letter Transition Matrix ---
    conf = np.asarray(exp1["final_unseen3"]["confusion"], dtype=float)
    row_sum = np.maximum(1.0, conf.sum(axis=1, keepdims=True))
    conf_norm = conf / row_sum
    fig, ax = plt.subplots(figsize=(7.6, 6.8))
    im = ax.imshow(conf_norm[:25, :], cmap="viridis", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(26))
    ax.set_xticklabels(list(ALPHABET_LETTERS), fontsize=8)
    ax.set_yticks(range(25))
    ax.set_yticklabels(list(ALPHABET_LETTERS[:25]), fontsize=8)
    ax.set_xlabel("Predicted Next Letter (Decoded Purely from Acoustics)")
    ax.set_ylabel("Given Spoken Letter (3 Unseen Personas)")
    ax.set_title("Exp 1: Next-Letter Prediction Matrix on 3 Unseen Personas\n(Ideal = Super-Diagonal A→B, B→C, ..., Y→Z)", fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Prediction Rate")
    plt.tight_layout()
    fig2_path = fig_dir / "fig2_exp1_alphabet_matrix.png"
    fig.savefig(fig2_path, dpi=150)
    plt.close(fig)

    # --- Figure 3: Exp 2 Baby-Talk Developmental Trajectory vs Controls ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    traj2 = exp2["trajectory"]
    tx = [r["turn"] for r in traj2]
    ax1.plot(tx, [r["main_prompted_sim"] for r in traj2], "o-", lw=2.4, color="#2ca02c", label="Talked-To Baby (Prompted, Unseen Voices)")
    ax1.plot(tx, [r["main_spont_sim"] for r in traj2], "s--", lw=2.0, color="#17becf", label="Talked-To Baby (Spontaneous Quiet Speech)")
    ax1.plot(tx, [r["intrinsic_prompted_sim"] for r in traj2], "^-", lw=1.9, color="#ff7f0e", label="Intrinsic-Only Baby (No Parent Reward)")
    ax1.plot(tx, [r["unexposed_spont_sim"] for r in traj2], "x:", lw=2.0, color="#7f7f7f", label="Unexposed Babble-Only Control")
    ax1.set_title("Exp 2: Emergent Vocal Similarity to Caregiver Words", fontweight="bold")
    ax1.set_xlabel("Caregiver-Infant Interaction Turns")
    ax1.set_ylabel("Honest Acoustic DTW Similarity")
    ax1.set_ylim(0.0, 1.0)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.2, loc="lower right")

    stages_order = ["silent", "cooing", "marginal_babble", "canonical_babble", "variegated_babble", "proto_word"]
    stage_colors = ["#cccccc", "#a6cee3", "#b2df8a", "#fdbf6f", "#ff7f00", "#2ca02c"]
    bottoms = np.zeros(len(traj2), dtype=float)
    for st_name, col in zip(stages_order, stage_colors):
        vals = []
        for r in traj2:
            sc = r["main_stages"]
            tot_s = max(1, sum(sc.values()))
            vals.append(sc.get(st_name, 0) / tot_s)
        arr = np.asarray(vals, dtype=float)
        ax2.bar(range(len(traj2)), arr, bottom=bottoms, color=col, width=0.68, label=st_name.replace("_", " "))
        bottoms += arr
    ax2.set_xticks(range(len(traj2)))
    ax2.set_xticklabels([str(t) for t in tx], fontsize=8.5)
    ax2.set_xlabel("Interaction Turn")
    ax2.set_ylabel("Proportion of Vocalizations")
    ax2.set_title("Vocal Developmental Stages Over Time", fontweight="bold")
    ax2.legend(fontsize=8.0, loc="upper left", ncol=2)
    plt.tight_layout()
    fig3_path = fig_dir / "fig3_exp2_baby_development.png"
    fig.savefig(fig3_path, dpi=150)
    plt.close(fig)

    # --- Figure 4: Per-Word Mastery & Caregiver vs Organism Cochleagram ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.4))
    p_rows = exp2["final_talked_to"]["prompted_samples"]
    w_names = [r["prompt"] for r in p_rows]
    w_sims = [r["similarity"] for r in p_rows]
    w_cols = ["#2ca02c" if r["matched_prompt_word"] else ("#ff7f0e" if r["is_proto_word"] else "#8da0cb") for r in p_rows]
    ax1.barh(range(len(w_names)), w_sims, color=w_cols)
    ax1.set_yticks(range(len(w_names)))
    ax1.set_yticklabels([f"{r['prompt']} -> '{r['pronunciation']}'" for r in p_rows], fontsize=8.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 1.0)
    ax1.axvline(0.56, ls="--", lw=1.1, color="#444444", label="Proto-word thresh")
    ax1.set_xlabel("Acoustic DTW Similarity")
    ax1.set_title("Per-Word Emergent Vocalization (Unseen Voices)", fontweight="bold")
    ax1.legend(fontsize=8)

    sc = exp2.get("cochleagram_showcase", {})
    if sc and "caregiver_coch" in sc:
        c_care = np.asarray(sc["caregiver_coch"], dtype=float).T
        c_org = np.asarray(sc["organism_coch"], dtype=float).T
        ax2.imshow(c_care, origin="lower", aspect="auto", cmap="magma", vmin=0.0, vmax=1.2)
        ax2.set_title(f"Caregiver ({sc['persona']})\nSpeaking \"{sc['word']}\"", fontweight="bold", fontsize=9.5)
        ax2.set_xlabel("Acoustic Frame")
        ax2.set_ylabel("Cochlea Band (120 Hz -> 6.4 kHz)")

        ax3.imshow(c_org, origin="lower", aspect="auto", cmap="magma", vmin=0.0, vmax=1.2)
        ax3.set_title(f"Organism Vocal Reply\n\"{sc['pronunciation']}\" (sim={sc['similarity']:.2f})", fontweight="bold", fontsize=9.5)
        ax3.set_xlabel("Acoustic Frame")
        ax3.set_ylabel("Cochlea Band")
    plt.tight_layout()
    fig4_path = fig_dir / "fig4_exp2_emergent_words.png"
    fig.savefig(fig4_path, dpi=150)
    plt.close(fig)

    # --- Markdown Scientific Report ---
    lines: list[str] = []
    lines.append("# NeuroGenesis V2 — Acoustic Language Cortex Experiments (10 Personas)")
    lines.append("")
    lines.append("## 1. Architecture & Anti-Cheating Guarantees")
    lines.append("- **9th Brain Region (`AcousticLanguageCortex`)** added onto the `v2-exp` champion genome (`s4_g00081_i042`):")
    lines.append("  - **A1 Primary Auditory Spiking Cortex** (`72` AdEx neurons, tonotopic sustained/onset/offset receptive fields + lateral spectral-contrast normalization)")
    lines.append("  - **STG Self-Organizing Lexical Cortex** (`320` sparse k-WTA spiking assemblies, `k=4`, intrinsic homeostatic thresholds + Slow Semantic metaplastic consolidation)")
    lines.append("  - **Predictive Sequence Cortex** (local delta transition synapses generating `NE` acoustic surprise)")
    lines.append("  - **Vocal Motor Spiking Cortex + DIVA Loop** (`64` spiking motor neurons driving a continuous 40-D multi-gesture vocal tract; learns strictly from self-hearing babble + intrinsic auditory resonance `DA` + scalar caregiver warmth)")
    lines.append("- **Zero tokenization, zero backpropagation, zero letter/word labels or motor targets inside the brain.**")
    lines.append("- **10 Realistic Human Speaker Personas** (7 training + 3 disjoint unseen visitors: `marcus_bass_unseen`, `chloe_soprano_unseen`, `liam_casual_unseen`) with distinct vocal-tract formant scaling (`0.87x..1.14x`), pitch (`F0`), tempo (`0.82x..1.28x`), spectral tilt, breathiness, coarticulation, prosody contour, and per-utterance jitter.")
    lines.append("")

    lines.append("## 2. Experiment 1 — Acoustic Alphabet Learning & Next-Letter Prediction")
    lines.append(f"- **Scale**: `{exp1['cycles']}` alphabet cycles (`{exp1['brain_summary']['utterances_heard']:,}` spoken letters heard) in `{exp1['elapsed_sec']}s`.")
    lines.append(f"- **Self-Organized Representation**: `{exp1['final_unseen3']['unique_lead_assemblies']}/26` unique lead STG assemblies (`{exp1['final_unseen3']['consolidated_units']}` consolidated neurons).")
    lines.append("")
    lines.append("| Evaluation Condition | Top-1 Next-Letter Acc | Top-3 Next-Letter Acc |")
    lines.append("|---|---:|---:|")
    lines.append(f"| **7 Training Personas (Seen Voices)** | **{exp1['final_train7']['top1']*100:.1f}%** | **{exp1['final_train7']['top3']*100:.1f}%** |")
    lines.append(f"| **3 Unseen Visitor Personas (Held-Out Voices)** | **{exp1['final_unseen3']['top1']*100:.1f}%** | **{exp1['final_unseen3']['top3']*100:.1f}%** |")
    lines.append(f"| Shuffled-Order Control (Unseen Voices) | {exp1['controls']['shuffled_order_unseen3_top1']*100:.1f}% | {exp1['controls']['shuffled_order_unseen3_top3']*100:.1f}% |")
    lines.append(f"| No-Plasticity Control (Unseen Voices) | {exp1['controls']['no_plasticity_unseen3_top1']*100:.1f}% | {exp1['controls']['no_plasticity_unseen3_top3']*100:.1f}% |")
    lines.append(f"| Random Chance | 3.8% | 11.5% |")
    lines.append("")
    lines.append("### Autonomous 5-Step Mental Recitation (Unseen Voices, Given 1 Spoken Letter)")
    for rec in exp1["inner_recitations"]:
        lines.append(
            f"- Given **`{rec['start']}`** ({rec['persona']}): expected `{' -> '.join(rec['expected'])}` | "
            f"brain predicted **`{' -> '.join(str(x) for x in rec['predicted'])}`** ({rec['step_matches']}/{rec['total_steps']})"
        )
    lines.append("")
    lines.append(f"![Exp 1 Learning Curves](figures/{fig1_path.name})")
    lines.append(f"![Exp 1 Confusion Matrix](figures/{fig2_path.name})")
    lines.append("")

    lines.append("## 3. Experiment 2 — Talking to It Like a Human Baby (Emergent Speech)")
    lines.append(f"- **Scale**: `{exp2['turns']:,}` caregiver-infant turns (`{exp2['brain_summary']['vocalizations']:,}` total vocalizations) across 12 words & 7 caregiver personas in `{exp2['elapsed_sec']}s`.")
    lines.append("")
    fm, fi, fc = exp2["final_talked_to"], exp2["final_intrinsic_only"], exp2["final_unexposed_control"]
    lines.append("| Condition | Prompted Sim (Unseen Voices) | Prompted Proto-Word Rate | Exact Word Match | Spontaneous Quiet Sim | Spontaneous Proto-Word Rate |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lines.append(f"| **Talked-To Baby (Interactive Social DA)** | **{fm['prompted_mean_sim']:.3f}** | **{fm['prompted_proto_rate']*100:.1f}%** | **{fm['prompted_exact_word_rate']*100:.1f}%** | **{fm['spontaneous_mean_sim']:.3f}** | **{fm['spontaneous_proto_rate']*100:.1f}%** |")
    lines.append(f"| Intrinsic-Only Baby (Listen + Self-Hearing, Zero Parent Reward) | {fi['prompted_mean_sim']:.3f} | {fi['prompted_proto_rate']*100:.1f}% | {fi['prompted_exact_word_rate']*100:.1f}% | {fi['spontaneous_mean_sim']:.3f} | {fi['spontaneous_proto_rate']*100:.1f}% |")
    lines.append(f"| Unexposed Babble-Only Control (Never Heard Speech) | {fc['prompted_mean_sim']:.3f} | {fc['prompted_proto_rate']*100:.1f}% | {fc['prompted_exact_word_rate']*100:.1f}% | {fc['spontaneous_mean_sim']:.3f} | {fc['spontaneous_proto_rate']*100:.1f}% |")
    lines.append("")
    lines.append("### Verbatim Final Vocal Replies to Unseen Personas (External Interpretation Layer)")
    lines.append("| Caregiver Word (Unseen Voice) | Brain Vocalization | Decoded Phonemes | Babble Stage | Closest Word | DTW Sim |")
    lines.append("|---|---|---|---|---|---:|")
    for s in fm["prompted_samples"]:
        lines.append(
            f"| `{s['prompt']}` ({s['persona']}) | **`\"{s['pronunciation']}\"`** | `{' '.join(s['phonemes'])}` | "
            f"{s['stage']} | `{s['closest_word']}` | {s['similarity']:.3f} |"
        )
    lines.append("")
    lines.append("### Spontaneous Quiet-Time Utterances (Zero Prompt!)")
    for s in fm["spontaneous_samples"][:8]:
        lines.append(
            f"- **`\"{s['pronunciation']}\"`** (`{' '.join(s['phonemes'])}`) — stage=`{s['stage']}`, closest=`{s['closest_word']}` (sim={s['similarity']:.3f})"
        )
    lines.append("")
    ret = exp2["alphabet_retention_after_exp2_unseen3"]
    lines.append(
        f"### Continual Learning Check (Alphabet Retention After {exp2['turns']:,} Baby-Talk Turns)\n"
        f"- Unseen-3 Alphabet Next-Letter Accuracy after Exp 2: **Top-1 = `{ret['top1']*100:.1f}%`**, **Top-3 = `{ret['top3']*100:.1f}%`** "
        f"(vs `{exp1['final_unseen3']['top1']*100:.1f}%` / `{exp1['final_unseen3']['top3']*100:.1f}%` right after Exp 1)."
    )
    lines.append("")
    lines.append(f"![Exp 2 Developmental Trajectory](figures/{fig3_path.name})")
    lines.append(f"![Exp 2 Emergent Words](figures/{fig4_path.name})")
    lines.append("")
    lines.append("## 4. Interactive Harness & Playable Audio")
    lines.append("- **Talk to the trained organism directly**:")
    lines.append("  ```bash")
    lines.append("  .venv/bin/python -m ng.v2.language_harness --checkpoint checkpoints/language/exp2_baby_talk_brain.npz")
    lines.append("  ```")
    lines.append("- **Playable 16 kHz WAV recordings**:")
    lines.append("  - `reports/v2_language/audio/exp1_10_personas_letter_A.wav`")
    lines.append("  - `reports/v2_language/audio/exp2_early_babble.wav`")
    lines.append("  - `reports/v2_language/audio/exp2_mid_babble.wav`")
    lines.append("  - `reports/v2_language/audio/exp2_late_conversation.wav`")
    lines.append("  - `reports/v2_language/audio/exp2_spontaneous_speech.wav`")

    rep_path = out_dir / "language_report.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rep_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NeuroGenesis V2 Acoustic Language Experiments 1 & 2")
    parser.add_argument("--exp1-cycles", type=int, default=500)
    parser.add_argument("--exp2-turns", type=int, default=4500)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", type=str, default="reports/v2_language")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/language")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    _, exp1_res = run_experiment1_alphabet(
        n_cycles=args.exp1_cycles, seed=args.seed, out_dir=out_dir, ckpt_dir=ckpt_dir
    )
    _, exp2_res = run_experiment2_baby_talk(
        ckpt_dir / "exp1_alphabet_brain.npz",
        n_turns=args.exp2_turns,
        seed=args.seed,
        out_dir=out_dir,
        ckpt_dir=ckpt_dir,
    )
    rep = generate_figures_and_report(exp1_res, exp2_res, out_dir)
    print(f"\nALL DONE! Scientific report written to: {rep}")


if __name__ == "__main__":
    main()
