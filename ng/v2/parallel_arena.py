"""Real-Time Parallel 3-Brain Architecture Arena & Persistent Experiment History Log.

Runs 3 distinct acoustic-language brain architectures simultaneously on separate CPU cores,
all speaking through Sara's hardcoded voice timbre (``proplus-Sara.mp3``) and streaming live
telemetry + playable WAVs to ``reports/v2_language/arena/`` for real-time observation on
``http://0.0.0.0:4178``:

  1. ``brain_a_baseline``       — Current V2 Baseline (intrinsic DIVA + self-match only; no correctness loop)
  2. ``brain_b_positive_da``    — Positive Dopamine Feedback Loop (VTA DA+ D1 Go indicator reinforces hits)
  3. ``brain_c_dual_feedback``  — Dual Positive + Negative Feedback Loop (D1 Go DA+ AND D2 No-Go LHb DA-
                                  repulsion + targeted ACh escape bursts on misses)

Also maintains ``reports/v2_language/experiment_log.json`` tracking ALL previous experiments
(Run 1, Run 2, Exp 3 Ms. Rachel) alongside every parallel 3-brain run (per brain type).

Usage:
  .venv/bin/python -m ng.v2.parallel_arena --alpha-cycles 350 --baby-turns 5000
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .acoustics import (
    ALPHABET_LETTERS,
    TRAIN_PERSONAS,
    UNSEEN_PERSONAS,
    concat_waveforms,
    synthesize_waveform,
    write_wav,
)
from .language_experiments import BABY_PHRASES, BABY_VOCAB, _eval_alphabet, _probe_baby_conversation
from .language_harness import LanguageHarness, load_v2_champion_genome
from .voice_timbre import get_sara_voice, synthesize_with_voice_timbre

BRAIN_SPECS: tuple[dict[str, Any], ...] = (
    {
        "brain_id": "brain_a_baseline",
        "title": "Brain A · Baseline V2",
        "subtitle": "Current V2 (DIVA + Intrinsic Self-Match · No Correctness Loop)",
        "color": "#5a6470",
        "feedback_mode": "baseline",
        "n_lexicon": 320,
        "social_feedback": False,
        "caregiver_echo": False,
    },
    {
        "brain_id": "brain_b_positive_da",
        "title": "Brain B · Positive DA+ Loop",
        "subtitle": "VTA Dopamine Indicator (D1 Go Feedback Loop on Correct Output)",
        "color": "#1e7446",
        "feedback_mode": "positive_da",
        "n_lexicon": 320,
        "social_feedback": True,
        "caregiver_echo": False,
    },
    {
        "brain_id": "brain_c_dual_feedback",
        "title": "Brain C · Dual DA+ / DA− Loop",
        "subtitle": "D1 Go (DA+) + D2 No-Go Lateral Habenula Repulsion & Escape (DA−)",
        "color": "#1b4d7e",
        "feedback_mode": "dual_pos_neg",
        "n_lexicon": 320,
        "social_feedback": True,
        "caregiver_echo": False,
    },
)


def _atomic_write_json(path: Path, data: dict[str, Any] | list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _run_single_brain_worker(
    spec: dict[str, Any],
    *,
    alpha_cycles: int,
    baby_turns: int,
    seed: int,
    arena_dir: str,
    ckpt_dir: str,
    run_id: str,
) -> dict[str, Any]:
    """Dedicated CPU-core worker training one brain architecture and streaming live telemetry."""
    t0 = time.time()
    bid = spec["brain_id"]
    a_dir = Path(arena_dir)
    c_dir = Path(ckpt_dir)
    a_dir.mkdir(parents=True, exist_ok=True)
    c_dir.mkdir(parents=True, exist_ok=True)
    live_path = a_dir / f"live_{bid}.json"
    sara = get_sara_voice()

    genome = load_v2_champion_genome()
    genome["enable_language"] = True
    genome["n_lexicon"] = int(spec["n_lexicon"])
    genome["lang_feedback_mode"] = spec["feedback_mode"]

    # Every brain gets the EXACT same stimulus seed for a fair apples-to-apples race!
    harness = LanguageHarness(seed=seed, genome=genome, vocabulary=list(BABY_VOCAB))
    assert harness.organism.language is not None
    lang = harness.organism.language

    alpha_traj: list[dict[str, Any]] = []
    baby_traj: list[dict[str, Any]] = []

    def _emit_live(phase: str, step: int, total_steps: int, extra: dict[str, Any]) -> None:
        payload = {
            "run_id": run_id,
            "brain_id": bid,
            "title": spec["title"],
            "subtitle": spec["subtitle"],
            "color": spec["color"],
            "feedback_mode": spec["feedback_mode"],
            "voice": sara.name,
            "phase": phase,
            "step": step,
            "total_steps": total_steps,
            "progress": round(step / max(1, total_steps), 4),
            "elapsed_sec": round(time.time() - t0, 1),
            "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "indicators": {
                "da_positive": round(float(lang.last_da_positive), 4),
                "da_negative": round(float(lang.last_da_negative), 4),
                "net_valence": round(float(lang.last_net_valence), 4),
                "da_positive_bursts": int(lang.stats["da_positive_bursts"]),
                "da_negative_bursts": int(lang.stats["da_negative_bursts"]),
                "nogo_repulsions": int(lang.stats["nogo_repulsions"]),
                "surprise_ne": round(float(lang.last_surprise_ne), 4),
                "consolidated_units": lang.active_assembly_count(),
                "n_lexicon": lang.n_lexicon,
            },
            "alpha_trajectory": alpha_traj,
            "baby_trajectory": baby_traj,
            **extra,
        }
        _atomic_write_json(live_path, payload)

    # --- PHASE 1: Alphabet Learning (10 Personas) ---
    _emit_live("alphabet", 0, alpha_cycles, {"status": "running", "latest_samples": []})
    stim_rng_a = np.random.default_rng(seed + 11)
    a_eval_step = max(25, alpha_cycles // 7)
    for ep in range(1, alpha_cycles + 1):
        harness.reset_context()
        if ep % 3 == 0:
            for ch in ALPHABET_LETTERS:
                p = TRAIN_PERSONAS[int(stim_rng_a.integers(len(TRAIN_PERSONAS)))]
                harness.hear(ch, letter_mode=True, persona_name=p.name, learn=True, learn_sequence=True)
        else:
            p = TRAIN_PERSONAS[(ep - 1) % len(TRAIN_PERSONAS)]
            s_idx = 0 if (ep % 4 != 0) else int(stim_rng_a.integers(0, 18))
            for ch in ALPHABET_LETTERS[s_idx:]:
                harness.hear(ch, letter_mode=True, persona_name=p.name, learn=True, learn_sequence=True)

        if ep == 1 or ep % a_eval_step == 0 or ep == alpha_cycles:
            un = _eval_alphabet(harness, UNSEEN_PERSONAS, repeats=2)
            alpha_traj.append({
                "cycle": ep,
                "unseen_top1": round(un["top1"], 4),
                "unseen_top3": round(un["top3"], 4),
                "assemblies": un["unique_lead_assemblies"],
                "consolidated_units": un["consolidated_units"],
            })
            _emit_live("alphabet", ep, alpha_cycles, {
                "status": "running",
                "alpha_unseen_top1": round(un["top1"], 4),
                "alpha_unseen_top3": round(un["top3"], 4),
                "latest_samples": [],
            })

    alpha_final = _eval_alphabet(harness, UNSEEN_PERSONAS, repeats=3)

    # --- PHASE 2: Infant-Directed Baby Talk in Sara's Voice (10 Personas) ---
    stim_rng_b = np.random.default_rng(seed + 77)
    b_eval_step = max(100, baby_turns // 16)
    p0 = _probe_baby_conversation(harness, BABY_VOCAB)
    baby_traj.append({
        "turn": 0,
        "prompted_sim": round(p0["prompted_mean_sim"], 4),
        "proto_rate": round(p0["prompted_proto_rate"], 4),
        "exact_rate": round(p0["prompted_exact_word_rate"], 4),
        "spont_sim": round(p0["spontaneous_mean_sim"], 4),
        "spont_proto_rate": round(p0["spontaneous_proto_rate"], 4),
        "da_pos_bursts": int(lang.stats["da_positive_bursts"]),
        "da_neg_bursts": int(lang.stats["da_negative_bursts"]),
        "nogo_repulsions": int(lang.stats["nogo_repulsions"]),
    })
    _emit_live("baby_talk", 0, baby_turns, {
        "status": "running",
        "alpha_unseen_top1": round(alpha_final["top1"], 4),
        "alpha_unseen_top3": round(alpha_final["top3"], 4),
        "latest_samples": p0["prompted_samples"][:6],
        "latest_spontaneous": p0["spontaneous_samples"][:4],
    })

    for turn in range(1, baby_turns + 1):
        persona = TRAIN_PERSONAS[int(stim_rng_b.integers(len(TRAIN_PERSONAS)))]
        if stim_rng_b.random() < 0.82:
            if turn < baby_turns // 3 and stim_rng_b.random() < 0.55:
                utt = BABY_VOCAB[int(stim_rng_b.integers(6))]
            else:
                utt = BABY_VOCAB[int(stim_rng_b.integers(len(BABY_VOCAB)))]
        else:
            utt = BABY_PHRASES[int(stim_rng_b.integers(len(BABY_PHRASES)))]

        harness.active_persona = persona.name
        harness.talk_turn(
            utt,
            infant_directed=True,
            social_feedback=bool(spec["social_feedback"]),
            caregiver_echo=bool(spec["caregiver_echo"]),
            learn=True,
            babble_bursts=2,
            fast_train=True,
        )
        if turn % 5 == 0:
            harness.babble_turn(prompt_recent=False, social_feedback=False, learn=True, skip_interpret=True)

        if turn % b_eval_step == 0 or turn == baby_turns:
            harness.active_persona = None
            pr = _probe_baby_conversation(harness, BABY_VOCAB)
            # Synthesize a fresh live Sara-voice clip of this brain replying to mama / no / dada!
            live_clips = []
            for demo_w in ("mama", "no", "dada"):
                harness.active_persona = UNSEEN_PERSONAS[0].name
                r_d = harness.talk_turn(demo_w, infant_directed=True, social_feedback=False, caregiver_echo=False, learn=False)
                live_clips.append(synthesize_with_voice_timbre(r_d["reply"]["artic"], voice=sara, seed=turn + len(live_clips)))
            harness.active_persona = None
            live_wav_rel = f"arena/live_{bid}_sara.wav"
            write_wav(a_dir / f"live_{bid}_sara.wav", concat_waveforms(live_clips, gap_ms=220.0))

            baby_traj.append({
                "turn": turn,
                "prompted_sim": round(pr["prompted_mean_sim"], 4),
                "proto_rate": round(pr["prompted_proto_rate"], 4),
                "exact_rate": round(pr["prompted_exact_word_rate"], 4),
                "spont_sim": round(pr["spontaneous_mean_sim"], 4),
                "spont_proto_rate": round(pr["spontaneous_proto_rate"], 4),
                "da_pos_bursts": int(lang.stats["da_positive_bursts"]),
                "da_neg_bursts": int(lang.stats["da_negative_bursts"]),
                "nogo_repulsions": int(lang.stats["nogo_repulsions"]),
            })
            _emit_live("baby_talk", turn, baby_turns, {
                "status": "running",
                "alpha_unseen_top1": round(alpha_final["top1"], 4),
                "alpha_unseen_top3": round(alpha_final["top3"], 4),
                "latest_samples": pr["prompted_samples"][:6],
                "latest_spontaneous": pr["spontaneous_samples"][:4],
                "live_audio": live_wav_rel,
            })

    # --- FINAL EVALUATION & CHECKPOINT SAVE ---
    harness.active_persona = None
    final_baby = _probe_baby_conversation(harness, BABY_VOCAB)
    alpha_after = _eval_alphabet(harness, UNSEEN_PERSONAS, repeats=2)

    # Render full Sara-voice dialogue WAV for this brain across 6 unseen-voice prompts
    dlg_clips = []
    for idx_w, w in enumerate(("mama", "dada", "no", "yes", "hot", "more")):
        p = UNSEEN_PERSONAS[idx_w % len(UNSEEN_PERSONAS)]
        harness.active_persona = p.name
        r = harness.talk_turn(w, infant_directed=True, social_feedback=False, caregiver_echo=False, learn=False)
        if harness.last_caregiver_artic is not None:
            dlg_clips.append(synthesize_waveform(harness.last_caregiver_artic, speaker=p, seed=10 + idx_w))
        dlg_clips.append(synthesize_with_voice_timbre(r["reply"]["artic"], voice=sara, seed=50 + idx_w))
    harness.active_persona = None
    audio_file = f"arena/{run_id}/audio/{bid}_sara.wav"
    write_wav(a_dir.parent / audio_file, concat_waveforms(dlg_clips, gap_ms=240.0))

    ckpt_path = harness.save_checkpoint(
        c_dir / run_id / f"{bid}.npz",
        meta={"run_id": run_id, "brain_id": bid, "feedback_mode": spec["feedback_mode"], "voice": sara.name},
    )

    latest_checkpoint = c_dir / f".{bid}.{run_id}.npz"
    os.link(ckpt_path, latest_checkpoint)
    latest_checkpoint.replace(c_dir / f"{bid}.npz")

    elapsed = round(time.time() - t0, 2)
    summary = {
        "run_id": run_id,
        "brain_id": bid,
        "title": spec["title"],
        "subtitle": spec["subtitle"],
        "color": spec["color"],
        "feedback_mode": spec["feedback_mode"],
        "voice": sara.to_dict(),
        "alpha_cycles": alpha_cycles,
        "baby_turns": baby_turns,
        "elapsed_sec": elapsed,
        "checkpoint": str(ckpt_path),
        "audio_file": audio_file,
        "brain_summary": harness.brain_summary(),
        "alpha_before_baby_unseen3": {
            "top1": round(alpha_final["top1"], 4),
            "top3": round(alpha_final["top3"], 4),
            "assemblies": alpha_final["unique_lead_assemblies"],
        },
        "alpha_retention_unseen3": {
            "top1": round(alpha_after["top1"], 4),
            "top3": round(alpha_after["top3"], 4),
        },
        "final_baby": final_baby,
        "feedback_stats": {
            "da_positive_bursts": int(lang.stats["da_positive_bursts"]),
            "da_negative_bursts": int(lang.stats["da_negative_bursts"]),
            "nogo_repulsions": int(lang.stats["nogo_repulsions"]),
            "diva_updates": int(lang.stats["diva_updates"]),
            "rl_updates": int(lang.stats["rl_updates"]),
        },
        "alpha_trajectory": alpha_traj,
        "baby_trajectory": baby_traj,
    }
    _emit_live("complete", baby_turns, baby_turns, {
        "status": "complete",
        "alpha_unseen_top1": round(alpha_final["top1"], 4),
        "alpha_unseen_top3": round(alpha_final["top3"], 4),
        "final_prompted_sim": final_baby["prompted_mean_sim"],
        "final_exact_rate": final_baby["prompted_exact_word_rate"],
        "alpha_retention_top1": round(alpha_after["top1"], 4),
        "alpha_retention_top3": round(alpha_after["top3"], 4),
        "latest_samples": final_baby["prompted_samples"],
        "latest_spontaneous": final_baby["spontaneous_samples"][:6],
        "live_audio": audio_file,
    })
    return summary


def update_experiment_log(out_dir: Path, arena_results: dict[str, Any] | None = None) -> Path:
    """Build or append to ``reports/v2_language/experiment_log.json`` keeping full history
    of all previous runs (Run 1, Run 2, Exp 3 Ms. Rachel) AND every parallel 3-brain run."""
    log_path = out_dir / "experiment_log.json"
    if log_path.exists():
        entries: list[dict[str, Any]] = json.loads(log_path.read_text(encoding="utf-8"))
    else:
        entries = []

    previous_entries = entries.copy()
    existing_ids = {e["id"] for e in entries}

    # Backfill prior saved experiments cleanly if not yet logged
    prior_sources = [
        ("run1_600c_5000t", "Run 1 · Single Brain (600c / 5k turns)", out_dir / "archive_run1_600c_5000t"),
        ("run2_2000c_20000t", "Run 2 · Long Horizon (2000c / 20k turns)", out_dir / "archive_run2_2000c_20000t"),
    ]
    for eid, label, folder in prior_sources:
        if eid in existing_ids or not (folder / "exp1_alphabet_results.json").exists():
            continue
        e1 = json.loads((folder / "exp1_alphabet_results.json").read_text(encoding="utf-8"))
        e2 = json.loads((folder / "exp2_baby_talk_results.json").read_text(encoding="utf-8"))
        entries.append({
            "id": eid,
            "label": label,
            "timestamp": "2026-11-28",
            "brain_type": "baseline_social_v2",
            "voice": "Synthetic Formant Tract",
            "scale": f"{e1['cycles']}c alpha / {e2['turns']:,}t baby",
            "exp1_unseen_top1": round(float(e1["final_unseen3"]["top1"]), 4),
            "exp1_unseen_top3": round(float(e1["final_unseen3"]["top3"]), 4),
            "baby_prompted_sim": round(float(e2["final_talked_to"]["prompted_mean_sim"]), 4),
            "baby_proto_rate": round(float(e2["final_talked_to"]["prompted_proto_rate"]), 4),
            "baby_spont_sim": round(float(e2["final_talked_to"]["spontaneous_mean_sim"]), 4),
            "baby_spont_proto_rate": round(float(e2["final_talked_to"]["spontaneous_proto_rate"]), 4),
            "alpha_retention_top1": round(float(e2["alphabet_retention_after_exp2_unseen3"]["top1"]), 4),
            "report_url": f"{folder.name}/language_report.md",
            "notes": "Single-brain V2 baseline with 10 speaker personas",
        })
        existing_ids.add(eid)

    if "exp3_ms_rachel_60m" not in existing_ids and (out_dir / "exp3_ms_rachel_results.json").exists():
        e3 = json.loads((out_dir / "exp3_ms_rachel_results.json").read_text(encoding="utf-8"))
        entries.append({
            "id": "exp3_ms_rachel_60m",
            "label": "Exp 3 · 60-Min Real Audio (Ms. Rachel)",
            "timestamp": "2026-11-28",
            "brain_type": "baseline_real_fft_intrinsic",
            "voice": "Synthetic Formant Tract (FFT Ear)",
            "scale": f"60.3m real audio ({e3['utterances_heard_ms_rachel']} utts / {e3['vocal_turns_ms_rachel']} voc)",
            "exp1_unseen_top1": round(float(e3["before"]["alphabet_unseen3_top1"]), 4),
            "exp1_unseen_top3": round(float(e3["before"]["alphabet_unseen3_top3"]), 4),
            "baby_prompted_sim": round(float(e3["after"]["baby12_prompted_sim"]), 4),
            "baby_proto_rate": sum(bool(row["is_proto_word"]) for row in e3["after"]["baby12_prompted_samples"]) / len(e3["after"]["baby12_prompted_samples"]),
            "baby_spont_sim": round(float(e3["after"]["baby12_spontaneous_sim"]), 4),
            "baby_spont_proto_rate": round(float(e3["after"]["baby12_spontaneous_proto_rate"]), 4),
            "alpha_retention_top1": round(float(e3["after"]["alphabet_unseen3_top1"]), 4),
            "real_audio_fam": round(float(e3["after"]["real_audio"]["mean_familiarity"]), 4),
            "report_url": "ms_rachel_report.md",
            "notes": f"Real Ms. Rachel familiarity 0.147 -> {e3['after']['real_audio']['mean_familiarity']:.3f}; +{e3['units_after'] - e3['units_before']} STG units",
        })
        existing_ids.add("exp3_ms_rachel_60m")

    if arena_results is not None:
        rid = arena_results["run_id"]
        ts = arena_results["timestamp"]
        for bid, bres in arena_results["brains"].items():
            eid = f"{rid}__{bid}"
            if eid in existing_ids:
                continue
            fb = bres["final_baby"]
            fs = bres["feedback_stats"]
            entries.append({
                "id": eid,
                "run_id": rid,
                "label": f"{rid} · {bres['title']}",
                "timestamp": ts,
                "brain_type": bres["feedback_mode"],
                "brain_id": bid,
                "voice": bres["voice"]["name"],
                "scale": f"{bres['alpha_cycles']}c alpha / {bres['baby_turns']:,}t baby (parallel)",
                "exp1_unseen_top1": bres["alpha_before_baby_unseen3"]["top1"],
                "exp1_unseen_top3": bres["alpha_before_baby_unseen3"]["top3"],
                "baby_prompted_sim": round(float(fb["prompted_mean_sim"]), 4),
                "baby_proto_rate": round(float(fb["prompted_proto_rate"]), 4),
                "baby_exact_word_rate": round(float(fb["prompted_exact_word_rate"]), 4),
                "baby_spont_sim": round(float(fb["spontaneous_mean_sim"]), 4),
                "baby_spont_proto_rate": round(float(fb["spontaneous_proto_rate"]), 4),
                "alpha_retention_top1": bres["alpha_retention_unseen3"]["top1"],
                "da_positive_bursts": fs["da_positive_bursts"],
                "da_negative_bursts": fs["da_negative_bursts"],
                "nogo_repulsions": fs["nogo_repulsions"],
                "audio_url": bres["audio_file"],
                "report_url": f"arena/{rid}/arena_report.md",
                "notes": bres["subtitle"],
            })

    if not log_path.exists() or entries != previous_entries:
        _atomic_write_json(log_path, entries)
    return log_path


def _generate_arena_figure_and_report(arena_res: dict[str, Any], out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    brains = arena_res["brains"]
    order = [s["brain_id"] for s in BRAIN_SPECS if s["brain_id"] in brains]

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.8))
    ax1, ax2, ax3, ax4 = axes.ravel()

    for bid in order:
        b = brains[bid]
        bt = b["baby_trajectory"]
        xs = [r["turn"] for r in bt]
        ax1.plot(xs, [r["prompted_sim"] for r in bt], "o-", lw=2.3, color=b["color"], label=b["title"])
        ax2.plot(xs, [r["spont_sim"] for r in bt], "s-", lw=2.1, color=b["color"], label=f"{b['title']} (Spont DTW)")
        ax2.plot(xs, [r["proto_rate"] for r in bt], "^--", lw=1.4, color=b["color"], alpha=0.65, label=f"{b['title']} (Proto Rate)")

    ax1.set_title("3-Brain Parallel Race: Prompted Vocal DTW (Unseen Voices)", fontweight="bold")
    ax1.set_xlabel("Caregiver-Infant Turns (Real-Time Parallel)")
    ax1.set_ylabel("Nearest-word DTW similarity")
    ax1.set_ylim(0.2, 0.85)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5)

    ax2.set_title("Spontaneous Quiet Speech & Proto-Word Emergence", fontweight="bold")
    ax2.set_xlabel("Caregiver-Infant Turns")
    ax2.set_ylabel("DTW Sim / Proto Rate")
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.6, ncol=2)

    # Panel 3: Feedback Loop Activity & Continual Retention Bars
    metrics = ["Prompted\nDTW", "Spont.\nDTW", "Proto\nRate", "Exact\nWord", "Alpha Ret.\n(Top-1)"]
    x = np.arange(len(metrics))
    w = 0.25
    for idx_b, bid in enumerate(order):
        b = brains[bid]
        fb = b["final_baby"]
        vals = [
            fb["prompted_mean_sim"],
            fb["spontaneous_mean_sim"],
            fb["prompted_proto_rate"],
            fb["prompted_exact_word_rate"],
            b["alpha_retention_unseen3"]["top1"],
        ]
        ax3.bar(x + (idx_b - 1) * w, vals, w, color=b["color"], label=b["title"])
    ax3.set_xticks(x)
    ax3.set_xticklabels(metrics, fontsize=8.5)
    ax3.set_ylim(0.0, 1.0)
    ax3.set_title("Final Head-to-Head Metrics (All 3 Architectures)", fontweight="bold")
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(fontsize=8.2)

    # Panel 4: Per-Word Acoustic Similarity Across All 3 Brains
    w_names = list(BABY_VOCAB)
    y = np.arange(len(w_names))
    bh = 0.26
    for idx_b, bid in enumerate(order):
        b = brains[bid]
        by_w = {s["prompt"]: s["similarity"] for s in b["final_baby"]["prompted_samples"]}
        vals = [by_w.get(wn, 0.0) for wn in w_names]
        ax4.barh(y + (idx_b - 1) * bh, vals, bh, color=b["color"], label=b["title"])
    ax4.set_yticks(y)
    ax4.set_yticklabels(w_names, fontsize=8.5)
    ax4.invert_yaxis()
    ax4.set_xlim(0.0, 0.90)
    ax4.axvline(0.56, ls="--", lw=1.1, color="#444444")
    ax4.set_xlabel("Acoustic DTW Similarity (Unseen Voices)")
    ax4.set_title("Similarity to nearest word, by prompt", fontweight="bold")
    ax4.grid(axis="x", alpha=0.25)
    ax4.legend(fontsize=8.0, loc="lower right")

    plt.tight_layout()
    fig.savefig(fig_dir / "fig6_parallel_3brain_arena.png", dpi=150)
    plt.close(fig)

    # Markdown report
    lines = [
        f"# Parallel 3-Brain Architecture Arena (`{arena_res['run_id']}`)",
        "",
        f"- **Hardcoded Voice Anchor**: `{arena_res['voice']['name']}` (`F0={arena_res['voice']['f0_median_hz']} Hz`, range `{arena_res['voice']['f0_low_hz']}–{arena_res['voice']['f0_high_hz']} Hz`).",
        f"- **Parallel Scale**: `{arena_res['alpha_cycles']}` alphabet cycles + `{arena_res['baby_turns']:,}` baby-talk turns executed in **three parallel worker processes** in `{arena_res['elapsed_sec']}s`.",
        "",
        f"All three brains use the same curriculum, a 320-unit lexicon, and seed {arena_res['seed']}. Caregiver echoes are disabled. "
        "Sara’s pitch range and harmonic profile shape the audible output. The interpreter scores the model’s internal acoustic representation.",
        "",
        "The final prompted test has one reply for each of 12 words across three held-out speaker personas. "
        "Prompted DTW measures similarity to the closest vocabulary word. An exact hit also requires that word to match the prompt and pass the proto-word criterion.",
        "",
        "## Head-to-Head Summary (Evaluated on 3 Unseen Visitor Voices)",
        "",
        "| Brain Architecture | Alpha Top-1/Top-3 | Prompted DTW | Proto Rate | Exact Word | Spont. DTW | Spont. Proto | Alpha Ret. Top-1 | DA+ Bursts | DA− Bursts | No-Go Repels |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bid in order:
        b = brains[bid]
        fb = b["final_baby"]
        fs = b["feedback_stats"]
        lines.append(
            f"| **{b['title']}** | {b['alpha_before_baby_unseen3']['top1']*100:.1f}% / {b['alpha_before_baby_unseen3']['top3']*100:.1f}% | "
            f"**{fb['prompted_mean_sim']:.3f}** | {fb['prompted_proto_rate']*100:.1f}% | {fb['prompted_exact_word_rate']*100:.1f}% | "
            f"**{fb['spontaneous_mean_sim']:.3f}** | {fb['spontaneous_proto_rate']*100:.1f}% | "
            f"{b['alpha_retention_unseen3']['top1']*100:.1f}% | {fs['da_positive_bursts']:,} | {fs['da_negative_bursts']:,} | {fs['nogo_repulsions']:,} |"
        )
    lines.extend(["", "![3-Brain Parallel Arena](figures/fig6_parallel_3brain_arena.png)"])
    (out_dir / "arena_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_parallel_arena(
    *,
    alpha_cycles: int = 350,
    baby_turns: int = 5000,
    seed: int = 2026,
    out_dir: Path,
    ckpt_dir: Path,
) -> dict[str, Any]:
    t0 = time.time()
    run_id = "arena_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    arena_dir = out_dir / "arena"
    arena_ckpt_dir = ckpt_dir / "arena"
    arena_dir.mkdir(parents=True, exist_ok=True)
    arena_ckpt_dir.mkdir(parents=True, exist_ok=True)
    sara = get_sara_voice()

    (arena_dir / run_id / "audio").mkdir(parents=True, exist_ok=False)
    print(f"\n=== PARALLEL 3-BRAIN ARENA ({run_id}) | Voice: {sara.name} | {alpha_cycles}c + {baby_turns}t ===")
    meta_live = {
        "run_id": run_id,
        "status": "running",
        "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "alpha_cycles": alpha_cycles,
        "baby_turns": baby_turns,
        "voice": sara.to_dict(),
        "brain_ids": [s["brain_id"] for s in BRAIN_SPECS],
    }
    update_experiment_log(out_dir)
    _atomic_write_json(arena_dir / "arena_meta.json", meta_live)

    brains_out: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=len(BRAIN_SPECS)) as pool:
        futs = {
            pool.submit(
                _run_single_brain_worker,
                spec,
                alpha_cycles=alpha_cycles,
                baby_turns=baby_turns,
                seed=seed,
                arena_dir=str(arena_dir),
                ckpt_dir=str(arena_ckpt_dir),
                run_id=run_id,
            ): spec["brain_id"]
            for spec in BRAIN_SPECS
        }
        for fut in as_completed(futs):
            bid = futs[fut]
            res = fut.result()
            brains_out[bid] = res
            fb = res["final_baby"]
            fs = res["feedback_stats"]
            print(
                f"  [FINISHED {bid:22s}] ({res['elapsed_sec']}s) | "
                f"Prompted DTW={fb['prompted_mean_sim']:.3f} proto={fb['prompted_proto_rate']*100:.0f}% "
                f"exact={fb['prompted_exact_word_rate']*100:.0f}% | Spont={fb['spontaneous_mean_sim']:.3f} | "
                f"DA+={fs['da_positive_bursts']} DA-={fs['da_negative_bursts']} NoGo={fs['nogo_repulsions']} | "
                f"AlphaRet={res['alpha_retention_unseen3']['top1']*100:.1f}%"
            )

    elapsed = round(time.time() - t0, 2)
    arena_results = {
        "run_id": run_id,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "alpha_cycles": alpha_cycles,
        "baby_turns": baby_turns,
        "seed": seed,
        "elapsed_sec": elapsed,
        "voice": sara.to_dict(),
        "brains": {s["brain_id"]: brains_out[s["brain_id"]] for s in BRAIN_SPECS},
    }
    _atomic_write_json(out_dir / "arena_results.json", arena_results)
    archive = arena_dir / run_id
    _generate_arena_figure_and_report(arena_results, archive)
    shutil.copy2(out_dir / "arena_results.json", archive / "arena_results.json")
    (out_dir / "figures").mkdir(exist_ok=True)
    for asset in ("arena_report.md", "figures/fig6_parallel_3brain_arena.png"):
        shutil.copy2(archive / asset, out_dir / asset)
    update_experiment_log(out_dir, arena_results=arena_results)
    meta_live["status"] = "complete"
    meta_live["elapsed_sec"] = elapsed
    _atomic_write_json(arena_dir / "arena_meta.json", meta_live)

    print(f"=== PARALLEL ARENA COMPLETE in {elapsed:.1f}s -> {out_dir / 'arena_results.json'} ===")
    return arena_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-Brain Parallel Architecture Arena in Sara's Voice")
    parser.add_argument("--alpha-cycles", type=int, default=350)
    parser.add_argument("--baby-turns", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", type=str, default="reports/v2_language")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/language")
    args = parser.parse_args()
    run_parallel_arena(
        alpha_cycles=args.alpha_cycles,
        baby_turns=args.baby_turns,
        seed=args.seed,
        out_dir=Path(args.out_dir),
        ckpt_dir=Path(args.ckpt_dir),
    )


if __name__ == "__main__":
    main()
