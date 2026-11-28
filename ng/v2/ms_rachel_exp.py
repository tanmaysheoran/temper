"""Experiment 3: 60-Minute Real-Audio Immersion (Ms. Rachel) on NeuroGenesis V2.

Feeds an actual 60.34-minute real human infant-learning audio recording directly into the
Run 2 trained brain (``exp2_baby_talk_brain.npz``) with ZERO transcripts, ZERO ASR, ZERO
tokenization, and ZERO external parent-warmth oracle:
  1. Decodes MP4/AAC audio to 16 kHz mono PCM via system GStreamer (pure local).
  2. Segments chronologically into natural spoken utterances & response pauses via acoustic VAD.
  3. Streams each utterance through the calibrated 24-band FFT Mel Cochlea into A1 -> STG -> Pred.
  4. During natural Ms. Rachel pauses (>= 0.22s), the organism takes spontaneous vocal turns,
     hearing its OWN synthesized vocal-tract waveform through the EXACT SAME 16 kHz FFT ear
     (100% intrinsic DIVA + auditory self-match DA).
  5. Compares against an Unexposed Control and evaluates before vs after on real Ms. Rachel
     utterances, spontaneous speech, Run 2 12-word retention, and Exp 1 alphabet retention.

Usage:
  .venv/bin/python -m ng.v2.ms_rachel_exp
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import wave
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .acoustics import (
    UNSEEN_PERSONAS,
    acoustic_dtw_similarity,
    concat_waveforms,
    segment_audio_utterances,
    synthesize_waveform,
    waveform_to_cochleagram,
    write_wav,
)
from .language_experiments import BABY_VOCAB, _eval_alphabet, _probe_baby_conversation
from .language_harness import LanguageHarness

DEFAULT_MP4 = (
    "files/vidssave.com Baby Learning With Ms Rachel - First Words, "
    "Songs and Nursery Rhymes for Babies - Toddler Videos 48kbps.mp4"
)


def decode_mp4_to_wav_16k(mp4_path: Path, wav_path: Path) -> Path:
    """Decode MP4/AAC audio to 16 kHz mono 16-bit PCM WAV using system python3 + GStreamer."""
    if wav_path.exists() and wav_path.stat().st_size > 100_000:
        return wav_path
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    src = str(mp4_path.resolve())
    dst = str(wav_path.resolve())
    code = (
        "import gi; gi.require_version('Gst','1.0'); from gi.repository import Gst; Gst.init(None); "
        f"p = Gst.parse_launch('filesrc location=\"{src}\" ! decodebin ! audioconvert ! audioresample ! "
        f"audio/x-raw,format=S16LE,channels=1,rate=16000 ! wavenc ! filesink location=\"{dst}\"'); "
        "b = p.get_bus(); p.set_state(Gst.State.PLAYING); "
        "m = b.timed_pop_filtered(Gst.CLOCK_TIME_NONE, Gst.MessageType.ERROR | Gst.MessageType.EOS); "
        "p.set_state(Gst.State.NULL); "
        "assert m.type != Gst.MessageType.ERROR, str(m.parse_error())"
    )
    subprocess.run(["/usr/bin/python3", "-c", code], check=True)
    return wav_path


def load_wav_16k(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = np.frombuffer(wf.readframes(n), dtype="<i2").astype(np.float32) / 32768.0
    return raw, sr


def _probe_on_real_clips(
    harness: LanguageHarness,
    probe_clips: list[dict[str, Any]],
) -> dict[str, Any]:
    """Read-only probe on held-out real Ms. Rachel utterances (measures real-audio familiarity,
    sequence surprise, intrinsic vocal self-match, and real-to-real FFT DTW similarity)."""
    assert harness.organism.language is not None
    harness.reset_context()
    fams, nes, self_matches, dtw_sims, a1_spks = [], [], [], [], []
    samples = []

    for idx, clip in enumerate(probe_clips):
        coch_real = clip["coch"]
        h_res = harness.organism.hear_acoustics(coch_real, learn=False, learn_sequence=False)
        fams.append(float(h_res["familiarity"]))
        if idx > 0:
            nes.append(float(h_res["surprise_ne"]))
        a1_spks.append(float(h_res["a1_spikes"]) / max(1, coch_real.shape[0]))

        voc = harness.organism.vocalize(
            prompt_recent=True, external_warmth=0.0, learn=False, use_fft_self_cochlea=True
        )
        interp = harness.interpreter.interpret_vocalization(voc["artic"], voc["coch"])
        real_dtw = acoustic_dtw_similarity(voc["coch"], coch_real)
        self_matches.append(float(voc["self_match"]))
        dtw_sims.append(float(real_dtw))
        if len(samples) < 8:
            samples.append({
                "timestamp_sec": clip["start_sec"],
                "duration_sec": clip["duration_sec"],
                "familiarity": round(float(h_res["familiarity"]), 4),
                "pronunciation": interp["pronunciation"],
                "phonemes": interp["phonemes"],
                "stage": interp["babble_stage"],
                "closest_known_word": interp["closest_word"],
                "real_self_match": round(float(voc["self_match"]), 4),
                "real_dtw_sim": round(float(real_dtw), 4),
            })

    return {
        "mean_familiarity": float(np.mean(fams)) if fams else 0.0,
        "mean_surprise_ne": float(np.mean(nes)) if nes else 0.0,
        "mean_a1_spikes_per_frame": float(np.mean(a1_spks)) if a1_spks else 0.0,
        "mean_intrinsic_self_match": float(np.mean(self_matches)) if self_matches else 0.0,
        "mean_real_dtw_sim": float(np.mean(dtw_sims)) if dtw_sims else 0.0,
        "samples": samples,
    }


def run_ms_rachel_immersion(
    *,
    mp4_path: Path,
    base_ckpt: Path,
    out_dir: Path,
    ckpt_dir: Path,
    passes: int = 1,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run 1 (or more) full chronological passes of the 60.34-minute Ms. Rachel recording."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = out_dir / "audio"
    fig_dir = out_dir / "figures"
    audio_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== EXPERIMENT 3: 60-MIN REAL AUDIO IMMERSION (Ms. Rachel, passes={passes}) ===")
    wav_cache = Path("/tmp/ms_rachel_16k.wav")
    decode_mp4_to_wav_16k(mp4_path, wav_cache)
    audio, sr = load_wav_16k(wav_cache)
    total_dur_min = len(audio) / float(sr) / 60.0

    utterances = segment_audio_utterances(audio, sample_rate=sr)
    # Precompute calibrated 24-band FFT cochleagrams once (fast vectorized numpy!)
    t_pre = time.time()
    for u in utterances:
        u["coch"] = waveform_to_cochleagram(u["audio"], sample_rate=sr)
    print(
        f"  Loaded {total_dur_min:.2f} min audio -> {len(utterances)} real utterances "
        f"({sum(u['pause_after_sec'] >= 0.22 for u in utterances)} natural response pauses) "
        f"[cochleagrams ready in {time.time() - t_pre:.1f}s]"
    )

    # Hold out 36 evenly-spaced clips from the final 3 minutes (never trained on during pass 1!)
    # AND use the remaining chronological 57+ minutes as the immersion stream!
    holdout_cutoff = float(utterances[-1]["start_sec"]) - 180.0
    train_utts = [u for u in utterances if u["start_sec"] < holdout_cutoff]
    heldout_utts = [u for u in utterances if u["start_sec"] >= holdout_cutoff][:36]
    if len(heldout_utts) < 20:
        heldout_utts = utterances[-36:]
        train_utts = utterances[:-36]

    # Load fresh clones of the Run 2 trained brain (Run 2 checkpoint stays untouched!)
    brain = LanguageHarness.load_checkpoint(base_ckpt, seed=seed + 500)
    brain.interpreter.set_vocabulary(list(BABY_VOCAB))
    ctrl = LanguageHarness.load_checkpoint(base_ckpt, seed=seed + 600)
    ctrl.interpreter.set_vocabulary(list(BABY_VOCAB))

    assert brain.organism.language is not None
    assert ctrl.organism.language is not None

    # --- BASELINE BEFORE MS. RACHEL (Minute 0) ---
    before_real = _probe_on_real_clips(brain, heldout_utts)
    before_ctrl_real = _probe_on_real_clips(ctrl, heldout_utts)
    before_baby12 = _probe_baby_conversation(brain, BABY_VOCAB)
    before_alpha = _eval_alphabet(brain, UNSEEN_PERSONAS, repeats=2)
    units_before = brain.organism.language.active_assembly_count()

    # Export BEFORE spontaneous vocalizations WAV
    spont_before_clips = []
    for i in range(6):
        rep = brain.babble_turn(prompt_recent=False, social_feedback=False, learn=False)
        spont_before_clips.append(synthesize_waveform(rep["artic"], seed=300 + i))
    write_wav(audio_dir / "exp3_ms_rachel_spontaneous_before.wav", concat_waveforms(spont_before_clips, gap_ms=250.0))

    print(
        f"  [Before 0.0m] Heldout Real: fam={before_real['mean_familiarity']:.3f} "
        f"NE={before_real['mean_surprise_ne']:.3f} self_match={before_real['mean_intrinsic_self_match']:.3f} "
        f"real_DTW={before_real['mean_real_dtw_sim']:.3f} | "
        f"Run2 12-word={before_baby12['prompted_mean_sim']:.3f} | "
        f"Alphabet Unseen3={before_alpha['top1']:.3f}/{before_alpha['top3']:.3f} | units={units_before}"
    )

    trajectory: list[dict[str, Any]] = [{
        "audio_min": 0.0,
        "utterances_heard_ms_rachel": 0,
        "vocal_turns_ms_rachel": 0,
        "consolidated_units": units_before,
        "stream_fam": before_real["mean_familiarity"],
        "stream_ne": before_real["mean_surprise_ne"],
        "heldout_fam": before_real["mean_familiarity"],
        "heldout_ne": before_real["mean_surprise_ne"],
        "heldout_self_match": before_real["mean_intrinsic_self_match"],
        "heldout_real_dtw": before_real["mean_real_dtw_sim"],
        "ctrl_heldout_self_match": before_ctrl_real["mean_intrinsic_self_match"],
        "ctrl_heldout_real_dtw": before_ctrl_real["mean_real_dtw_sim"],
    }]

    # Dialogue WAV showcase buckets (real Ms. Rachel audio + brain reply!)
    early_dlg, mid_dlg, late_dlg = [], [], []
    showcase_coch: dict[str, Any] = {}

    heard_count = 0
    vocal_count = 0
    win_fams: list[float] = []
    win_nes: list[float] = []
    win_self: list[float] = []
    next_snap_min = 10.0
    total_stream_min = (float(train_utts[-1]["end_sec"]) / 60.0) * passes
    mid_target = total_stream_min * 0.50
    late_target = total_stream_min * 0.90

    for p_idx in range(passes):
        brain.reset_context()
        pass_offset_min = p_idx * (float(train_utts[-1]["end_sec"]) / 60.0)

        for u_i, u in enumerate(train_utts):
            cur_min = pass_offset_min + float(u["end_sec"]) / 60.0
            coch_real = u["coch"]

            # 1. Brain listens to Ms. Rachel's real human voice (ZERO labels!)
            h_res = brain.organism.hear_acoustics(coch_real, learn=True, learn_sequence=True, salience=1.0)
            heard_count += 1
            win_fams.append(float(h_res["familiarity"]))
            if u_i > 0:
                win_nes.append(float(h_res["surprise_ne"]))

            # 2. During Ms. Rachel's natural response pauses (>= 0.22s), brain spontaneously babbles/responds!
            # 100% intrinsic unsupervised self-hearing through the EXACT SAME 16 kHz FFT ear!
            if u["pause_after_sec"] >= 0.22:
                best_voc = None
                for _ in range(2):
                    v = brain.organism.vocalize(
                        prompt_recent=True,
                        external_warmth=0.0,
                        learn=True,
                        use_fft_self_cochlea=True,
                    )
                    vocal_count += 1
                    if best_voc is None or v["self_match"] >= best_voc["self_match"]:
                        best_voc = v
                    # Control takes identical unprompted vocal turns without hearing Ms. Rachel
                    ctrl.organism.vocalize(
                        prompt_recent=False,
                        external_warmth=0.0,
                        learn=True,
                        use_fft_self_cochlea=True,
                    )
                assert best_voc is not None
                win_self.append(float(best_voc["self_match"]))

                # Collect playable real-audio + brain-reply clips at Early / Mid / Late!
                if len(early_dlg) < 10 and 0.4 <= u["duration_sec"] <= 1.6 and cur_min >= 0.5:
                    early_dlg.append(u["audio"] / max(0.05, float(np.max(np.abs(u["audio"])))) * 0.78)
                    early_dlg.append(synthesize_waveform(best_voc["artic"], seed=u_i + 1))
                elif len(mid_dlg) < 10 and 0.4 <= u["duration_sec"] <= 1.6 and cur_min >= mid_target:
                    mid_dlg.append(u["audio"] / max(0.05, float(np.max(np.abs(u["audio"])))) * 0.78)
                    mid_dlg.append(synthesize_waveform(best_voc["artic"], seed=u_i + 2))
                elif len(late_dlg) < 10 and 0.4 <= u["duration_sec"] <= 1.6 and cur_min >= late_target:
                    late_dlg.append(u["audio"] / max(0.05, float(np.max(np.abs(u["audio"])))) * 0.78)
                    late_dlg.append(synthesize_waveform(best_voc["artic"], seed=u_i + 3))
                    if not showcase_coch or best_voc["self_match"] > showcase_coch.get("self_match", -1.0):
                        interp_sc = brain.interpreter.interpret_vocalization(best_voc["artic"], best_voc["coch"])
                        showcase_coch = {
                            "timestamp_sec": u["start_sec"],
                            "pronunciation": interp_sc["pronunciation"],
                            "phonemes": interp_sc["phonemes"],
                            "self_match": round(float(best_voc["self_match"]), 4),
                            "real_dtw_sim": round(float(acoustic_dtw_similarity(best_voc["coch"], coch_real)), 4),
                            "ms_rachel_coch": coch_real.tolist(),
                            "organism_coch": best_voc["coch"].tolist(),
                        }

            # Reset sequence context gently after very long pauses (> 1.5s scene breaks)
            if u["pause_after_sec"] >= 1.5:
                brain.reset_context()

            # Periodic 10-minute developmental snapshot
            if cur_min >= next_snap_min:
                p_real = _probe_on_real_clips(brain, heldout_utts)
                p_ctrl = _probe_on_real_clips(ctrl, heldout_utts)
                snap = {
                    "audio_min": round(cur_min, 1),
                    "utterances_heard_ms_rachel": heard_count,
                    "vocal_turns_ms_rachel": vocal_count,
                    "consolidated_units": brain.organism.language.active_assembly_count(),
                    "stream_fam": float(np.mean(win_fams[-150:])) if win_fams else 0.0,
                    "stream_ne": float(np.mean(win_nes[-150:])) if win_nes else 0.0,
                    "heldout_fam": p_real["mean_familiarity"],
                    "heldout_ne": p_real["mean_surprise_ne"],
                    "heldout_self_match": p_real["mean_intrinsic_self_match"],
                    "heldout_real_dtw": p_real["mean_real_dtw_sim"],
                    "ctrl_heldout_self_match": p_ctrl["mean_intrinsic_self_match"],
                    "ctrl_heldout_real_dtw": p_ctrl["mean_real_dtw_sim"],
                }
                trajectory.append(snap)
                print(
                    f"  [MsRachel {cur_min:5.1f}m] heard={heard_count:4d} voc={vocal_count:4d} "
                    f"units={snap['consolidated_units']:3d} | "
                    f"Heldout fam={snap['heldout_fam']:.3f} NE={snap['heldout_ne']:.3f} "
                    f"self_match={snap['heldout_self_match']:.3f} real_DTW={snap['heldout_real_dtw']:.3f} "
                    f"(ctrl={snap['ctrl_heldout_real_dtw']:.3f})"
                )
                next_snap_min += 10.0

    # --- FINAL EVALUATION AFTER 60-MIN MS. RACHEL IMMERSION ---
    after_real = _probe_on_real_clips(brain, heldout_utts)
    after_ctrl_real = _probe_on_real_clips(ctrl, heldout_utts)
    after_baby12 = _probe_baby_conversation(brain, BABY_VOCAB)
    after_alpha = _eval_alphabet(brain, UNSEEN_PERSONAS, repeats=2)
    units_after = brain.organism.language.active_assembly_count()

    trajectory.append({
        "audio_min": round(total_stream_min, 1),
        "utterances_heard_ms_rachel": heard_count,
        "vocal_turns_ms_rachel": vocal_count,
        "consolidated_units": units_after,
        "stream_fam": float(np.mean(win_fams[-150:])) if win_fams else 0.0,
        "stream_ne": float(np.mean(win_nes[-150:])) if win_nes else 0.0,
        "heldout_fam": after_real["mean_familiarity"],
        "heldout_ne": after_real["mean_surprise_ne"],
        "heldout_self_match": after_real["mean_intrinsic_self_match"],
        "heldout_real_dtw": after_real["mean_real_dtw_sim"],
        "ctrl_heldout_self_match": after_ctrl_real["mean_intrinsic_self_match"],
        "ctrl_heldout_real_dtw": after_ctrl_real["mean_real_dtw_sim"],
    })

    # Export playable WAVs!
    if early_dlg:
        write_wav(audio_dir / "exp3_ms_rachel_early_dialogue.wav", concat_waveforms(early_dlg, gap_ms=260.0))
    if mid_dlg:
        write_wav(audio_dir / "exp3_ms_rachel_mid_dialogue.wav", concat_waveforms(mid_dlg, gap_ms=260.0))
    if late_dlg:
        write_wav(audio_dir / "exp3_ms_rachel_late_dialogue.wav", concat_waveforms(late_dlg, gap_ms=260.0))

    spont_after_clips = []
    for i in range(6):
        rep = brain.babble_turn(prompt_recent=False, social_feedback=False, learn=False)
        spont_after_clips.append(synthesize_waveform(rep["artic"], seed=400 + i))
    write_wav(audio_dir / "exp3_ms_rachel_spontaneous_after.wav", concat_waveforms(spont_after_clips, gap_ms=250.0))

    ckpt_path = brain.save_checkpoint(
        ckpt_dir / "exp3_ms_rachel_brain.npz",
        meta={"experiment": "exp3_ms_rachel", "passes": passes, "audio_min": round(total_stream_min, 2)},
    )

    elapsed = time.time() - t0
    results = {
        "experiment": "exp3_ms_rachel",
        "source_file": str(mp4_path),
        "audio_duration_min": round(total_dur_min, 2),
        "stream_duration_min": round(total_stream_min, 2),
        "passes": passes,
        "elapsed_sec": round(elapsed, 2),
        "utterances_heard_ms_rachel": heard_count,
        "vocal_turns_ms_rachel": vocal_count,
        "heldout_clip_count": len(heldout_utts),
        "checkpoint": str(ckpt_path),
        "brain_summary": brain.brain_summary(),
        "units_before": units_before,
        "units_after": units_after,
        "before": {
            "real_audio": before_real,
            "ctrl_real_audio": before_ctrl_real,
            "baby12_prompted_sim": before_baby12["prompted_mean_sim"],
            "baby12_spontaneous_sim": before_baby12["spontaneous_mean_sim"],
            "baby12_spontaneous_proto_rate": before_baby12["spontaneous_proto_rate"],
            "baby12_spontaneous_samples": before_baby12["spontaneous_samples"][:8],
            "alphabet_unseen3_top1": before_alpha["top1"],
            "alphabet_unseen3_top3": before_alpha["top3"],
        },
        "after": {
            "real_audio": after_real,
            "ctrl_real_audio": after_ctrl_real,
            "baby12_prompted_sim": after_baby12["prompted_mean_sim"],
            "baby12_spontaneous_sim": after_baby12["spontaneous_mean_sim"],
            "baby12_spontaneous_proto_rate": after_baby12["spontaneous_proto_rate"],
            "baby12_prompted_samples": after_baby12["prompted_samples"],
            "baby12_spontaneous_samples": after_baby12["spontaneous_samples"][:8],
            "alphabet_unseen3_top1": after_alpha["top1"],
            "alphabet_unseen3_top3": after_alpha["top3"],
        },
        "trajectory": trajectory,
        "cochleagram_showcase": showcase_coch,
    }
    (out_dir / "exp3_ms_rachel_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # --- Generate 4-Panel Figure (fig5_exp3_ms_rachel.png) ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    ax1, ax2, ax3, ax4 = axes.ravel()
    mins = [r["audio_min"] for r in trajectory]

    ax1.plot(mins, [r["heldout_fam"] for r in trajectory], "o-", lw=2.3, color="#1b4d7e", label="Held-Out Ms. Rachel Familiarity")
    ax1.plot(mins, [r["stream_fam"] for r in trajectory], "s--", lw=1.6, color="#6baed6", label="Live Stream Familiarity")
    ax1b = ax1.twinx()
    ax1b.plot(mins, [r["consolidated_units"] for r in trajectory], "^:", lw=1.8, color="#c84b31", label="Consolidated STG Units")
    ax1.set_title("Auditory Familiarity & STG Growth Across 60 Min", fontweight="bold")
    ax1.set_xlabel("Ms. Rachel Audio Time (minutes)")
    ax1.set_ylabel("Cortical Familiarity", color="#1b4d7e")
    ax1b.set_ylabel("Consolidated STG Units (of 320)", color="#c84b31")
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(alpha=0.25)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8.0, loc="lower right")

    ax2.plot(mins, [r["heldout_self_match"] for r in trajectory], "o-", lw=2.3, color="#1e7446", label="Ms. Rachel Brain — Intrinsic Self-Match")
    ax2.plot(mins, [r["ctrl_heldout_self_match"] for r in trajectory], "x:", lw=1.8, color="#888888", label="Unexposed Ctrl — Self-Match")
    ax2.plot(mins, [r["heldout_real_dtw"] for r in trajectory], "s-", lw=2.0, color="#ff7f0e", label="Ms. Rachel Brain — Real Audio DTW")
    ax2.plot(mins, [r["ctrl_heldout_real_dtw"] for r in trajectory], "^:", lw=1.6, color="#bbbbbb", label="Unexposed Ctrl — Real Audio DTW")
    ax2.set_title("Vocal Matching to Real Unseen Ms. Rachel Clips", fontweight="bold")
    ax2.set_xlabel("Ms. Rachel Audio Time (minutes)")
    ax2.set_ylabel("Acoustic Similarity")
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.0, loc="lower right")

    # Panel 3: Side-by-side real Ms. Rachel cochleagram vs Organism FFT vocal reply
    if showcase_coch and "ms_rachel_coch" in showcase_coch:
        c_ms = np.asarray(showcase_coch["ms_rachel_coch"], dtype=float).T
        c_org = np.asarray(showcase_coch["organism_coch"], dtype=float).T
        gap = np.zeros((c_ms.shape[0], 2), dtype=float)
        combo = np.concatenate([c_ms, gap, c_org], axis=1)
        ax3.imshow(combo, origin="lower", aspect="auto", cmap="magma", vmin=0.0, vmax=1.3)
        ax3.axvline(c_ms.shape[1] + 0.5, color="#ffffff", ls="--", lw=1.4)
        ax3.set_title(
            f"Real Ms. Rachel ({showcase_coch['timestamp_sec']:.0f}s) | Brain Reply \"{showcase_coch['pronunciation']}\" "
            f"(self={showcase_coch['self_match']:.2f}, DTW={showcase_coch['real_dtw_sim']:.2f})",
            fontweight="bold", fontsize=9.2,
        )
        ax3.set_xlabel("Left: Real Ms. Rachel FFT Frames  |  Right: Brain Vocal FFT Frames")
        ax3.set_ylabel("Cochlea Band (120 Hz -> 6.4 kHz)")

    # Panel 4: Before vs After Retention & Transfer Comparison
    labels = ["Ms. Rachel\nFamiliarity", "Real-Voice\nSelf-Match", "Run 2 12-Word\nPrompted", "Run 2 Spont.\nQuiet Speech", "Exp 1 Alphabet\nTop-1 (Unseen)"]
    b_vals = [
        before_real["mean_familiarity"],
        before_real["mean_intrinsic_self_match"],
        before_baby12["prompted_mean_sim"],
        before_baby12["spontaneous_mean_sim"],
        before_alpha["top1"],
    ]
    a_vals = [
        after_real["mean_familiarity"],
        after_real["mean_intrinsic_self_match"],
        after_baby12["prompted_mean_sim"],
        after_baby12["spontaneous_mean_sim"],
        after_alpha["top1"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    ax4.bar(x - w / 2, b_vals, w, color="#9ebcda", label="Before Ms. Rachel (Run 2)")
    ax4.bar(x + w / 2, a_vals, w, color="#1b4d7e", label="After 60-Min Ms. Rachel")
    ax4.set_xticks(x)
    ax4.set_xticklabels(labels, fontsize=8.3)
    ax4.set_ylim(0.0, 1.05)
    ax4.set_ylabel("Score / Similarity")
    ax4.set_title("Before vs After 60-Min Real Audio (Transfer & Retention)", fontweight="bold")
    ax4.grid(axis="y", alpha=0.25)
    ax4.legend(fontsize=8.2)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig5_exp3_ms_rachel.png", dpi=150)
    plt.close(fig)

    # Write Markdown report for Exp 3
    md = [
        "# Experiment 3 — 60-Minute Real-Audio Immersion (Ms. Rachel)",
        "",
        f"- **Source**: `{mp4_path}` (`{total_dur_min:.2f}` min, decoded to 16 kHz mono PCM via GStreamer).",
        f"- **Immersion Scale**: `{heard_count:,}` real spoken utterances + `{vocal_count:,}` intrinsic vocal responses during natural pauses (`{elapsed:.1f}s` wall-clock).",
        f"- **Zero transcripts, zero ASR, zero parent-warmth oracle**: both Ms. Rachel's real voice and the brain's own vocal tract pass through the exact same calibrated 24-band FFT Mel Cochlea.",
        "",
        "## Before vs After 60 Minutes of Ms. Rachel",
        "| Metric | Before (Run 2 Brain) | After 60m Ms. Rachel | Unexposed Control (After) |",
        "|---|---:|---:|---:|",
        f"| Held-Out Real Ms. Rachel Familiarity | {before_real['mean_familiarity']:.3f} | **{after_real['mean_familiarity']:.3f}** | {after_ctrl_real['mean_familiarity']:.3f} |",
        f"| Held-Out Real Ms. Rachel Surprise (NE) | {before_real['mean_surprise_ne']:.3f} | **{after_real['mean_surprise_ne']:.3f}** | {after_ctrl_real['mean_surprise_ne']:.3f} |",
        f"| Real-Voice Intrinsic Self-Match | {before_real['mean_intrinsic_self_match']:.3f} | **{after_real['mean_intrinsic_self_match']:.3f}** | {after_ctrl_real['mean_intrinsic_self_match']:.3f} |",
        f"| Real-to-Real Acoustic DTW Sim | {before_real['mean_real_dtw_sim']:.3f} | **{after_real['mean_real_dtw_sim']:.3f}** | {after_ctrl_real['mean_real_dtw_sim']:.3f} |",
        f"| Consolidated STG Units (of 320) | {units_before} | **{units_after}** (+{units_after - units_before}) | {ctrl.organism.language.active_assembly_count()} |",
        f"| Run 2 12-Word Prompted DTW Retention | {before_baby12['prompted_mean_sim']:.3f} | **{after_baby12['prompted_mean_sim']:.3f}** | — |",
        f"| Run 2 Spontaneous Speech DTW Retention | {before_baby12['spontaneous_mean_sim']:.3f} | **{after_baby12['spontaneous_mean_sim']:.3f}** | — |",
        f"| Exp 1 Alphabet Retention (Unseen 3) | {before_alpha['top1']*100:.1f}% / {before_alpha['top3']*100:.1f}% | **{after_alpha['top1']*100:.1f}% / {after_alpha['top3']*100:.1f}%** | — |",
        "",
        "## Verbatim Vocal Replies to Held-Out Real Ms. Rachel Clips (After 60m)",
        "| Timestamp | Familiarity | Brain Vocal Reply | Phonemes | Stage | Self-Match | Real DTW |",
        "|---:|---:|---|---|---|---:|---:|",
    ]
    for s in after_real["samples"]:
        md.append(
            f"| {s['timestamp_sec']:.1f}s | {s['familiarity']:.3f} | **`\"{s['pronunciation']}\"`** | "
            f"`{' '.join(s['phonemes'])}` | {s['stage']} | {s['real_self_match']:.3f} | {s['real_dtw_sim']:.3f} |"
        )
    md.extend([
        "",
        "## Spontaneous Quiet-Time Speech (Before vs After Ms. Rachel)",
        "- **Before**: " + ", ".join(f"`\"{s['pronunciation']}\"` ({s['closest_word']} {s['similarity']:.2f})" for s in before_baby12["spontaneous_samples"][:6]),
        "- **After**: " + ", ".join(f"`\"{s['pronunciation']}\"` ({s['closest_word']} {s['similarity']:.2f})" for s in after_baby12["spontaneous_samples"][:6]),
        "",
        "![Exp 3 Ms Rachel Immersion](figures/fig5_exp3_ms_rachel.png)",
    ])
    (out_dir / "ms_rachel_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(
        f"  Exp 3 DONE in {elapsed:.1f}s | Heldout Real: fam {before_real['mean_familiarity']:.3f} -> {after_real['mean_familiarity']:.3f} | "
        f"self_match {before_real['mean_intrinsic_self_match']:.3f} -> {after_real['mean_intrinsic_self_match']:.3f} (ctrl {after_ctrl_real['mean_intrinsic_self_match']:.3f}) | "
        f"real_DTW {before_real['mean_real_dtw_sim']:.3f} -> {after_real['mean_real_dtw_sim']:.3f} (ctrl {after_ctrl_real['mean_real_dtw_sim']:.3f}) | "
        f"units {units_before} -> {units_after} | "
        f"Alphabet Retention {after_alpha['top1']*100:.1f}% / {after_alpha['top3']*100:.1f}% | "
        f"Saved -> {ckpt_path}"
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 3: 60-Minute Real-Audio Ms. Rachel Immersion")
    parser.add_argument("--mp4", type=str, default=DEFAULT_MP4)
    parser.add_argument("--base-ckpt", type=str, default="checkpoints/language/exp2_baby_talk_brain.npz")
    parser.add_argument("--out-dir", type=str, default="reports/v2_language")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/language")
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    run_ms_rachel_immersion(
        mp4_path=Path(args.mp4),
        base_ckpt=Path(args.base_ckpt),
        out_dir=Path(args.out_dir),
        ckpt_dir=Path(args.ckpt_dir),
        passes=args.passes,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
