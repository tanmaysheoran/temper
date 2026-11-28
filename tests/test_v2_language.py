"""Unit and integration tests for NeuroGenesis V2 Acoustic Language Cortex (9th brain region)."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from ng.v2.acoustics import (
    ALPHABET_LETTERS,
    SPEAKER_PERSONAS,
    TRAIN_PERSONAS,
    UNSEEN_PERSONAS,
    acoustic_dtw_similarity,
    sample_speaker,
    synthesize_utterance,
    synthesize_waveform,
    write_wav,
)
from ng.v2.config import DEFAULT_GENOME_V2, sanitize_genome_v2, total_units
from ng.v2.language_harness import AcousticInterpreter, LanguageHarness
from ng.v2.organism import NeuralOrganismV2


def test_ten_speaker_personas_and_real_waveform_variation(tmp_path: Path):
    assert len(SPEAKER_PERSONAS) == 10
    assert len(TRAIN_PERSONAS) == 7
    assert len(UNSEEN_PERSONAS) == 3

    rng = np.random.default_rng(123)
    cochs = []
    wavs = []
    for p in SPEAKER_PERSONAS:
        sp = sample_speaker(rng, persona_name=p.name)
        coch, artic, phones = synthesize_utterance("mama", speaker=sp, rng=rng)
        assert coch.shape[1] == 24 and artic.shape[1] == 8 and len(phones) == 4
        cochs.append(coch)
        wavs.append(synthesize_waveform(artic, speaker=sp, seed=1))

    # Even the same persona speaking twice produces slightly different acoustic inputs
    sp1 = sample_speaker(rng, persona_name="maya_motherese")
    sp2 = sample_speaker(rng, persona_name="maya_motherese")
    c1, _, _ = synthesize_utterance("A", letter_mode=True, speaker=sp1, rng=rng)
    c2, _, _ = synthesize_utterance("A", letter_mode=True, speaker=sp2, rng=rng)
    min_t = min(c1.shape[0], c2.shape[0])
    assert not np.allclose(c1[:min_t], c2[:min_t])

    # Distinct personas (deep bass vs bright soprano) have genuinely different waveforms
    w_bass = wavs[7]
    w_sop = wavs[8]
    ml = min(len(w_bass), len(w_sop))
    assert float(np.mean(np.abs(w_bass[:ml] - w_sop[:ml]))) > 0.05

    # Honest DTW separates same word vs unrelated word cleanly
    c_mama, _, _ = synthesize_utterance("mama")
    c_mama2, _, _ = synthesize_utterance("mama", speaker=TRAIN_PERSONAS[0])
    c_hot, _, _ = synthesize_utterance("hot")
    assert acoustic_dtw_similarity(c_mama, c_mama2) > acoustic_dtw_similarity(c_mama, c_hot) + 0.15

    # WAV export writes valid 16 kHz mono PCM file
    wav_p = write_wav(tmp_path / "sample.wav", wavs[0])
    assert wav_p.exists() and wav_p.stat().st_size > 1000
    with wave.open(str(wav_p), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getframerate() == 16000


def test_v2_backward_compat_and_language_region_causality(tmp_path: Path):
    # Existing V2 default remains 100% untouched
    g_base = sanitize_genome_v2(DEFAULT_GENOME_V2)
    assert g_base["enable_language"] is False
    assert total_units(g_base) == 456
    org_base = NeuralOrganismV2(g_base, seed=42)
    assert org_base.language is None

    # Opt-in 9th brain region activates cleanly
    g_lang = dict(DEFAULT_GENOME_V2, enable_language=True)
    assert total_units(g_lang) > 456
    org = NeuralOrganismV2(g_lang, seed=42)
    assert org.language is not None

    coch, _, _ = synthesize_utterance("A", letter_mode=True)
    res = org.hear_acoustics(coch, learn=True)
    assert res["a1_spikes"] > 0
    assert len(res["top_neurons"]) == org.language.k_lex
    assert org.resource_stats()["language_spiking_neurons"] == (
        org.language.n_auditory + org.language.n_lexicon + org.language.n_vocal
    )

    # Causal ablations work genuinely: disable_spiking silences vocal motor output
    org_no_spk = NeuralOrganismV2(g_lang, seed=42, interventions={"disable_spiking": True})
    voc_paralyzed = org_no_spk.vocalize(prompt_recent=False, learn=False)
    assert voc_paralyzed["silent"] is True

    org_off = NeuralOrganismV2(g_lang, seed=42, interventions={"disable_language": True})
    res_off = org_off.hear_acoustics(coch, learn=True)
    assert res_off["a1_spikes"] == 0.0 and res_off["top_neurons"] == []

    # Checkpoint save & load roundtrip preserves language cortex weights exactly
    h = LanguageHarness(organism=org, seed=42)
    h.hear("B", letter_mode=True, learn=True)
    ckpt = h.save_checkpoint(tmp_path / "brain.npz", meta={"stage": "unit_test"})
    h2 = LanguageHarness.load_checkpoint(ckpt, seed=42)
    assert h2.organism.language is not None
    assert np.allclose(h2.organism.language.W_stg_in, org.language.W_stg_in)
    assert np.allclose(h2.organism.language.W_seq_aud, org.language.W_seq_aud)


def test_alphabet_next_letter_learning_and_plasticity_control():
    h = LanguageHarness(seed=11)
    for ep in range(30):
        h.reset_context()
        p = TRAIN_PERSONAS[ep % len(TRAIN_PERSONAS)]
        for ch in ALPHABET_LETTERS:
            h.hear(ch, letter_mode=True, persona_name=p.name, learn=True, learn_sequence=True)

    # Evaluate on the 3 UNSEEN visitor personas
    top3_hits = 0
    tot = 0
    for p in UNSEEN_PERSONAS:
        for i in range(25):
            pred = h.predict_next(ALPHABET_LETTERS[i], letter_mode=True, persona_name=p.name)[0]
            if ALPHABET_LETTERS[i + 1] in [k for k, _ in pred["top_predictions"]]:
                top3_hits += 1
            tot += 1
    assert top3_hits / tot > 0.35  # far above 3/26 = 11.5% chance on unseen speakers!

    # Plasticity-disabled control cannot learn sequence transitions
    org_ctrl = NeuralOrganismV2(
        dict(DEFAULT_GENOME_V2, enable_language=True),
        seed=11,
        interventions={"disable_plasticity": True},
    )
    h_ctrl = LanguageHarness(organism=org_ctrl, seed=11)
    for ep in range(5):
        h_ctrl.reset_context()
        for ch in ALPHABET_LETTERS:
            h_ctrl.hear(ch, letter_mode=True, learn=True, learn_sequence=True)
    p_ctrl = h_ctrl.predict_next("A", letter_mode=True)[0]
    assert p_ctrl["top1"] is None and p_ctrl["confidence"] == 0.0


def test_baby_talk_harness_and_interpreter_roundtrip(tmp_path: Path):
    vocab = ["mama", "dada", "hi", "hot", "no"]
    h = LanguageHarness(seed=19, vocabulary=vocab)
    for i in range(20):
        w = vocab[i % len(vocab)]
        turn = h.talk_turn(w, infant_directed=True, social_feedback=True, learn=True)
        assert "organism_pronunciation" in turn
        assert 0.0 <= turn["word_similarity"] <= 1.0
        assert turn["persona"] in {p.name for p in TRAIN_PERSONAS}

    wav_out = h.export_wav(tmp_path / "dialogue.wav", include_caregiver=True)
    assert wav_out.exists() and wav_out.stat().st_size > 1000
    summary = h.brain_summary()
    assert summary["utterances_heard"] >= 20
    assert summary["vocalizations"] >= 20

    interp = AcousticInterpreter(vocabulary=vocab)
    _, artic_m, _ = interp.encode_text("mama")
    coch_m, _, _ = interp.encode_text("mama")
    dec = interp.interpret_vocalization(artic_m, coch_m)
    assert dec["closest_word"] == "mama"
    assert dec["is_proto_word"] is True
