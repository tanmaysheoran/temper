"""Lightweight Threading HTTP Server for the NeuroGenesis V2 Acoustic Language Report & Live Lab.

Serves the static report, figures, JSON data, and playable WAV assets from ``reports/v2_language/``
with HTTP Range support (for browser audio scrubbing), plus live interactive API endpoints backed
by the saved Experiment 1 (alphabet) and Experiment 2 (baby-talk) brain checkpoints.

Usage:
  .venv/bin/python -m ng.v2.language_web --host 0.0.0.0 --port 4178
"""
from __future__ import annotations

import argparse
import io
import json
import mimetypes
import threading
import uuid
import wave
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from .acoustics import (
    PERSONA_BY_NAME,
    SPEAKER_PERSONAS,
    concat_waveforms,
    sample_speaker,
    synthesize_utterance,
    synthesize_waveform,
)
from .language_experiments import BABY_VOCAB
from .language_harness import LanguageHarness
from .parallel_arena import BRAIN_SPECS, update_experiment_log
from .voice_timbre import get_sara_voice, synthesize_with_voice_timbre


def _wav_bytes(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
    pcm = np.clip(np.asarray(audio, dtype=float), -1.0, 1.0)
    int16 = (pcm * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(int16.tobytes())
    return buf.getvalue()


class LiveLanguageBackend:
    """Thread-safe holder for loaded Exp 1 & Exp 2 brains + short-lived live WAV cache."""

    def __init__(self, report_dir: Path, ckpt_dir: Path) -> None:
        self.report_dir = report_dir.resolve()
        self.ckpt_dir = ckpt_dir.resolve()
        self.lock = threading.Lock()
        self.rng = np.random.default_rng(4178)
        self.sara_voice = get_sara_voice()
        self.audio_cache: OrderedDict[str, bytes] = OrderedDict()
        self.max_cache = 120

        exp1_p = self.ckpt_dir / "exp1_alphabet_brain.npz"
        exp2_p = self.ckpt_dir / "exp2_baby_talk_brain.npz"
        exp3_p = self.ckpt_dir / "exp3_ms_rachel_brain.npz"

        self.exp1: LanguageHarness | None = None
        self.exp2: LanguageHarness | None = None
        self.exp3: LanguageHarness | None = None
        self.arena_brains: dict[str, LanguageHarness] = {}
        self.arena_mtimes: dict[str, float] = {}
        if exp1_p.exists():
            self.exp1 = LanguageHarness.load_checkpoint(exp1_p, seed=2026)
        if exp2_p.exists():
            self.exp2 = LanguageHarness.load_checkpoint(exp2_p, seed=2026)
            self.exp2.interpreter.set_vocabulary(list(BABY_VOCAB))
        if exp3_p.exists():
            self.exp3 = LanguageHarness.load_checkpoint(exp3_p, seed=2026)
            self.exp3.interpreter.set_vocabulary(list(BABY_VOCAB))
        self._reload_arena_brains_locked()
        # Ensure experiment_log.json always exists with prior runs seeded!
        update_experiment_log(self.report_dir, arena_results=None)

    def _reload_arena_brains_locked(self) -> None:
        arena_ckpt_dir = self.ckpt_dir / "arena"
        if not arena_ckpt_dir.exists():
            return
        for spec in BRAIN_SPECS:
            bid = spec["brain_id"]
            p = arena_ckpt_dir / f"{bid}.npz"
            if not p.exists():
                continue
            mt = p.stat().st_mtime
            if bid not in self.arena_brains or self.arena_mtimes.get(bid, 0.0) < mt:
                h = LanguageHarness.load_checkpoint(p, seed=2026)
                h.interpreter.set_vocabulary(list(BABY_VOCAB))
                self.arena_brains[bid] = h
                self.arena_mtimes[bid] = mt

    def _put_audio(self, data: bytes) -> str:
        aid = uuid.uuid4().hex[:12]
        self.audio_cache[aid] = data
        while len(self.audio_cache) > self.max_cache:
            self.audio_cache.popitem(last=False)
        return f"/api/live_audio/{aid}.wav"

    def get_audio(self, aid: str) -> bytes | None:
        with self.lock:
            return self.audio_cache.get(aid)

    def status(self) -> dict[str, Any]:
        with self.lock:
            self._reload_arena_brains_locked()
            return {
                "ok": True,
                "voice": self.sara_voice.to_dict(),
                "exp1_loaded": self.exp1 is not None,
                "exp2_loaded": self.exp2 is not None,
                "exp3_loaded": self.exp3 is not None,
                "arena_loaded": sorted(self.arena_brains.keys()),
                "exp1_summary": self.exp1.brain_summary() if self.exp1 else None,
                "exp2_summary": self.exp2.brain_summary() if self.exp2 else None,
                "exp3_summary": self.exp3.brain_summary() if self.exp3 else None,
                "personas": [
                    {"name": p.name, "held_out": p.held_out, "prosody_style": p.prosody_style}
                    for p in SPEAKER_PERSONAS
                ],
            }

    def arena_live(self) -> dict[str, Any]:
        arena_dir = self.report_dir / "arena"
        meta: dict[str, Any] = {"status": "idle", "voice": self.sara_voice.to_dict()}
        meta_p = arena_dir / "arena_meta.json"
        if meta_p.exists():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
            except Exception:
                pass
        brains_live: dict[str, Any] = {}
        for spec in BRAIN_SPECS:
            bid = spec["brain_id"]
            lp = arena_dir / f"live_{bid}.json"
            if lp.exists():
                try:
                    snapshot = json.loads(lp.read_text(encoding="utf-8"))
                    if snapshot["run_id"] == meta.get("run_id"):
                        brains_live[bid] = snapshot
                except Exception:
                    pass
        with self.lock:
            self._reload_arena_brains_locked()
            loaded_ids = sorted(self.arena_brains.keys())
        return {
            "meta": meta,
            "voice": self.sara_voice.to_dict(),
            "brains": brains_live,
            "loaded_checkpoints": loaded_ids,
            "has_final_figure": (self.report_dir / "figures" / "fig6_parallel_3brain_arena.png").exists(),
        }

    def experiment_log(self) -> list[dict[str, Any]]:
        lp = self.report_dir / "experiment_log.json"
        if lp.exists():
            try:
                return json.loads(lp.read_text(encoding="utf-8"))
            except Exception:
                pass
        return []

    def talk_all_arena(self, text: str, *, persona: str | None = None, learn: bool = False) -> dict[str, Any]:
        with self.lock:
            self._reload_arena_brains_locked()
            if not self.arena_brains:
                return {"error": "Arena brain checkpoints not ready yet — wait for parallel training to complete."}
            pname = persona if (persona and persona in PERSONA_BY_NAME) else None
            sp = sample_speaker(self.rng, persona_name=pname, infant_directed=True)
            words = [word.strip(".,!?").lower() for word in text.split() if word.strip(".,!?")]
            if not words:
                return {"error": "Enter a word or short phrase."}
            prompt_seed = int(self.rng.integers(2**32))
            input_rng = np.random.default_rng(prompt_seed)
            clips = []
            for word in words:
                _, artic, _ = synthesize_utterance(word, letter_mode=False, speaker=sp, rng=input_rng)
                clips.append(synthesize_waveform(artic, speaker=sp, seed=1))
            care_wav = concat_waveforms(clips, gap_ms=100)
            care_url = self._put_audio(_wav_bytes(care_wav))

            replies: dict[str, Any] = {}
            for spec in BRAIN_SPECS:
                bid = spec["brain_id"]
                h = self.arena_brains.get(bid)
                if h is None:
                    continue
                res = h.talk_turn(
                    text,
                    infant_directed=True,
                    social_feedback=bool(spec["social_feedback"]),
                    caregiver_echo=False,
                    learn=learn,
                    speaker=sp,
                    input_rng=np.random.default_rng(prompt_seed),
                    babble_bursts=1,
                )
                org_wav = synthesize_with_voice_timbre(res["reply"]["artic"], voice=self.sara_voice, seed=7)
                both_wav = concat_waveforms([care_wav, org_wav], gap_ms=200.0)
                replies[bid] = {
                    "title": spec["title"],
                    "feedback_mode": spec["feedback_mode"],
                    "pronunciation": res["organism_pronunciation"],
                    "phonemes": res["organism_phonemes"],
                    "babble_stage": res["babble_stage"],
                    "closest_word": res["closest_word"],
                    "word_similarity": round(float(res["word_similarity"]), 4),
                    "is_proto_word": bool(res["is_proto_word"]),
                    "familiarity": round(float(res["heard_familiarity"]), 4),
                    "self_match": round(float(res["self_match"]), 4),
                    "da_positive": round(float(res["reply"].get("da_positive", 0.0)), 4),
                    "da_negative": round(float(res["reply"].get("da_negative", 0.0)), 4),
                    "audio_organism": self._put_audio(_wav_bytes(org_wav)),
                    "audio_dialogue": self._put_audio(_wav_bytes(both_wav)),
                }
            return {
                "caregiver": text,
                "persona": sp.name,
                "audio_caregiver": care_url,
                "voice": self.sara_voice.name,
                "replies": replies,
            }

    def speak_persona_wav(self, persona: str, text: str, letter_mode: bool = False) -> bytes:
        with self.lock:
            pname = persona if persona in PERSONA_BY_NAME else None
            sp = sample_speaker(self.rng, persona_name=pname, infant_directed=not letter_mode)
            _, artic, _ = synthesize_utterance(text or "mama", letter_mode=letter_mode, speaker=sp, rng=self.rng)
            audio = synthesize_waveform(artic, speaker=sp, seed=int(self.rng.integers(1, 10000)))
            return _wav_bytes(audio)

    def _pick_talk_brain(self, model: str = "exp2") -> LanguageHarness | None:
        if model == "exp3" and self.exp3 is not None:
            return self.exp3
        return self.exp2

    def talk(self, text: str, *, persona: str | None = None, learn: bool = False, social_feedback: bool = True, model: str = "exp2") -> dict[str, Any]:
        with self.lock:
            brain = self._pick_talk_brain(model)
            if brain is None:
                return {"error": f"{model} brain checkpoint not loaded"}
            pname = persona if (persona and persona in PERSONA_BY_NAME) else None
            brain.active_persona = pname
            res = brain.talk_turn(
                text,
                infant_directed=True,
                social_feedback=social_feedback,
                caregiver_echo=False,
                learn=learn,
                babble_bursts=1,
            )
            brain.active_persona = None

            sp = brain.last_caregiver_speaker
            care_wav = synthesize_waveform(brain.last_caregiver_artic, speaker=sp, seed=1) if brain.last_caregiver_artic is not None else np.zeros(1600, dtype=np.float32)
            # Organism speaks through Sara's distinctive hardcoded voice timbre!
            org_wav = synthesize_with_voice_timbre(res["reply"]["artic"], voice=self.sara_voice, seed=2)
            both_wav = concat_waveforms([care_wav, org_wav], gap_ms=220.0)

            care_url = self._put_audio(_wav_bytes(care_wav))
            org_url = self._put_audio(_wav_bytes(org_wav))
            both_url = self._put_audio(_wav_bytes(both_wav))

            return {
                "model": model,
                "caregiver": text,
                "persona": res["persona"],
                "pronunciation": res["organism_pronunciation"],
                "phonemes": res["organism_phonemes"],
                "babble_stage": res["babble_stage"],
                "closest_word": res["closest_word"],
                "word_similarity": round(float(res["word_similarity"]), 4),
                "is_proto_word": bool(res["is_proto_word"]),
                "familiarity": round(float(res["heard_familiarity"]), 4),
                "surprise_ne": round(float(res["heard_surprise_ne"]), 4),
                "self_match": round(float(res["self_match"]), 4),
                "warmth_da": round(float(res["warmth_da"]), 4),
                "top_neurons": res["heard"]["top_neurons"],
                "caregiver_coch": np.round(res["heard"]["coch"], 3).tolist(),
                "organism_coch": np.round(res["reply"]["coch"], 3).tolist(),
                "audio_caregiver": care_url,
                "audio_organism": org_url,
                "audio_dialogue": both_url,
                "learned": bool(learn),
            }

    def babble(self, model: str = "exp2") -> dict[str, Any]:
        with self.lock:
            brain = self._pick_talk_brain(model)
            if brain is None:
                return {"error": f"{model} brain checkpoint not loaded"}
            rep = brain.babble_turn(prompt_recent=False, social_feedback=False, learn=False)
            org_wav = synthesize_with_voice_timbre(rep["artic"], voice=self.sara_voice, seed=int(self.rng.integers(1, 10000)))
            org_url = self._put_audio(_wav_bytes(org_wav))
            return {
                "model": model,
                "pronunciation": rep["pronunciation"],
                "phonemes": rep["phonemes"],
                "babble_stage": rep["babble_stage"],
                "closest_word": rep["closest_word"],
                "word_similarity": round(float(rep["word_similarity"]), 4),
                "is_proto_word": bool(rep["is_proto_word"]),
                "self_match": round(float(rep["self_match"]), 4),
                "organism_coch": np.round(rep["coch"], 3).tolist(),
                "audio_organism": org_url,
            }

    def predict(self, letter: str, *, persona: str | None = None, steps: int = 5, model: str = "exp1") -> dict[str, Any]:
        with self.lock:
            if model == "exp3" and self.exp3 is not None:
                harness = self.exp3
            elif model == "exp1" and self.exp1 is not None:
                harness = self.exp1
            else:
                harness = self.exp2
            if harness is None:
                return {"error": "No brain checkpoint loaded"}
            ch = "".join(c for c in letter.upper() if c.isalpha())[:1] or "A"
            pname = persona if (persona and persona in PERSONA_BY_NAME) else None
            sp = sample_speaker(self.rng, held_out=True, persona_name=pname)
            preds = harness.predict_next(
                ch, letter_mode=True, rollout_steps=max(1, min(8, int(steps))), speaker=sp
            )
            _, artic, phones = harness.interpreter.encode_text(ch, letter_mode=True, speaker=sp, rng=self.rng)
            in_wav = synthesize_waveform(artic, speaker=sp, seed=1)
            in_url = self._put_audio(_wav_bytes(in_wav))
            return {
                "model": model,
                "input_letter": ch,
                "input_phonemes": phones,
                "persona": sp.name,
                "audio_input": in_url,
                "steps": [
                    {
                        "step": p["step"],
                        "top1": p["top1"],
                        "top1_sim": round(float(p["top1_sim"]), 4),
                        "top_predictions": [(k, round(float(v), 4)) for k, v in p["top_predictions"]],
                        "confidence": round(float(p["confidence"]), 4),
                    }
                    for p in preds
                ],
            }


def make_handler(backend: LiveLanguageBackend) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # keep logs concise
            print(f"[web] {self.address_string()} - {fmt % args}")

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, raw: bytes, content_type: str, *, cache_control: str = "no-cache") -> None:
            total = len(raw)
            range_hdr = self.headers.get("Range")
            if range_hdr and range_hdr.startswith("bytes="):
                spec = range_hdr[6:].split(",")[0].strip()
                parts = spec.split("-")
                try:
                    start = int(parts[0]) if parts[0] else 0
                    end = int(parts[1]) if (len(parts) > 1 and parts[1]) else total - 1
                    start = max(0, min(start, total - 1))
                    end = max(start, min(end, total - 1))
                except ValueError:
                    start, end = 0, total - 1
                chunk = raw[start : end + 1]
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", content_type)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Cache-Control", cache_control)
                self.end_headers()
                self.wfile.write(chunk)
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(total))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/status":
                self._send_json(backend.status())
                return

            if path == "/api/arena/live":
                self._send_json(backend.arena_live())
                return

            if path == "/api/experiment_log":
                self._send_json({"entries": backend.experiment_log()})
                return

            if path == "/api/speak_persona":
                qs = parse_qs(parsed.query)
                persona = qs.get("persona", ["maya_motherese"])[0]
                text = qs.get("text", ["mama"])[0][:64]
                letter = qs.get("letter", ["0"])[0] in ("1", "true", "yes")
                wav = backend.speak_persona_wav(persona, text, letter_mode=letter)
                self._send_bytes(wav, "audio/wav", cache_control="no-store")
                return

            if path.startswith("/api/live_audio/") and path.endswith(".wav"):
                aid = path[len("/api/live_audio/") : -4]
                raw = backend.get_audio(aid)
                if raw is None:
                    self._send_json({"error": "audio expired or not found"}, status=404)
                else:
                    self._send_bytes(raw, "audio/wav", cache_control="no-store")
                return

            # Serve static files strictly inside report_dir
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            target = (backend.report_dir / rel).resolve()
            try:
                target.relative_to(backend.report_dir)
            except ValueError:
                self.send_error(HTTPStatus.FORBIDDEN)
                return

            if not target.exists() or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            ctype, _ = mimetypes.guess_type(str(target))
            if target.suffix == ".md":
                ctype = "text/markdown; charset=utf-8"
            elif target.suffix == ".json":
                ctype = "application/json; charset=utf-8"
            elif target.suffix == ".wav":
                ctype = "audio/wav"
            elif not ctype:
                ctype = "application/octet-stream"
            elif ctype.startswith("text/"):
                ctype = f"{ctype}; charset=utf-8"

            raw = target.read_bytes()
            cache = "no-cache" if target.suffix in (".html", ".json", ".md") else "public, max-age=300"
            self._send_bytes(raw, ctype, cache_control=cache)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(min(length, 65536)) if length > 0 else b"{}"
            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
            except Exception:
                self._send_json({"error": "invalid JSON body"}, status=400)
                return

            if path == "/api/talk":
                text = str(payload.get("text", "")).strip()[:80]
                if not text:
                    self._send_json({"error": "text is required"}, status=400)
                    return
                res = backend.talk(
                    text,
                    persona=payload.get("persona"),
                    learn=bool(payload.get("learn", False)),
                    social_feedback=bool(payload.get("social_feedback", True)),
                    model=str(payload.get("model", "exp2")),
                )
                self._send_json(res)
                return

            if path == "/api/babble":
                self._send_json(backend.babble(model=str(payload.get("model", "exp2"))))
                return

            if path == "/api/arena/talk_all":
                text = str(payload.get("text", "")).strip()[:80]
                if not text:
                    self._send_json({"error": "text is required"}, status=400)
                    return
                res = backend.talk_all_arena(
                    text,
                    persona=payload.get("persona"),
                    learn=bool(payload.get("learn", False)),
                )
                self._send_json(res)
                return

            if path == "/api/predict":
                letter = str(payload.get("letter", "A")).strip()
                res = backend.predict(
                    letter,
                    persona=payload.get("persona"),
                    steps=int(payload.get("steps", 5)),
                    model=str(payload.get("model", "exp1")),
                )
                self._send_json(res)
                return

            self._send_json({"error": f"unknown endpoint {path}"}, status=404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Host NeuroGenesis V2 Acoustic Language Report & Live Lab")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=4178)
    parser.add_argument("--report-dir", type=str, default="reports/v2_language")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/language")
    args = parser.parse_args()

    backend = LiveLanguageBackend(Path(args.report_dir), Path(args.ckpt_dir))
    server = ThreadingHTTPServer((args.host, int(args.port)), make_handler(backend))
    print(f"NeuroGenesis V2 Acoustic Language Lab serving {backend.report_dir} on http://{args.host}:{args.port}")
    print(f"  Loaded checkpoints: exp1={backend.exp1 is not None}, exp2={backend.exp2 is not None}, exp3={backend.exp3 is not None}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
