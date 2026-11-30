"""Minimal zero-dependency YAML/JSON config loader and V2 genome specification."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _parse_scalar(text: str) -> Any:
    s = text.strip()
    if not s or s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def load_yaml_or_json(path: Path | str) -> dict[str, Any]:
    """Parse JSON or clean indentation-based YAML (mappings, lists, comments, scalars)."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    stripped = raw.lstrip()
    if stripped.startswith("{"):
        return json.loads(raw)

    lines: list[tuple[int, str]] = []
    for line in raw.splitlines():
        # Strip inline comments outside quotes.
        in_single = in_double = False
        cleaned = []
        for ch in line:
            if ch == "'" and not in_double:
                in_single = not in_single
            elif ch == '"' and not in_single:
                in_double = not in_double
            elif ch == "#" and not in_single and not in_double:
                break
            cleaned.append(ch)
        s = "".join(cleaned).rstrip()
        if not s.strip():
            continue
        indent = len(s) - len(s.lstrip(" "))
        lines.append((indent, s.lstrip(" ")))

    def parse_block(idx: int, base_indent: int) -> tuple[Any, int]:
        if idx >= len(lines):
            return {}, idx
        indent, content = lines[idx]
        if content.startswith("- "):
            arr = []
            while idx < len(lines) and lines[idx][0] == base_indent and lines[idx][1].startswith("- "):
                item_str = lines[idx][1][2:].strip()
                idx += 1
                if item_str:
                    arr.append(_parse_scalar(item_str))
                elif idx < len(lines) and lines[idx][0] > base_indent:
                    val, idx = parse_block(idx, lines[idx][0])
                    arr.append(val)
            return arr, idx

        mapping: dict[str, Any] = {}
        while idx < len(lines) and lines[idx][0] == base_indent:
            _, line_text = lines[idx]
            if ":" not in line_text:
                raise ValueError(f"Invalid YAML line: {line_text}")
            key, rest = line_text.split(":", 1)
            key = key.strip().strip('"').strip("'")
            rest = rest.strip()
            idx += 1
            if rest:
                mapping[key] = _parse_scalar(rest)
            elif idx < len(lines) and lines[idx][0] > base_indent:
                val, idx = parse_block(idx, lines[idx][0])
                mapping[key] = val
            else:
                mapping[key] = {}
        return mapping, idx

    if not lines:
        return {}
    obj, _ = parse_block(0, lines[0][0])
    if not isinstance(obj, dict):
        raise ValueError("Top-level config must be a mapping")
    return obj


# Fast episodic memory mechanism codes (Section 7.2)
FAST_MEMORY_RULES = (
    "normalized_delta",     # 0: V1 normalized local delta rule (baseline benchmark)
    "hebbian",              # 1: Oja-normalized Hebbian associative memory
    "sparse_distributed",   # 2: Kanerva-style sparse distributed associative memory (k-WTA)
    "hopfield",             # 3: Modern Hopfield-style attractor recall (softmax/beta energy)
    "spike_binding",        # 4: Spike-based coincidence associative binding (pre-post spikes)
    "dendritic_coincidence",  # 5: Two-compartment dendritic coincidence binding
)

NEURON_TYPES = ("lif", "adex")

# Initial neural organism genome matching Section 4 (456 initial units)
DEFAULT_GENOME_V2: dict[str, Any] = {
    # Population sizes (total initial = 32+64+128+128+64+16+16+8 = 456)
    "n_sensory": 32,
    "n_wm": 64,
    "n_fast": 128,
    "n_slow": 128,
    "n_pred": 64,
    "n_value": 16,
    "n_motor": 16,
    "n_mod": 8,
    # Neuron dynamics (Section 6)
    "neuron_type": 0,           # 0=LIF, 1=AdEx
    "exc_fraction": 0.80,
    "threshold": 1.00,
    "membrane_decay": 0.78,
    "adaptation_inc": 0.08,
    "adaptation_decay": 0.88,
    "refractory": 1,
    "stp_u": 0.25,              # Tsodyks-Markram baseline release probability
    "stp_tau_f": 6.0,           # Facilitation time constant (ticks)
    "stp_tau_d": 5.0,           # Depression recovery time constant (ticks)
    "inhibition_strength": 0.35,
    "motor_wta_inhib": 0.45,
    "settle_steps": 5,
    "dendritic_gain": 1.35,
    # Topology & connectivity
    "density_ff": 0.14,
    "density_rec": 0.10,
    "inter_module_gain": 0.75,
    "weight_scale": 0.42,
    "max_delay": 3,
    "bandwidth_k": 10,          # Active sparse memory assembly size
    # Plasticity, memory, & multi-timescale eligibility (Sections 7 & 8)
    "fast_rule": 0,             # 0..5 index into FAST_MEMORY_RULES
    "binding_rate": 0.92,
    "stdp_rate": 0.015,
    "stdp_window": 4.5,
    "elig_fast_decay": 0.55,
    "elig_med_decay": 0.82,
    "elig_slow_decay": 0.93,
    "elig_mix": 0.45,
    "memory_decay": 0.00025,
    "consolidation_rate": 0.05,
    "replay_freq": 8,
    "structural_rate": 0.012,
    "prune_threshold": 0.04,
    # Neuromodulation, drives, & predictive computation (Sections 9 & 10)
    "da_gain": 1.0,
    "ne_threshold": 0.08,
    "ach_explore": 0.18,
    "serotonin_quiescence": 0.55,
    "wm_toggle_mod": 0.85,
    "pred_horizon": 1.30,
    "rollout_depth": 1,         # Recurrent neural predictive settling passes (0..2)
    "hopfield_beta": 4.0,
    "autonomy_level": 3,        # 3 = full neural-native V2 (default)
    # 9th Brain Region: Acoustic Language Cortex (opt-in; preserves all V2 thermal benchmarks by default)
    "enable_language": False,
    "n_auditory": 72,
    "n_lexicon": 320,
    "n_vocal": 64,
    "lang_k": 4,
    "lang_lex_lr": 0.26,
    "lang_seq_lr": 0.45,
    "lang_vocal_diva_lr": 0.20,
    "lang_vocal_rl_lr": 0.65,
    "lang_feedback_mode": "baseline",
}

# (low, high, kind, log_scale)
GENE_SPEC_V2: dict[str, tuple[float, float, str, bool]] = {
    "n_sensory": (16, 128, "int", False),
    "n_wm": (16, 256, "int", False),
    "n_fast": (32, 512, "int", False),
    "n_slow": (32, 512, "int", False),
    "n_pred": (16, 256, "int", False),
    "n_value": (4, 64, "int", False),
    "n_motor": (8, 64, "int", False),
    "n_mod": (2, 32, "int", False),
    "neuron_type": (0, 1, "cat", False),
    "exc_fraction": (0.50, 0.95, "float", False),
    "threshold": (0.45, 2.00, "float", False),
    "membrane_decay": (0.40, 0.95, "float", False),
    "adaptation_inc": (0.0, 0.40, "float", False),
    "adaptation_decay": (0.50, 0.97, "float", False),
    "refractory": (0, 4, "int", False),
    "stp_u": (0.05, 0.65, "float", False),
    "stp_tau_f": (1.5, 20.0, "float", True),
    "stp_tau_d": (1.5, 20.0, "float", True),
    "inhibition_strength": (0.05, 1.20, "float", False),
    "motor_wta_inhib": (0.10, 1.50, "float", False),
    "settle_steps": (3, 10, "int", False),
    "dendritic_gain": (0.40, 2.80, "float", False),
    "density_ff": (0.05, 0.40, "float", False),
    "density_rec": (0.03, 0.35, "float", False),
    "inter_module_gain": (0.20, 1.80, "float", False),
    "weight_scale": (0.10, 1.20, "float", False),
    "max_delay": (1, 5, "int", False),
    "bandwidth_k": (4, 24, "int", False),
    "fast_rule": (0, 5, "cat", False),
    "binding_rate": (0.20, 1.00, "float", False),
    "stdp_rate": (0.001, 0.08, "float", True),
    "stdp_window": (1.5, 12.0, "float", False),
    "elig_fast_decay": (0.20, 0.80, "float", False),
    "elig_med_decay": (0.60, 0.94, "float", False),
    "elig_slow_decay": (0.78, 0.985, "float", False),
    "elig_mix": (0.05, 0.95, "float", False),
    "memory_decay": (0.00002, 0.015, "float", True),
    "consolidation_rate": (0.005, 0.35, "float", True),
    "replay_freq": (2, 24, "int", False),
    "structural_rate": (0.0, 0.08, "float", False),
    "prune_threshold": (0.01, 0.20, "float", False),
    "da_gain": (0.20, 2.50, "float", False),
    "ne_threshold": (0.02, 0.25, "float", False),
    "ach_explore": (0.01, 0.50, "float", True),
    "serotonin_quiescence": (0.05, 1.50, "float", False),
    "wm_toggle_mod": (0.0, 1.25, "float", False),
    "pred_horizon": (0.60, 2.60, "float", False),
    "rollout_depth": (0, 2, "int", False),
    "hopfield_beta": (1.0, 12.0, "float", False),
}

GENE_KEYS_V2 = tuple(GENE_SPEC_V2.keys())


def sanitize_genome_v2(genome: dict[str, Any] | None = None) -> dict[str, Any]:
    out = dict(DEFAULT_GENOME_V2)
    if genome:
        out.update(genome)
    for k, (lo, hi, kind, _) in GENE_SPEC_V2.items():
        v = float(out[k])
        if not math.isfinite(v):
            v = float(DEFAULT_GENOME_V2[k])
        v = min(float(hi), max(float(lo), v))
        out[k] = int(round(v)) if kind in ("int", "cat") else float(v)
    out["bandwidth_k"] = min(int(out["bandwidth_k"]), max(2, int(out["n_fast"]) // 2))
    out["autonomy_level"] = int(out.get("autonomy_level", 3))
    out["enable_language"] = bool(out.get("enable_language", False))
    out["n_auditory"] = max(24, int(round(float(out.get("n_auditory", 72)))))
    out["n_lexicon"] = max(48, int(round(float(out.get("n_lexicon", 192)))))
    out["n_vocal"] = max(24, int(round(float(out.get("n_vocal", 64)))))
    out["lang_k"] = max(3, min(out["n_lexicon"] // 6, int(round(float(out.get("lang_k", 6))))))
    out["lang_lex_lr"] = float(np.clip(float(out.get("lang_lex_lr", 0.28)), 0.02, 0.8))
    out["lang_seq_lr"] = float(np.clip(float(out.get("lang_seq_lr", 0.35)), 0.02, 0.9))
    out["lang_vocal_diva_lr"] = float(np.clip(float(out.get("lang_vocal_diva_lr", 0.22)), 0.01, 0.7))
    out["lang_vocal_rl_lr"] = float(np.clip(float(out.get("lang_vocal_rl_lr", 0.38)), 0.02, 0.9))
    fm = str(out.get("lang_feedback_mode", "baseline"))
    out["lang_feedback_mode"] = fm if fm in ("baseline", "positive_da", "dual_pos_neg") else "baseline"
    return out


def random_genome_v2(rng: np.random.Generator, allow_all_rules: bool = True) -> dict[str, Any]:
    g = dict(DEFAULT_GENOME_V2)
    for k, (lo, hi, kind, log_scale) in GENE_SPEC_V2.items():
        if kind == "cat":
            if k == "fast_rule" and not allow_all_rules:
                g[k] = 0
            else:
                g[k] = int(rng.integers(int(lo), int(hi) + 1))
        elif log_scale:
            v = float(np.exp(rng.uniform(math.log(lo), math.log(hi))))
            g[k] = int(round(v)) if kind == "int" else v
        else:
            v = float(rng.uniform(lo, hi))
            g[k] = int(round(v)) if kind == "int" else v
    return sanitize_genome_v2(g)


def genome_vector_v2(genome: dict[str, Any]) -> np.ndarray:
    g = sanitize_genome_v2(genome)
    vec = []
    for k, (lo, hi, kind, log_scale) in GENE_SPEC_V2.items():
        v = float(g[k])
        if log_scale:
            vec.append((math.log(max(v, lo)) - math.log(lo)) / max(1e-9, math.log(hi) - math.log(lo)))
        else:
            vec.append((v - lo) / max(1e-9, hi - lo))
    return np.asarray(vec, dtype=float)


def total_units(genome: dict[str, Any]) -> int:
    g = sanitize_genome_v2(genome)
    base = int(
        g["n_sensory"] + g["n_wm"] + g["n_fast"] + g["n_slow"]
        + g["n_pred"] + g["n_value"] + g["n_motor"] + g["n_mod"]
    )
    if g.get("enable_language", False):
        base += int(g["n_auditory"] + g["n_lexicon"] + g["n_vocal"])
    return base
