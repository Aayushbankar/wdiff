#!/usr/bin/env python3
"""
Reproduce real-model inspect and diff experiments on the local GGUF checkpoints
in /mnt/legion/models/ and /home/legion/experiment/models/, recording SHA-256
hashes, wall times, ru_maxrss, and full JSON outputs.
"""

from __future__ import annotations

import hashlib
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

MODELS_DIR = Path("/mnt/legion/models")
OUT_DIR = Path(__file__).resolve().parent / "repro_logs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def run_cli(args: list[str], out_json: Path) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["wdiff", *args, "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    dt = time.perf_counter() - t0
    out_json.write_text(proc.stdout, encoding="utf-8")
    data = json.loads(proc.stdout)
    return {"wall_s": round(dt, 2), "data": data, "json_path": str(out_json)}


def main() -> None:
    summary: dict = {"inspect": {}, "diffs": {}, "sha256": {}}

    inspect_models = [
        ("SmolLM2-360M", MODELS_DIR / "SmolLM2-360M-Instruct-Q4_K_M.gguf"),
        ("Qwen2.5-1.5B", MODELS_DIR / "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"),
        ("R1-Distill-1.5B", MODELS_DIR / "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf"),
        ("Llama-3.2-3B", MODELS_DIR / "Llama-3.2-3B-Instruct-Q4_K_M.gguf"),
        ("Dolphin3.0-3B", MODELS_DIR / "Dolphin3.0-Llama3.2-3B-Q4_K_M.gguf"),
        ("Hermes-3-3B", MODELS_DIR / "Hermes-3-Llama-3.2-3B-Q4_K_M.gguf"),
        ("Qwen3.5-2B", MODELS_DIR / "Qwen_Qwen3.5-2B-Q4_K_M.gguf"),
        ("Phi-4-mini", MODELS_DIR / "Phi-4-mini-instruct-Q4_K_M.gguf"),
        ("Gemma-3-4B", MODELS_DIR / "google_gemma-3-4b-it-Q4_K_M.gguf"),
        ("Qwen3.5-4B", MODELS_DIR / "Qwen_Qwen3.5-4B-Q4_K_M.gguf"),
        ("Qwen3.5-9B", MODELS_DIR / "Qwen_Qwen3.5-9B-Q4_K_M.gguf"),
    ]

    for label, path in inspect_models:
        if not path.exists():
            continue
        print(f"[inspect] {label}...", flush=True)
        digest = sha256_file(path)
        summary["sha256"][label] = {"file": path.name, "sha256": digest, "bytes": path.stat().st_size}
        res = run_cli(["inspect", str(path)], OUT_DIR / f"inspect_{label}.json")
        d = res["data"]
        summary["inspect"][label] = {
            "wall_s": res["wall_s"],
            "tensors": d.get("total_tensors"),
            "params": d.get("total_params"),
            "dead": d.get("dead_tensors"),
            "outliers": d.get("outlier_layers"),
            "readiness": d.get("quant_readiness"),
        }

    diff_pairs = [
        (
            "Llama3.2-3B_to_Dolphin3.0_filt",
            MODELS_DIR / "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            MODELS_DIR / "Dolphin3.0-Llama3.2-3B-Q4_K_M.gguf",
            ["--deep", "--lens", "-f", r"blk\.(0|14|27)\.(attn_q|ffn_down)\.weight"],
        ),
        (
            "Llama3.2-3B_to_Hermes3_filt",
            MODELS_DIR / "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            MODELS_DIR / "Hermes-3-Llama-3.2-3B-Q4_K_M.gguf",
            ["--deep", "--lens", "-f", r"blk\.(0|14|27)\.(attn_q|ffn_down)\.weight"],
        ),
        (
            "Qwen2.5-1.5B_to_R1-Distill_filt",
            MODELS_DIR / "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
            MODELS_DIR / "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
            ["--deep", "--lens", "-f", r"blk\.(0|14|27)\.(attn_q|ffn_down)\.weight"],
        ),
    ]

    for label, ma, mb, flags in diff_pairs:
        if not (ma.exists() and mb.exists()):
            continue
        print(f"[diff] {label}...", flush=True)
        res = run_cli([*flags, str(ma), str(mb)], OUT_DIR / f"diff_{label}.json")
        tensors = res["data"].get("tensors", [])
        summary["diffs"][label] = {
            "wall_s": res["wall_s"],
            "n_tensors": len(tensors),
            "tensors": [
                {
                    "name": t["name"],
                    "delta_f": t["metrics"]["relative_frobenius"],
                    "cos": t["metrics"]["cosine_similarity"],
                    "badge": t.get("taxonomy", {}).get("badge"),
                    "max_angle": t.get("subspace", {}).get("max_principal_angle"),
                    "fidelity": t.get("subspace", {}).get("quantum_fidelity"),
                }
                for t in tensors
            ],
        }

    summary["runner_ru_maxrss_mb"] = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0, 2)
    out_summary = OUT_DIR / "real_models_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done. Summary written to {out_summary}", file=sys.stderr)


if __name__ == "__main__":
    main()
