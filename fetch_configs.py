"""Download model configs used to map measured models onto simulator inputs."""
import json
import sys
import urllib.request
from pathlib import Path

REPOS = {
    "Qwen3.5 4B": "Qwen/Qwen3.5-4B",
    "Qwen3.5 9B": "Qwen/Qwen3.5-9B",
    "Qwen3-VL 8B": "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen3.6 27B": "Qwen/Qwen3.6-27B",
    "Qwen3.8 27B": "Qwen/Qwen3.8-27B",
    "Gemma 4 12B": "google/gemma-4-12B-it",
    "Gemma 4 31B": "google/gemma-4-31B-it",
    "Mistral Small 3.2 24B": "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
}
# Mixture-of-experts configs fetched separately with --moe (dense configs are not refetched).
MOE_REPOS = {
    "Qwen3-Coder 30B-A3B": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    "Qwen3.6 35B-A3B": "Qwen/Qwen3.6-35B-A3B",
    "Gemma 4 26B-A4B": "google/gemma-4-26B-A4B-it",
    "gpt-oss 20B": "openai/gpt-oss-20b",
}
moe_only = "--moe" in sys.argv[1:]
out = Path(__file__).parent / "benchmarks" / "configs"
out.mkdir(exist_ok=True)
for name, repo in (MOE_REPOS if moe_only else REPOS).items():
    url = f"https://huggingface.co/{repo}/raw/main/config.json"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            cfg = json.load(r)
    except Exception as exc:  # noqa: BLE001
        print(name, "ERROR", exc)
        continue
    (out / (repo.replace("/", "__") + ".json")).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tc = cfg.get("text_config", cfg)
    interesting = {k: tc.get(k) for k in (
        "num_hidden_layers", "hidden_size", "num_attention_heads", "num_key_value_heads",
        "head_dim", "layer_types", "sliding_window", "max_position_embeddings",
        "num_local_experts", "num_experts_per_tok", "num_experts", "moe_intermediate_size",
        "intermediate_size", "vocab_size", "tie_word_embeddings") if k in tc}
    if "layer_types" in interesting:
        interesting["layer_types"] = sorted(set(interesting["layer_types"]))
    print(name, repo, "->", json.dumps(interesting))
