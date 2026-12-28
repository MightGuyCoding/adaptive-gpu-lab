"""CPU-only, forced-choice Qwen2.5 0.5B precision sensitivity test."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / ".quality_model"
SUBJECTS = ("astronomy conceptual_physics elementary_mathematics global_facts "
            "high_school_geography high_school_psychology sociology "
            "world_religions philosophy prehistory").split()
LETTERS = "ABCD"
SEED = 41207


def check_file(name, sha):
    with (DATA / name).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Wrong or incomplete file {name}")


def questions(tok):
    check_file("mmlu.csv", "15b6785d49e0012602e089558a7a0dfb916baf97e9295aa25b48062f13c6afbb")
    rng = random.Random(SEED)
    with (DATA / "mmlu.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    rng.shuffle(rows)
    result = []
    for subject in SUBJECTS:
        group = []
        for row in rows:
            if row["Subject"] != subject:
                continue
            options = "\n".join(f"{key}. {row[key]}" for key in LETTERS)
            prompt = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                      "<|im_start|>user\nChoose the correct answer. Reply with only the letter.\n"
                      f"{row['Question']}\n{options}<|im_end|>\n<|im_start|>assistant\n")
            ids = tok.encode(prompt).ids
            if len(ids) <= 128:
                group.append((subject+"/"+row[""], subject, row["Answer"], ids))
            if len(group) == 16:
                break
        assert len(group) == 16, subject
        result.extend(group)
    return result


def load_weights():
    # Read only the pinned BF16 tensors, mapped on demand to keep RAM usage low.
    name = "model.safetensors"
    check_file(name, "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe")
    path = DATA / name
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    data = torch.from_file(str(path), dtype=torch.bfloat16, size=path.stat().st_size // 2)
    tensors = {}
    for key, spec in header.items():
        if key == "__metadata__":
            continue
        assert spec["dtype"] == "BF16"
        a, b = spec["data_offsets"]
        tensors[key] = data[(8+n+a)//2:(8+n+b)//2].view(spec["shape"])
    return tensors


def quant(w, bits):
    if bits == 16:
        return w.float()
    limit = 2**(bits-1) - 1
    g = w.float().view(-1, 64)
    scale = g.abs().amax(1, keepdim=True).clamp_min_(1e-12).div_(limit)
    return g.div_(scale).round_().clamp_(-limit, limit).mul_(scale).view_as(w)


def map_depth(bits):
    if len(bits) != 64 or not set(bits) <= {4, 5, 8}:
        raise ValueError("Expected 64 Q4/Q5/Q8 entries")
    mapped = [bits[(2*i+1)*64//48] for i in range(24)]
    # Retain a lone exception that would otherwise vanish during downsampling.
    if len(set(mapped)) == 1 and bits.count(mapped[0]) == 63:
        i = next(i for i,b in enumerate(bits) if b != mapped[0])
        mapped[i*24//64] = bits[i]
    return mapped


@torch.inference_mode()
def forward(weights, prompts, choices, bits):
    # Qwen2 grouped-query attention. Right padding comes after the scored
    # position, so causal attention excludes it without a separate pad mask.
    batch = len(prompts)
    length = max(map(len, prompts))
    ids = torch.tensor([p + [0]*(length-len(p)) for p in prompts])
    emb = weights["model.embed_tokens.weight"]
    x = emb[ids].float()
    freq = torch.outer(torch.arange(length).float(), 1e6**(-torch.arange(0, 64, 2)/64))
    cos, sin = freq.repeat(1, 2).cos(), freq.repeat(1, 2).sin()

    def rotate(y):
        a, b = y.chunk(2, dim=-1)
        return y*cos + torch.cat((-b, a), -1)*sin

    def norm(y, key):
        return F.rms_norm(y, (896,), weights[key+".weight"].float(), 1e-6)

    for i, width in enumerate(bits):
        prefix = f"model.layers.{i}."

        def linear(y, name):
            key = prefix + name + "_proj"
            bias = weights.get(key+".bias")
            return F.linear(y, quant(weights[key+".weight"], width),
                            None if bias is None else bias.float())

        u = norm(x, prefix+"input_layernorm")
        q, k, v = [linear(u, "self_attn."+s).view(batch, length, -1, 64).transpose(1, 2)
                   for s in "qkv"]
        att = F.scaled_dot_product_attention(rotate(q), rotate(k).repeat_interleave(7, 1),
                                             v.repeat_interleave(7, 1), is_causal=True)
        x += linear(att.transpose(1, 2).reshape_as(x), "self_attn.o")
        u = norm(x, prefix+"post_attention_layernorm")
        gate = F.silu(linear(u, "mlp.gate"), inplace=True)
        gate.mul_(linear(u, "mlp.up"))
        x += linear(gate, "mlp.down")
        del gate
    last = x[torch.arange(batch), [len(p)-1 for p in prompts]]
    return F.linear(norm(last, "model.norm"), emb[choices].float())


def compare(pred, base, truth):
    delta = [int(p == t)-int(b == t) for p, b, t in zip(pred, base, truth, strict=True)]
    n = len(delta)
    rng = random.Random(SEED)
    draws = sorted(100*sum(rng.choices(delta, k=n))/n for _ in range(10000))
    return dict(correct=sum(p == t for p, t in zip(pred, truth)),
                changed=sum(p != b for p, b in zip(pred, base)),
                lost=delta.count(-1), recovered=delta.count(1),
                delta_pp=100*sum(delta)/n, paired_interval_pp=[draws[249], draws[9749]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, default=ROOT/"precision_candidates.json")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    check_file("tokenizer.json", "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539")
    tok = Tokenizer.from_file(str(DATA/"tokenizer.json"))
    rows = questions(tok)
    choices = [tok.token_to_id(c) for c in LETTERS]
    assert all(tok.encode(c).ids == [t] for c, t in zip(LETTERS, choices))
    truth = "".join(r[2] for r in rows)
    assert len(set(r[0] for r in rows)) == len(set(tuple(r[3]) for r in rows)) == len(rows)
    result = dict(ids=[r[0] for r in rows], subjects=SUBJECTS, truth=truth, runs={})
    out = ROOT/"precision_quality.json"
    cache = json.loads(out.read_text()) if args.resume and out.exists() else {}
    if cache and (cache["ids"] != result["ids"] or cache["truth"] != truth):
        raise ValueError("Different question set, rerun without --resume")
    weights = load_weights()
    configs = {"Q8":[8]*24, "BF16":[16]*24, "Q5":[5]*24, "Q4":[4]*24}
    if args.candidates.exists():
        for c in json.loads(args.candidates.read_text())["candidates"]:
            configs["mix_"+c["name"]] = map_depth(c["bits"])
    # Supplement the frozen training picks with any frequently used test
    # snapshot. This is diagnostic only and never feeds back into selection.
    replay = ROOT/"precision_ablation.json"
    if replay.exists():
        for rig in json.loads(replay.read_text())["rigs"].values():
            for row in rig["dynamic"]["share"]:
                if row["fraction"] >= .1:
                    mapped = map_depth(list(map(int, row["bits"])))
                    if mapped not in configs.values():
                        configs["snapshot_"+row["bits"]] = mapped
    for name, bits in configs.items():
        run = next((r for r in cache.get("runs", {}).values() if r["bits"] == bits), None)
        if run is None:
            logits = torch.cat([forward(weights, [r[3] for r in rows[j:j+args.batch]], choices, bits)
                                for j in range(0, len(rows), args.batch)])
            pred = "".join(LETTERS[i] for i in logits.argmax(-1))
            loss = F.cross_entropy(logits, torch.tensor([LETTERS.index(t) for t in truth]))
            run = dict(bits=bits, answers=pred, choice_loss=loss.item())
        result["runs"][name] = run
        stats = compare(run["answers"], result["runs"]["Q8"]["answers"], truth)
        run.update(stats)
        print(name, stats, flush=True)
        tmp = out.with_suffix(".tmp")
        saved = {k:r for k,r in cache.get("runs", {}).items() if configs.get(k) == r["bits"]}
        tmp.write_text(json.dumps({**result, "runs":{**saved, **result["runs"]}}, indent=2)+"\n")
        tmp.replace(out)
    out.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
