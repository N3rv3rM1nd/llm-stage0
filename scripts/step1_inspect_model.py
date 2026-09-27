"""Stage 0 / Task 1: load a small model and print the shape of every layer.

    python scripts/step1_inspect_model.py
    python scripts/step1_inspect_model.py --all
    python scripts/step1_inspect_model.py --model Qwen/Qwen2.5-0.5B --no-trace

Goal: be able to derive every shape by hand and explain where each dimension comes from.
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils_shapes import (  # noqa: E402
    ShapeTracer,
    access,
    count_params,
    fmt_shape,
    human_count,
    print_kv,
)

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--dtype", default="float32", choices=sorted(DTYPES))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--text", default="Attention is all you need")
    ap.add_argument("--detail-layers", type=int, default=1, help="how many layers to print in full detail")
    ap.add_argument("--all", action="store_true", help="print every layer in full detail")
    ap.add_argument("--no-trace", action="store_true", help="skip the forward hook shape trace")
    return ap.parse_args()


def rule(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def main() -> int:
    args = parse_args()
    dtype = DTYPES[args.dtype]

    rule(f"A. config — {args.model}")
    cfg = AutoConfig.from_pretrained(args.model)
    print_kv("model_type", getattr(cfg, "model_type", "?"))
    print_kv("architectures", getattr(cfg, "architectures", "?"))
    print_kv("hidden_size (d_model)", cfg.hidden_size)
    print_kv("num_hidden_layers (L)", cfg.num_hidden_layers)
    print_kv("num_attention_heads (H)", cfg.num_attention_heads)
    n_kv = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    print_kv("num_key_value_heads (G)", n_kv)
    print_kv("intermediate_size (d_ff)", cfg.intermediate_size)
    print_kv("vocab_size (V)", cfg.vocab_size)
    print_kv("max_position_embeddings", getattr(cfg, "max_position_embeddings", "?"))
    print_kv("tie_word_embeddings", getattr(cfg, "tie_word_embeddings", False))

    rule("B. derived attention geometry")
    d_model = cfg.hidden_size
    n_heads = cfg.num_attention_heads
    d_head = d_model // n_heads
    n_rep = n_heads // n_kv
    print_kv("d_head = d_model / H", f"{d_model} / {n_heads} = {d_head}")
    print(f"  note: H is derived from a target d_head, not the other way around "
          f"(H={n_heads} is not a power of two)")
    print_kv("GQA n_rep = H / G", f"{n_heads} / {n_kv} = {n_rep}")    #GQA VS MHA: GQA means that several Q tensors share the same kv tensor
    print_kv("q_proj out_features", d_model)
    print_kv("k_proj out_features", n_kv * d_head)
    print_kv("v_proj out_features", n_kv * d_head)
    print_kv("o_proj in_features", n_heads * d_head)
    print_kv("exact divisibility", f"d_model % H == 0 -> {d_model % n_heads == 0}")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model.eval()
    model.to(args.device)
    n_params = count_params(model)
    print_kv("tokenizer", type(tok).__name__)
    print_kv("params (total)", f"{human_count(n_params)}  ({n_params:,})")

    rule("C. state_dict shapes")
    L = cfg.num_hidden_layers
    detail = L if args.all else min(args.detail_layers, L)
    for i in range(detail):
        print(f"\n  [layer {i}]")
        for name, t in model.state_dict().items():
            if name.startswith(f"model.layers.{i}.") or name == "model.embed_tokens.weight":
                print(f"    {name:<58} {fmt_shape(tuple(t.shape)):<20} {human_count(t.numel()):>9}")

    print("\n  [all layers, attention projections]")
    print(f"    {'layer':<7}{'q_proj':<20}{'k_proj':<20}{'v_proj':<20}{'o_proj':<20}{'gate/up':<20}{'down':<20}")
    sd = model.state_dict()
    for i in range(L):
        p = f"model.layers.{i}."
        def sh(k):
            return fmt_shape(tuple(sd[k].shape)) if k in sd else "<tied>"
        print(f"    {i:<7}"
              f"{sh(p + 'self_attn.q_proj.weight'):<20}"
              f"{sh(p + 'self_attn.k_proj.weight'):<20}"
              f"{sh(p + 'self_attn.v_proj.weight'):<20}"
              f"{sh(p + 'self_attn.o_proj.weight'):<20}"
              f"{sh(p + 'mlp.gate_proj.weight'):<20}"
              f"{sh(p + 'mlp.down_proj.weight'):<20}")

    print("\n  [non-layer tensors]")
    for name, t in sd.items():
        if not name.startswith("model.layers."):
            print(f"    {name:<58} {fmt_shape(tuple(t.shape)):<20} {human_count(t.numel()):>9}")
    if "lm_head.weight" not in sd:
        print(f"    {'lm_head.weight':<58} {'<tied to embed_tokens>':<20}")

    rule("D. parameter accounting")
    layer_param = sum(v.numel() for k, v in sd.items() if k.startswith("model.layers.0."))
    embed_param = sd["model.embed_tokens.weight"].numel()
    norm_param = sd["model.norm.weight"].numel()
    print_kv("per-layer params", f"{human_count(layer_param)}  ({layer_param:,})")
    print_kv("embed_tokens", f"{human_count(embed_param)}  ({embed_param:,})")
    print_kv("final norm", f"{human_count(norm_param)}  ({norm_param:,})")
    print_kv("L * per-layer", f"{human_count(L * layer_param)}  ({L * layer_param:,})")
    print_kv("sum (lm_head tied)", f"{human_count(L * layer_param + embed_param + norm_param)}")

    if not args.no_trace:
        rule("E. forward hook shape trace (every Linear / Embedding)")
        enc = tok(args.text, return_tensors="pt").to(args.device)
        print(f"  input_ids {fmt_shape(tuple(enc['input_ids'].shape))}  text={args.text!r}\n")
        with torch.no_grad(), ShapeTracer(model) as tracer:
            out = model(**enc)
        tracer.print()
        print(f"\n  final logits {fmt_shape(tuple(out.logits.shape))}")

    rule("F. dry-run: tensor shapes inside one attention block")
    B = 1
    T = tuple(tok(args.text, return_tensors="pt")["input_ids"].shape)[1]
    print(f"  assume B={B}, T={T}, H={n_heads}, d_head={d_head}\n")
    x = torch.randn(B, T, d_model)
    q = torch.randn(B, n_heads, T, d_head)
    k = torch.randn(B, n_kv, T, d_head)
    v = torch.randn(B, n_kv, T, d_head)
    print_kv("x (input)", fmt_shape(tuple(x.shape)))
    print_kv("q after reshape+transpose", fmt_shape(tuple(q.shape)))
    print_kv("k (GQA: only G heads)", fmt_shape(tuple(k.shape)))
    print_kv("v (GQA: only G heads)", fmt_shape(tuple(v.shape)))
    print_kv("k repeated to H heads", fmt_shape((B, n_heads, T, d_head)))
    print_kv("scores q @ k.T", fmt_shape((B, n_heads, T, T)))
    print_kv("causal mask M", fmt_shape((T, T)))
    print_kv("attn weights", fmt_shape((B, n_heads, T, T)))
    print_kv("output (attn @ v)", fmt_shape((B, n_heads, T, d_head)))
    print_kv("merged heads", fmt_shape((B, T, n_heads * d_head)))
    print_kv("after o_proj", fmt_shape((B, T, d_model)))
    qkv = (d_model * d_model) + 2 * (d_model * n_kv * d_head) + (d_model * d_model)
    print(f"\n  QKV+O 参数量（单层）= {qkv:,}")
    print(f"    q_proj {d_model}*{d_model} = {d_model * d_model:,}")
    print(f"    k_proj {d_model}*{n_kv * d_head} = {d_model * n_kv * d_head:,}   (GQA: 只有 {n_kv} 个头)")
    print(f"    v_proj {d_model}*{n_kv * d_head} = {d_model * n_kv * d_head:,}")
    print(f"    o_proj {d_model}*{d_model} = {d_model * d_model:,}")
    print("\nDONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


torch.add()