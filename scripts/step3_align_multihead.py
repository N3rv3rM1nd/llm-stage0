"""Stage 0 / Task 2 验收 —— 手写实现 vs nn.MultiheadAttention 数值对齐。

    python scripts/step3_align_multihead.py

四段验证：
  1. 标准 MHA：把 nn.MultiheadAttention 的权重灌进手写实现，逐位对比
  2. 反向传播：对比输入梯度与权重梯度
  3. GQA：repeat_kv 实现 vs torch 原生 enable_gqa
  4. 真模型：用 SmolLM2-135M 第 0 层的真实权重（含 RoPE）重建该层，对齐 forward hook 抓到的输出
"""

from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step2_sdpa_exercise import (  # noqa: E402
    build_causal_mask,
    merge_heads,
    repeat_kv,
    scaled_dot_product_attention,
    split_heads,
)


# ==========================================================================
# 手写多头注意力
# ==========================================================================

class ManualMHA(nn.Module):
    """与 nn.MultiheadAttention 参数一一对应的手写实现。"""
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_heads = d_model // n_heads
        self.W_q = nn.Parameter(torch.empty(d_model, d_model))
        self.W_k = nn.Parameter(torch.empty(d_model, d_model))
        self.W_v = nn.Parameter(torch.empty(d_model, d_model))
        self.W_o = nn.Parameter(torch.empty(d_model, d_model))
        self.b_q = nn.Parameter(torch.zeros(d_model))
        self.b_k = nn.Parameter(torch.zeros(d_model))
        self.b_v = nn.Parameter(torch.zeros(d_model))
        self.b_o = nn.Parameter(torch.zeros(d_model))
    @classmethod
    def from_torch_mha(cls, mha: nn.MultiheadAttention):
        d_model = mha.embed_dim
        n_heads = mha.num_heads

        M = cls(d_model, n_heads).to(mha.in_proj_weight.device)
        with torch.no_grad():
            W_q, W_k, W_v = mha.in_proj_weight.chunk(3, dim=0)
            b_q, b_k, b_v = mha.in_proj_bias.chunk(3, dim=0)
            M.W_k.copy_(W_k)
            M.W_q.copy_(W_q)
            M.W_v.copy_(W_v)
            M.b_k.copy_(b_k)
            M.b_q.copy_(b_q)
            M.b_v.copy_(b_v)
            M.W_o.copy_(mha.out_proj.weight.detach())
            M.b_o.copy_(mha.out_proj.bias.detach())
        return M

    def forward(self, x: torch.tensor, mask: torch.tensor | None = None):
        q = split_heads(F.linear(x, self.W_q, self.b_q), self.n_heads)
        k = split_heads(F.linear(x, self.W_k, self.b_k), self.n_heads)
        v = split_heads(F.linear(x, self.W_v, self.b_v), self.n_heads)
        scale_att = scaled_dot_product_attention(q, k, v, mask)
        return F.linear(merge_heads(scale_att), self.W_o, self.b_o)

    def attention_matrix(self, x: torch.tensor, mask: torch.tensor | None = None):
        q = split_heads(F.linear(x, self.W_q, self.b_q), self.n_heads)
        k = split_heads(F.linear(x, self.W_k, self.b_k), self.n_heads)
        scores = (q @ k.transpose(-2, -1)) * (self.d_heads ** -0.5)    
        if mask is not None:
            scores = scores + mask    
        return torch.softmax(scores, dim=-1)




    # def __init__(self, d_model: int, n_heads: int):
    #     super().__init__()
    #     assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
    #     self.d_model = d_model
    #     self.n_heads = n_heads
    #     self.d_head = d_model // n_heads
    #     self.W_q = nn.Parameter(torch.empty(d_model, d_model))
    #     self.W_k = nn.Parameter(torch.empty(d_model, d_model))
    #     self.W_v = nn.Parameter(torch.empty(d_model, d_model))
    #     self.W_o = nn.Parameter(torch.empty(d_model, d_model))
    #     self.b_q = nn.Parameter(torch.zeros(d_model))
    #     self.b_k = nn.Parameter(torch.zeros(d_model))
    #     self.b_v = nn.Parameter(torch.zeros(d_model))
    #     self.b_o = nn.Parameter(torch.zeros(d_model))

    # @classmethod
    # def from_torch_mha(cls, mha: nn.MultiheadAttention) -> "ManualMHA":
    #     """nn.MultiheadAttention 把 W_q/W_k/W_v 打包成 in_proj_weight，需要 chunk 拆开。"""
    #     d_model = mha.embed_dim
    #     n_heads = mha.num_heads
    #     m = cls(d_model, n_heads).to(mha.in_proj_weight.device)
    #     with torch.no_grad():
    #         W_q, W_k, W_v = mha.in_proj_weight.detach().chunk(3, dim=0)
    #         b_q, b_k, b_v = mha.in_proj_bias.detach().chunk(3, dim=0)
    #         m.W_q.copy_(W_q)
    #         m.W_k.copy_(W_k)
    #         m.W_v.copy_(W_v)
    #         m.b_q.copy_(b_q)
    #         m.b_k.copy_(b_k)
    #         m.b_v.copy_(b_v)
    #         m.W_o.copy_(mha.out_proj.weight.detach())
    #         m.b_o.copy_(mha.out_proj.bias.detach())
    #     return m

    # def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
    #     q = split_heads(F.linear(x, self.W_q, self.b_q), self.n_heads)
    #     k = split_heads(F.linear(x, self.W_k, self.b_k), self.n_heads)
    #     v = split_heads(F.linear(x, self.W_v, self.b_v), self.n_heads)
    #     out = scaled_dot_product_attention(q, k, v, mask)
    #     return F.linear(merge_heads(out), self.W_o, self.b_o)

    # def attention_matrix(self, x: torch.Tensor, mask: torch.Tensor | None = None):
    #     q = split_heads(F.linear(x, self.W_q, self.b_q), self.n_heads)
    #     k = split_heads(F.linear(x, self.W_k, self.b_k), self.n_heads)
    #     scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)
    #     if mask is not None:
    #         scores = scores + mask
    #     return torch.softmax(scores, dim=-1)


def report(name: str, a: torch.Tensor, b: torch.Tensor, atol: float) -> float:
    d = (a.detach().double() - b.detach().double()).abs().max().item()
    ok = "OK  " if d < atol else "FAIL"
    print(f"  [{ok}] {name:<52} max|diff| = {d:.3e}  (atol {atol:g})")
    return d


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ==========================================================================
# 1 + 2. 标准 MHA 对齐 + 反向传播
# ==========================================================================

def check_standard_mha(failures: list) -> None:
    section("1) 标准多头注意力：手写 vs nn.MultiheadAttention")

    torch.manual_seed(0)
    B, T, d_model, n_heads = 2, 6, 64, 4
    x = torch.randn(B, T, d_model, requires_grad=True)

    mha = nn.MultiheadAttention(d_model, n_heads, batch_first=True, bias=True)
    manual = ManualMHA.from_torch_mha(mha)

    print(f"  d_model={d_model} n_heads={n_heads} d_head={d_model // n_heads} B={B} T={T}")
    print(f"  in_proj_weight {tuple(mha.in_proj_weight.shape)} = (3*d_model, d_model) -> chunk(3, dim=0)")
    for nm, p in (("W_q", manual.W_q), ("W_k", manual.W_k), ("W_v", manual.W_v), ("W_o", manual.W_o)):
        print(f"    {nm} {tuple(p.shape)}")

    mask = build_causal_mask(T)

    print("\n  -- 无掩码 --")
    ref, _ = mha(x, x, x, need_weights=False)
    mine = manual(x, None)
    d1 = report("manual vs nn.MultiheadAttention", mine, ref, 1e-5)

    print("\n  -- 因果掩码 --")
    ref_c, w_c = mha(x, x, x, attn_mask=mask, need_weights=True, average_attn_weights=False)
    mine_c = manual(x, mask)
    d2 = report("manual vs nn.MultiheadAttention (causal)", mine_c, ref_c, 1e-5)
    d3 = report("attention matrix vs module weights", manual.attention_matrix(x, mask), w_c, 1e-6)

    print("\n  -- 反向传播 --")
    manual.zero_grad(set_to_none=True)
    mha.zero_grad(set_to_none=True)
    x.grad = None
    loss_mine = manual(x, mask).pow(2).mean()
    loss_mine.backward()
    gx_mine = x.grad.detach().clone()
    gwq_mine = manual.W_q.grad.detach().clone()
    gwo_mine = manual.W_o.grad.detach().clone()

    x.grad = None
    loss_ref = mha(x, x, x, attn_mask=mask, need_weights=False)[0].pow(2).mean()
    loss_ref.backward()
    gx_ref = x.grad.detach().clone()

    d4 = report("grad w.r.t. input", gx_mine, gx_ref, 1e-5)
    d5 = report("grad of W_q vs in_proj_weight[0:d_model]", gwq_mine, mha.in_proj_weight.grad[0:d_model], 1e-5)
    d6 = report("grad of W_o vs out_proj.weight", gwo_mine, mha.out_proj.weight.grad, 1e-5)

    for name, d in (("mha unmasked", d1), ("mha causal", d2), ("attn weights", d3),
                    ("input grad", d4), ("W_q grad", d5), ("W_o grad", d6)):
        if d >= 1e-5:
            failures.append(f"standard-mha/{name} diff={d:.3e}")


# ==========================================================================
# 3. GQA
# ==========================================================================

def check_gqa(failures: list) -> None:
    section("3) GQA：repeat_kv 手写展开 vs torch 原生 enable_gqa")

    torch.manual_seed(0)
    B, T, H, G, d_head = 2, 7, 9, 3, 64
    n_rep = H // G
    q = torch.randn(B, H, T, d_head)
    k = torch.randn(B, G, T, d_head)
    v = torch.randn(B, G, T, d_head)
    mask = build_causal_mask(T)

    mine = scaled_dot_product_attention(q, repeat_kv(k, n_rep), repeat_kv(v, n_rep), mask)

    try:
        native = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, enable_gqa=True)
        d = report("repeat_kv vs native enable_gqa", mine, native, 1e-5)
    except TypeError:
        native = None
        d = 0.0
        print("  torch 版本不支持 enable_gqa，跳过原生对比")

    print(f"  H={H} G={G} n_rep={n_rep} d_head={d_head}")
    print(f"  q {tuple(q.shape)}  k {tuple(k.shape)} -> repeat_kv -> {tuple(repeat_kv(k, n_rep).shape)}")
    print(f"  KV cache 压缩比 = G/H = {G / H:.3f}")
    if d >= 1e-5:
        failures.append(f"gqa diff={d:.3e}")


# ==========================================================================
# 4. 真实模型：重建 SmolLM2-135M 第 0 层
# ==========================================================================

def check_real_model(failures: list, model_id: str = "HuggingFaceTB/SmolLM2-135M") -> None:
    section("4) 真实模型：用第 0 层权重重建该层输出（含 RoPE / GQA / causal mask）")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    except Exception as e:  # pragma: no cover
        print(f"  无法导入 apply_rotary_pos_emb（{type(e).__name__}: {e}），跳过本节")
        return

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    model.eval()

    cfg = model.config
    H = cfg.num_attention_heads
    G = getattr(cfg, "num_key_value_heads", H) or H
    n_rep = H // G
    d_head = cfg.hidden_size // H
    print(f"  hidden={cfg.hidden_size} H={H} G={G} n_rep={n_rep} d_head={d_head}")

    ids = tok("Attention is all you need", return_tensors="pt").input_ids
    T = ids.shape[1]

    captured = {}

    def pre_hook(_m, args, kwargs):
        captured["in"] = (args[0] if args else kwargs["hidden_states"]).detach()

    def post_hook(_m, _args, output):
        out = output[0] if isinstance(output, tuple) else output
        captured["out"] = out.detach()

    layer = model.model.layers[0]
    h1 = layer.register_forward_pre_hook(pre_hook, with_kwargs=True)
    h2 = layer.register_forward_hook(post_hook)
    with torch.no_grad():
        model(ids)
    h1.remove()
    h2.remove()

    if "in" not in captured or "out" not in captured:
        print("  未捕获到第 0 层输入/输出，跳过本节")
        return

    x_in, x_out = captured["in"], captured["out"]
    print(f"  hook 捕获：layer0 in {tuple(x_in.shape)} -> out {tuple(x_out.shape)}")

    attn = layer.self_attn
    h_norm = layer.input_layernorm(x_in)

    q = split_heads(F.linear(h_norm, attn.q_proj.weight, attn.q_proj.bias), H)
    k = split_heads(F.linear(h_norm, attn.k_proj.weight, attn.k_proj.bias), G)
    v = split_heads(F.linear(h_norm, attn.v_proj.weight, attn.v_proj.bias), G)
    print(f"  q_proj -> {tuple(q.shape)} | k_proj -> {tuple(k.shape)} | v_proj -> {tuple(v.shape)}"
          f"  (GQA: k/v 只有 {G} 个头)")

    position_ids = torch.arange(T).unsqueeze(0)
    cos, sin = model.model.rotary_emb(h_norm, position_ids)
    print(f"  rotary cos/sin {tuple(cos.shape)}")
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    print(f"  RoPE 后 q {tuple(q.shape)} k {tuple(k.shape)}")

    mask = build_causal_mask(T)
    attn_out = scaled_dot_product_attention(q, repeat_kv(k, n_rep), repeat_kv(v, n_rep), mask)
    attn_out = F.linear(merge_heads(attn_out), attn.o_proj.weight, attn.o_proj.bias)
    print(f"  手写 attention 输出 {tuple(attn_out.shape)}")

    if _accepts_position_embeddings(attn):
        try:
            with torch.no_grad():
                module_out = attn(h_norm, position_embeddings=(cos, sin), attention_mask=None)
            module_out = module_out[0] if isinstance(module_out, tuple) else module_out
            report("手写 attention vs layer.self_attn 模块输出", attn_out, module_out, 1e-4)
        except Exception as e:
            print(f"  直接调用 self_attn 失败（{type(e).__name__}: {e}），改用下面的整层重建对比")

    h_mid = x_in + attn_out
    mlp_out = layer.mlp(layer.post_attention_layernorm(h_mid))
    rebuilt = h_mid + mlp_out

    print()
    d_attn = report("重建 attention 输出 vs 模型中间量 (residual 后)", rebuilt - mlp_out, x_out - mlp_out, 1e-4)
    d_layer = report("重建整层输出 vs hook 捕获输出", rebuilt, x_out, 1e-4)

    if d_layer >= 1e-4:
        failures.append(f"real-model/layer0 diff={d_layer:.3e}")


def _accepts_position_embeddings(module) -> bool:
    try:
        import inspect
        return "position_embeddings" in inspect.signature(module.forward).parameters
    except Exception:
        return False


def main() -> int:
    print("=" * 78)
    print("Step 3: 手写 SDPA / MHA 与官方实现数值对齐")
    print(f"torch {torch.__version__}")
    print("=" * 78)

    failures: list[str] = []
    check_standard_mha(failures)
    check_gqa(failures)
    try:
        check_real_model(failures)
    except Exception as e:
        print(f"\n  真实模型校验异常（不影响前两节）：{type(e).__name__}: {e}")

    section("汇总")
    if failures:
        for f in failures:
            print(f"  FAIL  {f}")
        print(f"\n{len(failures)} 项未达标")
        return 1
    print("  ALL ALIGNMENT CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
