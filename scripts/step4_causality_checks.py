"""Stage 0 / Task 2 专项 —— 因果掩码的正确性与数值稳定性。

    python scripts/step4_causality_checks.py

覆盖 8 组检查，全部围绕「掩码 + softmax」这两个最容易出错的地方：
  1. 掩码取值语义
  2. 前缀不变性（因果性的定义）
  3. 位置 0 的退化行为
  4. 权重归一化与未来位权重
  5. 整行被掩码时的 NaN 陷阱（-inf vs finfo.min）
  6. 掩码广播形状等价性
  7. is_causal 快捷方式等价性
  8. KV cache 一致性（增量解码 = 全量前向）
"""

from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step2_sdpa_exercise import build_causal_mask, scaled_dot_product_attention  # noqa: E402

FAILS: list[str] = []


def section(t: str) -> None:
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def check(name: str, cond: bool, detail: str = "") -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)
    return cond


def diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.double() - b.double()).abs().max().item()


def c1_mask_semantics() -> None:
    section("1) 掩码取值语义")
    T = 5
    m = build_causal_mask(T)
    upper = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    lower = ~upper
    check("shape == (T, T)", tuple(m.shape) == (T, T))
    check("严格上三角全为 -inf", bool(torch.isinf(m[upper]).all() and (m[upper] < 0).all()))
    check("下三角（含对角线）全为 0", bool((m[lower] == 0).all()))
    check("对角线为 0（允许 self-attention）", bool((torch.diagonal(m) == 0).all()))
    print("     M =")
    for i in range(T):
        print("       " + " ".join("  -inf" if j > i else "  0.00" for j in range(T)))


def c2_prefix_invariance() -> None:
    section("2) 前缀不变性（因果性的定义）：截断输入不改变已有位置的输出")
    torch.manual_seed(0)
    B, H, T, d = 2, 3, 12, 8
    q, k, v = (torch.randn(B, H, T, d) for _ in range(3))

    full = scaled_dot_product_attention(q, k, v, build_causal_mask(T))
    worst = 0.0
    for t in range(1, T + 1):
        part = scaled_dot_product_attention(q[:, :, :t], k[:, :, :t], v[:, :, :t], build_causal_mask(t))
        worst = max(worst, diff(part, full[:, :, :t]))
    check("所有前缀的输出都一致", worst < 1e-6, f"max|diff| = {worst:.3e}  (T=1..{T})")

    x = torch.randn(B, H, T, d)
    o1 = scaled_dot_product_attention(x, x, x, build_causal_mask(T))
    x2 = x.clone()
    x2[:, :, 8:] = torch.randn(B, H, T - 8, d)
    o2 = scaled_dot_product_attention(x2, x2, x2, build_causal_mask(T))
    check("扰动尾部后，前 8 个位置输出不变", diff(o1[:, :, :8], o2[:, :, :8]) < 1e-6,
          f"max|diff| = {diff(o1[:, :, :8], o2[:, :, :8]):.3e}")
    check("扰动尾部后，尾部输出确实变了", diff(o1[:, :, 8:], o2[:, :, 8:]) > 1e-3,
          f"max|diff| = {diff(o1[:, :, 8:], o2[:, :, 8:]):.3e}")


def c3_position_zero() -> None:
    section("3) 位置 0 只能看自己：输出恒等于 V[0]")
    torch.manual_seed(0)
    B, H, T, d = 2, 4, 6, 8
    q, k, v = (torch.randn(B, H, T, d) for _ in range(3))
    out = scaled_dot_product_attention(q, k, v, build_causal_mask(T))
    d0 = diff(out[:, :, 0], v[:, :, 0])
    check("O[0] == V[0]", d0 < 1e-6, f"max|diff| = {d0:.3e}")

    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    a0 = torch.softmax(scores + build_causal_mask(T), dim=-1)[:, :, 0]
    check("A[0] 是 one-hot", bool(torch.allclose(a0[..., 0], torch.ones(B, H), atol=1e-6)
                                and a0[..., 1:].abs().max() < 1e-12),
          f"A[0,0,0] = {a0[0, 0].tolist()}")


def c4_normalization_and_future() -> None:
    section("4) 每行权重和为 1，且未来位置权重精确为 0")
    torch.manual_seed(0)
    B, H, T, d = 2, 3, 9, 16
    q, k, v = (torch.randn(B, H, T, d) for _ in range(3))
    mask = build_causal_mask(T)
    a = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(d) + mask, dim=-1)

    s = a.sum(-1)
    check("行和 == 1", diff(s, torch.ones_like(s)) < 1e-6, f"max|diff| = {diff(s, torch.ones_like(s)):.3e}")
    upper = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    fmax = a[..., upper].abs().max().item()
    check("上三角权重全为 0", fmax == 0.0, f"max = {fmax:.3e}")
    check("权重非负", bool((a >= 0).all()), f"min = {a.min().item():.3e}")

    print("     i=0 的完整分布（只有位置 0 非零）：", [round(x, 6) for x in a[0, 0, 0].tolist()])
    print("     i=8 的完整分布：", [round(x, 4) for x in a[0, 0, 8].tolist()])


def c5_all_masked_row() -> None:
    section("5) 整行被掩码：-inf 会出 NaN，finfo.min 不会")
    logits = torch.tensor([[1.0, 2.0, 3.0]])

    all_inf = torch.full_like(logits, float("-inf"))
    w_inf = torch.softmax(all_inf, dim=-1)

    all_min = torch.full_like(logits, torch.finfo(logits.dtype).min)
    w_min = torch.softmax(all_min, dim=-1)

    print(f"     整行 = -inf        -> softmax = {w_inf.tolist()[0]}  has_nan={bool(torch.isnan(w_inf).any())}")
    print(f"     整行 = finfo.min   -> softmax = {w_min.tolist()[0]}  has_nan={bool(torch.isnan(w_min).any())}")
    print("     原因：softmax 内部先减最大值。max(-inf) = -inf，-inf - (-inf) = NaN（inf - inf）。")
    print("          finfo.min 是有限数，相减得到 0，exp(0)=1，退化为均匀分布，不会污染梯度。")

    check("-inf 整行会产生 NaN", bool(torch.isnan(w_inf).any()))
    check("finfo.min 整行不产生 NaN", bool(torch.isfinite(w_min).all()))
    check("finfo.min 整行退化为均匀分布", bool(torch.allclose(w_min, torch.full_like(w_min, 1 / 3), atol=1e-6)))

    print("\n     实践：单行有未屏蔽位置时，-inf 和 finfo.min 结果一致：")
    m_inf = build_causal_mask(3)
    m_min = torch.full((3, 3), torch.finfo(torch.float32).min)
    m_min = torch.triu(m_min, diagonal=1)
    x = torch.randn(1, 1, 3, 4)
    a = scaled_dot_product_attention(x, x, x, m_inf)
    b = scaled_dot_product_attention(x, x, x, m_min)
    check("两种掩码实现等价（无全掩码行时）", diff(a, b) < 1e-6, f"max|diff| = {diff(a, b):.3e}")


def c6_mask_broadcasting() -> None:
    section("6) 掩码广播：(T,T) / (B,1,T,T) / (B,H,T,T) 应等价")
    torch.manual_seed(0)
    B, H, T, d = 2, 3, 5, 8
    q, k, v = (torch.randn(B, H, T, d) for _ in range(3))
    m2 = build_causal_mask(T)
    ref = scaled_dot_product_attention(q, k, v, m2)

    for name, m in (("(B,1,T,T)", m2[None, None].expand(B, 1, T, T)),
                    ("(B,H,T,T)", m2[None, None].expand(B, H, T, T)),
                    ("(1,1,T,T)", m2[None, None])):
        check(f"{name} 与 (T,T) 等价", diff(scaled_dot_product_attention(q, k, v, m), ref) < 1e-6,
              f"max|diff| = {diff(scaled_dot_product_attention(q, k, v, m), ref):.3e}")

    pad = torch.zeros(T, T)
    pad[:, -1] = float("-inf")
    mpad = build_causal_mask(T) + pad
    a = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(d) + mpad, dim=-1)
    check("叠加 padding 掩码后仍无 NaN", bool(torch.isfinite(a).all()))


def c7_is_causal_equivalence() -> None:
    section("7) 与 F.scaled_dot_product_attention(is_causal=True) 等价")
    import torch.nn.functional as F
    torch.manual_seed(0)
    B, H, T, d = 2, 4, 8, 16
    q, k, v = (torch.randn(B, H, T, d) for _ in range(3))
    mine = scaled_dot_product_attention(q, k, v, build_causal_mask(T))
    builtin = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    check("输出一致", diff(mine, builtin) < 1e-5, f"max|diff| = {diff(mine, builtin):.3e}")
    print("     注意：is_causal=True 要求 T_q == T_k，交叉注意力要自己传 mask。")


def c8_kv_cache_consistency() -> None:
    section("8) KV cache 一致性：增量解码 == 全量前向（因果掩码的直接推论）")
    torch.manual_seed(0)
    B, H, T, d = 1, 2, 10, 8
    q, k, v = (torch.randn(B, H, T, d) for _ in range(3))
    full = scaled_dot_product_attention(q, k, v, build_causal_mask(T))

    worst = 0.0
    cache_k = torch.zeros(B, H, 0, d)
    cache_v = torch.zeros(B, H, 0, d)
    outs = []
    for t in range(T):
        cache_k = torch.cat([cache_k, k[:, :, t:t + 1]], dim=-2)
        cache_v = torch.cat([cache_v, v[:, :, t:t + 1]], dim=-2)
        step = scaled_dot_product_attention(q[:, :, t:t + 1], cache_k, cache_v, None)
        outs.append(step)
        worst = max(worst, diff(step, full[:, :, t:t + 1]))
    check("逐步解码（无掩码 + cache）与全量因果结果一致", worst < 1e-6, f"max|diff| = {worst:.3e}")
    print("     含义：因果掩码保证位置 t 只依赖 <= t，所以增量式不必回看未来，")
    print("           KV cache 才能只存历史、每步 O(T) 而不是重算 O(T²)。")


def main() -> int:
    print("=" * 78)
    print("Step 4: 因果掩码 / 数值稳定性专项")
    print(f"torch {torch.__version__}")
    print("=" * 78)
    for fn in (c1_mask_semantics, c2_prefix_invariance, c3_position_zero,
               c4_normalization_and_future, c5_all_masked_row, c6_mask_broadcasting,
               c7_is_causal_equivalence, c8_kv_cache_consistency):
        fn()
    section("汇总")
    if FAILS:
        for f in FAILS:
            print(f"  FAIL  {f}")
        print(f"\n{len(FAILS)} 项未通过")
        return 1
    print("  ALL CAUSALITY / STABILITY CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
