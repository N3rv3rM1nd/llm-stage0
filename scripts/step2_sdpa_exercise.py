"""Stage 0 / Task 2 —— 手写 Scaled Dot-Product Attention（填空版）。

自己写完再运行：

    conda activate llm
    cd ~/projects/llm-stage0
    python scripts/step2_sdpa_exercise.py

本文件不含参考答案。写完后用 step3 / step4 / pytest 来判对错。

需要实现的公式（背诵目标）：

    Attn(Q, K, V) = softmax( Q · Kᵀ / √d_k + M ) · V

其中 M 是因果掩码，严格上三角为 −∞。

不变量（实现时必须满足，自检会验）：
  * 输出形状 (B, H, T_q, d_v)
  * 注意力权重每行非负、和为 1
  * 权重只分布在 j <= i 的位置，j > i 恒为 0
  * 位置 0 只能看自己，故 O[0] == V[0]
  * 截断输入不改变已产生位置的输出（因果性的定义）
  * 掩码取 −∞ 时不得产生 NaN
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# ==========================================================================
# 你来实现这两个
# ==========================================================================

def build_causal_mask(seq_len: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """构造因果（加性）掩码，返回形状 (seq_len, seq_len)。

    要求：
        M[i, j] = 0      当 j <= i   （自己与历史，可见）
        M[i, j] = -inf   当 j >  i   （未来，不可见）

    注意这是「加性」掩码，取值直接加到 logits 上，不是 0/1 的乘法掩码。
    自检会检查严格上三角是否全为 -inf、其余是否为 0。
    """
    M = torch.full((seq_len, seq_len), float('-inf'), dtype = dtype, device = device)
    return torch.triu(M, diagonal=1)
    # TODO(1)
    # raise NotImplementedError("TODO(1): build_causal_mask")


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """单头缩放点积注意力。

    输入：
        q: (B, H, T_q, d_k)
        k: (B, H, T_k, d_k)
        v: (B, H, T_k, d_v)
        mask: 可为 None，或形状可广播到 (B, H, T_q, T_k) 的加性掩码
    返回：
        (B, H, T_q, d_v)

    按公式 Attn(Q, K, V) = softmax( Q·Kᵀ/√d_k + M )·V 实现。

    实现时请自己想清楚这几件事（自检和 step4 都会验）：
      * 转置只应作用于最后两维（最前两维是 batch 和 head）
      * 除以 √d_k 里的 d_k 是哪一个维度
      * softmax 该沿哪个轴做，为什么
      * 掩码为 None 时怎么办
      * 掩码是加还是乘
    """
    # qk = torch.einsum('BHqd,BHkd->BHqk', q, k)
    # d = q.shape[-1]
    # qk_scaled = torch.div(qk, d**0.5)
    # # qkv_scaled = torch.einsum('BHqk,BHvd->BHqd', qk_scaled, v)
    # qk_mask = qk_scaled if mask is None else qk_scaled + mask
    # qk_att = torch.softmax(qk_mask, dim = -1)
    # qkv_att = torch.einsum('BHqk, BHkd->BHqd', qk_att, v)
    # return qkv_att

    d_k = q.shape[-1]
    scale = d_k ** -0.5
    scores = (q * scale) @ k.transpose(-2, -1)
    if mask is not None:
        scores = scores + mask
    p = torch.softmax(scores, dim=-1)
    return p @ v
    # TODO(2): 缩放点积打分
    raise NotImplementedError("TODO(2)")

    # TODO(3): 应用加性掩码（mask 可能为 None）
    raise NotImplementedError("TODO(3)")

    # TODO(4): 归一化
    raise NotImplementedError("TODO(4)")

    # TODO(5): 对 value 加权求和
    raise NotImplementedError("TODO(5)")


# ==========================================================================
# 以下是给你的工具，直接读、直接用，不需要改
# ==========================================================================

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA：把 (B, G, T, d_head) 沿 head 维展开为 (B, G * n_rep, T, d_head)。

    每个 KV 头被相邻的 n_rep 个 Q 头共享。
    注意 expand 之后必须 reshape 才能得到内存连续的结果。
    """
    if n_rep == 1:
        return x
    B, G, T, d = x.shape
    return x[:, :, None, :, :].expand(B, G, n_rep, T, d).reshape(B, G * n_rep, T, d)


def split_heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    """(B, T, n_heads * d_head) -> (B, n_heads, T, d_head)"""
    B, T, _ = x.shape
    return x.reshape(B, T, n_heads, -1).transpose(1, 2)


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    """(B, n_heads, T, d_head) -> (B, T, n_heads * d_head)"""
    B, H, T, d = x.shape
    return x.transpose(1, 2).reshape(B, T, H * d)


# ==========================================================================
# 自检代码，不要改
# ==========================================================================

class Checker:
    def __init__(self):
        self.failed = 0

    def ok(self, name: str, cond: bool, detail: str = "") -> None:
        tag = "PASS" if cond else "FAIL"
        if not cond:
            self.failed += 1
        print(f"  [{tag}] {name}" + (f"  -- {detail}" if detail else ""))

    def close(self, name: str, a: torch.Tensor, b: torch.Tensor, atol: float = 1e-6) -> None:
        diff = (a.double() - b.double()).abs().max().item()
        self.ok(name, diff < atol, f"max|diff| = {diff:.3e}")


def loop_reference(q, k, v, mask=None):
    """独立参考实现：显式四层 for 循环 + float64，不含任何向量化技巧。

    故意写得又慢又直白，作为判定你的向量化实现的「地面真值」。
    """
    B, H, Tq, dk = q.shape
    Tk, dv = k.shape[-2], k.shape[-1]
    out = torch.zeros((B, H, Tq, dv), dtype=torch.float64)
    scale = math.sqrt(dk)
    for b in range(B):
        for h in range(H):
            for i in range(Tq):
                logits = []
                for j in range(Tk):
                    s = 0.0
                    for l in range(dk):
                        s += float(q[b, h, i, l]) * float(k[b, h, j, l])
                    s /= scale
                    if mask is not None:
                        s += float(mask[i, j])
                    logits.append(s)
                mx = max(logits)
                exps = [math.exp(x - mx) if (x - mx) > -745.0 else 0.0 for x in logits]
                z = sum(exps)
                for d in range(dv):
                    acc = 0.0
                    for j in range(Tk):
                        acc += (exps[j] / z) * float(v[b, h, j, d])
                    out[b, h, i, d] = acc
    return out


def main() -> int:
    torch.manual_seed(0)
    print("=" * 78)
    print("Step 2 自检")
    print("=" * 78)

    B, H, T, dk, dv = 2, 3, 5, 8, 8
    q = torch.randn(B, H, T, dk)
    k = torch.randn(B, H, T, dk)
    v = torch.randn(B, H, T, dv)

    try:
        mask = build_causal_mask(T)
    except NotImplementedError as e:
        print(f"\n  [TODO] {e}\n\n还没写完，填完 TODO 再跑。")
        return 1

    c = Checker()

    print("\n--- 1) 掩码 ---")
    upper = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    c.ok("形状 (T, T)", tuple(mask.shape) == (T, T), f"got {tuple(mask.shape)}")
    future = mask[upper]
    allowed = mask[~upper]
    c.ok("严格上三角为 -inf", bool(torch.isinf(future).all() and (future < 0).all()),
         f"min = {future.min().item()}")
    c.ok("对角线及其下方为 0", bool((allowed == 0).all()), f"max = {allowed.max().item()}")

    try:
        out = scaled_dot_product_attention(q, k, v, mask)
    except NotImplementedError as e:
        print(f"\n  [TODO] {e}\n\n还没写完，填完 TODO 再跑。")
        return 1

    print("\n--- 2) 因果注意力 ---")
    c.ok("输出形状 (B, H, T, dv)", tuple(out.shape) == (B, H, T, dv), f"got {tuple(out.shape)}")

    scores = q @ k.transpose(-2, -1) / math.sqrt(dk) + mask
    attn = torch.softmax(scores, dim=-1)
    c.ok("权重有限（无 NaN）", bool(torch.isfinite(attn).all()))
    c.close("每行和为 1", attn.sum(-1), torch.ones(B, H, T))
    c.ok("未来位置权重为 0", bool((attn * upper).abs().max() < 1e-12))

    print("\n--- 3) 与独立循环参考实现对拍（因果）---")
    c.close("输出", out, loop_reference(q, k, v, mask), atol=1e-5)

    print("\n--- 4) 与独立循环参考实现对拍（无掩码）---")
    out_nm = scaled_dot_product_attention(q, k, v, None)
    c.close("输出", out_nm, loop_reference(q, k, v, None), atol=1e-5)

    print("\n--- 5) batch / head 互不干扰 ---")
    q2, k2, v2 = q.clone(), k.clone(), v.clone()
    q2[1, 2] = torch.randn(T, dk)
    out2 = scaled_dot_product_attention(q2, k2, v2, mask)
    others_same = bool(torch.allclose(out2[0], out[0], atol=1e-6)) and bool(
        torch.allclose(out2[1, :2], out[1, :2], atol=1e-6))
    c.ok("其它切片不受影响", others_same)
    c.ok("被改动的切片确实变了", not torch.allclose(out2[1, 2], out[1, 2], atol=1e-6))

    print("\n--- 6) GQA repeat_kv ---")
    G, n_rep = 3, 3
    kv = torch.randn(B, G, T, dk)
    rep = repeat_kv(kv, n_rep)
    c.ok("形状", tuple(rep.shape) == (B, G * n_rep, T, dk), f"got {tuple(rep.shape)}")
    c.ok("第 g 个 KV 头映射到 [g*n_rep, (g+1)*n_rep)",
         all(bool(torch.equal(rep[:, g * n_rep:(g + 1) * n_rep], kv[:, g:g + 1].expand(B, n_rep, T, dk)))
             for g in range(G)))

    print("\n--- 7) 因果性：扰动未来不得改变过去 ---")
    x = torch.randn(B, H, T, dk)
    y = torch.randn(B, H, T, dv)
    o_a = scaled_dot_product_attention(x, x, y, mask)
    x_b = x.clone()
    x_b[:, :, 3:] = torch.randn(B, H, T - 3, dk)
    o_b = scaled_dot_product_attention(x_b, x_b, y, mask)
    c.close("前 3 个位置不变", o_a[:, :, :3], o_b[:, :, :3], atol=1e-5)
    c.ok("第 3 位之后确实变了", not torch.allclose(o_a[:, :, 3:], o_b[:, :, 3:], atol=1e-6))

    print("\n--- 8) 位置 0 只能看自己 ---")
    o = scaled_dot_product_attention(q, k, v, mask)
    c.close("O[0] == V[0]", o[:, :, 0], v[:, :, 0], atol=1e-6)

    print("\n" + "=" * 78)
    if c.failed:
        print(f"{c.failed} 项未通过")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
