# Scaled Dot-Product Attention 逐项推导

参考卡。第 1 周末要求能**徒手写出**并**逐项解释**，闭卷。

## 1. 公式

    Attn(Q, K, V) = softmax( Q · Kᵀ / √d_k + M ) · V

张量形状（batch_first 约定）：

| 符号 | 形状 | 含义 |
| --- | --- | --- |
| Q | (B, H, T_q, d_k) | query，当前 token 想「问」什么 |
| K | (B, H, T_k, d_k) | key，每个 token 提供「被检索的索引」 |
| V | (B, H, T_k, d_v) | value，每个 token 实际携带的「内容」 |
| M | (T_q, T_k) 或可广播 | 加性掩码，严格未来位置为 −∞ |
| 输出 | (B, H, T_q, d_v) | 与 V 同维度，与 Q 同长度 |

通常 d_k = d_v = d_model / H。

## 2. 逐项拆解

### 2.1 `Q · Kᵀ` —— 相似度打分

    S = Q · Kᵀ ,  S ∈ (B, H, T_q, T_k)

转置是**只转最后两维**（`k.transpose(-2, -1)`），因为最前面两维是 batch 和 head。

    S[b, h, i, j] = q_(b,h,i) · k_(b,h,j) = Σₗ q_(b,h,i,l) · k_(b,h,j,l)

即第 i 个 query 与第 j 个 key 的内积。内积在几何上度量同向程度：**方向越一致，值越大**。
在 LLM 里它表示「位置 i 在生成时应该从位置 j 取多少信息」。这是一个可微的软检索（soft lookup）：
K 是索引，V 是内容，权重由 Q 与 K 的匹配度决定。

复杂度：S 的规模是 B·H·T_q·T_k，故自注意力对序列长度是 **O(T²)**。

### 2.2 `/ √d_k` —— 缩放

若 q、k 各维独立、均值 0 方差 1，则

    Var(q · k) = Σₗ Var(qₗ kₗ) = d_k

即内积的方差随 d_k 线性增长，标准差为 √d_k。不缩放时 logits 幅度 ∝ √d_k：
d_k 越大，softmax 的输入越极端，输出分布趋于 one-hot，梯度被压到接近 0（饱和），训练不稳定。
除以 √d_k 把方差重新拉回 1 量级，与 d_k 解耦。这是 **scaled** 二字的全部来源。

对应代码：`scores / math.sqrt(d_head)`。

### 2.3 `+ M` —— 加性掩码

M 是**加在 logits 上**的项，不是乘在概率上：

    M[i, j] = 0    (j ≤ i，允许看见)
    M[i, j] = −∞  (j > i，未来位置)

因果（自回归）掩码即严格上三角为 −∞、其余为 0。

**为什么加 −∞ 而不是乘 0**：softmax 的归一化发生在指数之后。若把某个 logit 乘 0，得到 e⁰ = 1，
该位置仍分到非零权重；而 −∞ 使 e⁻∞ = 0，该位置权重被精确置零，且分母 Σ 自动排除它，
剩余权重仍严格归一化到 1。等价的实现方式是 `masked_fill(scores, ~allowed, -inf)`，
或 `float("-inf")`；实践中用 `torch.finfo(dtype).min` 可避免 NaN（当整行被掩码时 e⁻∞ 相减可能出现 inf−inf）。

实现要点：M 要么与 S 同形，要么可广播。−∞ 用 `float("-inf")` 写在 fp32 里即可，
softmax 内部会先减最大值，因此单个 −∞ 不会产生 NaN。

### 2.4 `softmax(·)` —— 沿最后一维归一化

    A = softmax(S_scaled + M, dim=-1) ,  A ∈ (B, H, T_q, T_k)
    A[i, j] ≥ 0 ,  Σⱼ A[i, j] = 1

    A[i, j] = exp(S_scaled[i, j] + M[i, j]) / Σₖ exp(S_scaled[i, k] + M[i, k])

**轴向必须是最一维 `dim=-1`**，即对「key 的位置」做归一化：每个 query 在所有可见 key 上分一份概率。
这是最容易写错的一处——写成 `dim=-2` 就变成沿 query 归一化，语义完全错误。

数值稳定性：softmax 内部先减去该行最大值，exp(x − max) 不会溢出。

### 2.5 `· V` —— 加权求和

    O = A · V ,  O ∈ (B, H, T_q, d_v)

    O[b, h, i, :] = Σⱼ A[b, h, i, j] · V[b, h, j, :]

输出是 V 的**凸组合**（权重非负且和为 1），因此 O 落在 V 行向量构成的凸包内。
因果掩码下第 0 个位置只能看见自己，A[0, :] 退化为 one-hot，O[0, :] = V[0, :]。

整个注意力机制没有可学习参数——参数全在生成 Q/K/V 的线性投影里。

## 3. 多头（Multi-Head）与 GQA

单头做完后：

    headₕ = Attn(X W_qᵀ, X W_kᵀ, X W_vᵀ)

    MHA(X) = concat(head₁, …, head_H) · W_oᵀ

W_q、W_k、W_v ∈ (d_model, d_model)，W_o ∈ (d_model, d_model)。
每个头在 d_head = d_model/H 的低维子空间里独立做注意力，等价于在 H 个不同子空间并行检索，
再拼接后由 W_o 融合。d_head 通常取 64 或 128（不是超参，由 d_model/H 决定）。

**GQA（Grouped-Query Attention）**：K/V 的头数少于 Q 的头数，记 n_kv_heads = G，则

    n_rep = H / G

每 G 个 Q 头共享一份 K/V 头（把该 KV 头沿 head 维复制 n_rep 次）。这样 KV cache 显存降到 G/H。
SmolLM2-135M 的配置是 H = 9、G = 3，n_rep = 3 —— 注意 H = 9 而非 8，
因为它在 d_model = 576 下取 d_head = 64。**d_head 优先，头数是被算出来的**：
H = d_model / d_head = 576 / 64 = 9，比强行让 H 为 2 的幂更高效。

## 4. 实现顺序建议

不要照抄任何代码。按这个顺序自己推：

1. 先只做 `Q · Kᵀ`，确认形状是 (B, H, T_q, T_k)，再想清楚转置该转哪两维。
2. 加缩放，想清楚分母是哪个维度的平方根。
3. 单独写掩码函数，先用小矩阵（T=4）打印出来肉眼检查。
4. 接 softmax，先确认轴，再看每行和是否为 1。
5. 最后乘 V。

每步都用一个 T=4 的小例子打印中间结果，比对 `scripts/step2_sdpa_exercise.py` 里的自检。

## 5. 自查清单（不给答案，只列该检查的点）

写完 step2 后，逐条自问。这里的每一项都是这一步的答案来源，不要跳过：

| 检查点 | 问自己 |
| --- | --- |
| 转置 | 我转的是哪两维？为什么不能直接 `.T`？ |
| 缩放 | 分母的 d_k 对应张量的哪一维？为什么是平方根？ |
| softmax 轴 | 我沿哪个轴归一化？归一化的语义是什么（对谁求和为 1）？ |
| 掩码语义 | 我用的是加法还是乘法？被屏蔽位置的最终权重是不是精确 0？ |
| 掩码来源 | 严格上三角还是含对角线？差一位会怎样？ |
| 掩码 dtype | 喂给 softmax 的 −∞ 是 `-inf` 还是 `finfo.min`？整行被屏蔽会怎样？ |
| 权重同步 | 对拍时，参考模块的权重是怎么映射到我的四个投影上的？ |
| 打包权重 | `nn.MultiheadAttention.in_proj_weight` 的形状是 (3d, d)，我拆对了吗？ |
