# llm-stage0

PyTorch 底层注意力机制实现与数值对齐验证练习（Scaled Dot-Product Attention、多头拆分/合并与因果掩码）。

## 内容概览

- **手写 SDPA 与数值对齐**（`scripts/step2_sdpa_exercise.py`、`scripts/step3_align_multihead.py`）：实现 $\mathrm{Attn}(Q, K, V) = \mathrm{softmax}(Q K^\top / \sqrt{d_k} + M) V$，并与 `torch.nn.MultiheadAttention` 做前向逐元素数值对齐。
- **因果性边界校验**（`scripts/step4_causality_checks.py`）：验证严格未来位置扰动对前缀输出零泄露、padding/mask 边界与激活异常值探针（`activate_outlier.py`）。
- **模型结构检查与回归测试**（`scripts/step1_inspect_model.py`、`tests/test_sdpa.py`、`docs/attention-derivation.md`）：完整形状检查、公式推导记录与自动化单测。

## 运行测试

```bash
pip install -r setup/requirements.txt
pytest tests/test_sdpa.py -q
bash run_all.sh
```
