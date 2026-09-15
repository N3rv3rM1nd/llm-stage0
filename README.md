# llm-stage0

LLM / Agent 方向实习准备的阶段 0 热身仓库。

第 1 周目标（不要超时）：

1. 用 `transformers` 跑通一个小模型，手动打印每层形状。
2. 手写 Scaled Dot-Product Attention，与 `nn.MultiheadAttention` 数值对齐。
3. 建立 GitHub 仓库 + 实验日志（lab log），从今天开始记录。

验收标准：能徒手写出注意力公式并逐项解释。

    Attn(Q, K, V) = softmax( Q · Kᵀ / √d_k + M ) · V

其中 M 为因果掩码，上三角（严格未来位置）取 −∞。

## 环境

| 项 | 值 |
| --- | --- |
| 平台 | 实验室 GPU 服务器（SSH 别名 `Lab-Server`，经跳板机访问） |
| conda | `~/miniconda3` |
| env | `llm`（Python 3.10.20 / torch 2.5.1+cu124 / transformers 5.17.0） |
| GPU | 4 × NVIDIA A40 46 GB（共享机器，Stage 0 默认走 CPU） |
| HF 端点 | `https://hf-mirror.com`（`huggingface.co` 直连不通） |

环境变量由 env 级 activate 脚本注入，不污染 `~/.bashrc`：

    ~/miniconda3/envs/llm/etc/conda/activate.d/00-hf-mirror.sh

复现步骤见 `setup/setup_server.sh`。

**重要：本仓库只用 `llm` 这一个环境。`evobrain`、`GCNGRU*`、`GNNEx`、`MNE_make`、`baseline` 等 EEG 相关环境一律只读，不得安装、升级或删除任何包。**

## 目录

    llm-stage0/
      README.md                     本文件
      docs/attention-derivation.md  注意力公式逐项推导（参考卡）
      lab-log/                      实验日志，每日一条
      scripts/
        utils_shapes.py             形状 / 参数统计工具
        step1_inspect_model.py      任务 1：打印每层形状
        step2_sdpa_exercise.py      任务 2：填空版（要你自己写，本仓库没有答案文件）
        step3_align_multihead.py    任务 2 验收：与 nn.MultiheadAttention 数值对齐
        step4_causality_checks.py   因果性 / 数值稳定性专项检查
      tests/test_sdpa.py            pytest 回归测试
      setup/                        环境复现脚本

## 用法

    conda activate llm
    cd ~/projects/llm-stage0

    python scripts/step1_inspect_model.py            # 打印每层形状
    python scripts/step1_inspect_model.py --all       # 全部 30 层

    python scripts/step2_sdpa_exercise.py             # 自己的实现，自检（没写完会退出，属正常）

    python scripts/step3_align_multihead.py           # 与 nn.MultiheadAttention 对齐
    python scripts/step4_causality_checks.py          # 因果掩码 + 数值稳定性

    pytest -q tests/                                  # 回归测试

    bash run_all.sh                                   # 一键全跑

## 远端仓库

    https://github.com/N3rv3rM1nd/llm-stage0   （private，随时可改 public）

服务器上没有 GitHub 凭据，`git push` 目前不可用。三种解法，选一个：

**A. 配 PAT（最省事）**

    git config --local credential.helper store
    git push -u origin main        # 提示时用户名填 N3rv3rM1nd，密码填 PAT
    # 之后 git push 不再询问；凭据存在 ~/.git-credentials（注意该文件权限）

**B. 配 deploy key（更干净，可限定单仓库）**

    ssh-keygen -t ed25519 -C "lab-server" -f ~/.ssh/id_ed25519
    cat ~/.ssh/id_ed25519.pub
    # 复制到 GitHub -> 该仓库 Settings -> Deploy keys -> Add deploy key
    # 务必勾上 Allow write access
    git remote set-url origin git@github.com:N3rv3rM1nd/llm-stage0.git
    ssh -T git@github.com           # 验证
    git push -u origin main

**C. 临时绕行（本次用的就是这个）**

    # 服务器
    git bundle create /tmp/llm-stage0.bundle --all
    # 本地
    scp Lab-Server:/tmp/llm-stage0.bundle .
    git clone llm-stage0.bundle llm-stage0 && cd llm-stage0
    git remote set-url origin https://github.com/N3rv3rM1nd/llm-stage0.git
    git push -u origin main

## 验收清单（第 1 周末自查）

- [ ] 能说出 `SmolLM2-135M` 的 hidden_size / 层数 / 头数 / KV 头数，并解释 GQA 的含义
- [ ] 能徒手默写 `Attn(Q, K, V) = softmax( Q·Kᵀ/√d_k + M ) · V`
- [ ] 能解释每一项：Q/K/V 的来源、`Q·Kᵀ` 的几何含义、`1/√d_k` 为何必要、M 的取值与加性语义、softmax 的归一化轴向
- [ ] 手写实现与 `nn.MultiheadAttention` 的最大绝对误差 < 1e-5
- [ ] 能解释为什么掩码用「加 −∞」而不是「乘 0」
- [ ] lab log 至少 5 条，含失败记录
