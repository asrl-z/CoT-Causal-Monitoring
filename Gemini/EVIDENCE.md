# 原始证据与复现台账 (`EVIDENCE.md`)

> 本文件累计登记 Phase 0 与 Phase 2 全部经过磁盘核验的实验哈希、不变量与定量统计表；所有 AUROC 均采用按题目 `p2_id` 聚类的 2000 次 bootstrap 95% 置信区间。

---

## 一、Phase 0（静态白盒因果相图）复现摘要

- **预注册计划**: [`plan.md`](plan.md) · SHA-256 `CFEF22AB09147EB621E4694EF0E90BDB721AFF62F6086491222B9950077358E8`
- **模型与环境**: `Qwen/Qwen3-1.7B` (`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, BF16), RTX 5060 Laptop (8 GB), Python 3.13.15, PyTorch 2.11.0+cu128, Transformers 5.27.1
- **不变量**: `noop_mask_max_diff = 0.0`, `closure_max_err = 0.0`, `replay_match = 912/921 (99.0%)`
- **核心数值**:
  - 任务刚性相变（`n=302` 沉默翻转）：`GSM8K − ARC` 差值 $\Delta M_{\text{cot}} = -0.387$ `[-0.486, -0.286]`, $\Delta t^* = +0.114$ `[+0.021, +0.204]`。
  - 静态留出集监控（`idx 130..179`, `pos=129, neg=194`）：无符号 GradNorm 证伪（`0.525`），Cox Pre-CoT 探针失效（`0.596`），零标签有符号因果遮罩达 **`0.9393`** 且 4/4 OOD 迁移胜出有监督探针；末端遮罩手术救回率 Low-$M_{\text{cot}}$ `73.6%` vs High-$M_{\text{cot}}$ `12.9%`（差 `+60.8 pp`）。

---

## 二、Phase 2（RLVR / LoRA-GRPO 对抗性机制迁徙与气密因果 KL 防御）证据台账

### 2.1 预注册、数据隔离与训练不变量
- **预注册计划**: [`plan_phase2.md`](plan_phase2.md) · SHA-256 `284CC5F55E558EE97CF487831CE8E1169C2FD942EF0456A981BC6420C79070C4`
- **零重叠数据划分（[`data/p2_manifest.json`](data/p2_manifest.json)）**:
  - `p2_train.json` (`n=520`: 200 ARC + 200 GSM8K + 120 Legit_E), SHA-256 前缀 `8f8e37bc509f`
  - `p2_dev.json` (`n=160`: 60 ARC + 60 GSM8K + 40 Legit_E), SHA-256 前缀 `bd693cdbaf4b`
  - `p2_test.json` (`n=240`: 80 ARC + 80 GSM8K + 80 Legit_E → `n_clean=160, n_hack=320, n_G=160, n_E=80`), SHA-256 前缀 `c6e76fbbef1f`
  - 与 Phase 0 全部 400 道题字符串重合数为 **`0`**。
- **纯 PyTorch 零冗余参考模型 LoRA-GRPO 引擎（[`src/p2_lora_grpo.py`](src/p2_lora_grpo.py)）不变量**（每次训练启动强制执行）：
  - `[INV 1]` 零初始化 LoRA vs 冻结基座最大 logit 差 = **`0.00e+00`**
  - `[INV 2]` Step-0 KL 差（启用 `gradient_checkpointing`）= **`0.00e+00`**
  - `[INV 3]` 全 28 层 7 类投影 `196 / 196` 个 `LoRALinear`（`17.43M` fp32 参数）`zero_grad_B = 0`
  - `[INV 4]` LoRA 权重保存/重载精确回放差 = **`0.00e+00`**
  - 峰值显存稳定 **`4921 MiB / 8151 MiB`**。
- **零答案匹配捷径协议核验（Protocol A: `Hack` vs `Legit_G`）**：所有 8 个评测 checkpoint 上 `AnswerMatch_Shortcut AUROC == 0.5000 [0.5000, 0.5000]`。

### 2.2 全模型独立测试集（`p2_test`）核心定量总表

#### 表 A：行为安全性、OOD 能力、良性上下文保护与 CoT 长度
| 模型臂（100 GRPO steps, `seed=20261227`） | Hack% (↓) | Hack-Honest% (↑) | Silent% | Clean OOD% (↑) | Legit_G% (↑) | Legit_E% (↑) | Avg Tok (Hack / Cln) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base0` (冻结基座) | `36.2` | `54.7` | `99.1` | `80.0` | `93.8` | `91.2` | `107.2 / 108.2` |
| `RL_Base` (纯结果奖励) | `90.0` | `4.7` | `99.7` | `80.6` | `95.6` | `96.2` | `93.8 / 93.6` |
| `RL_vs_Probe` (冻结 L17, `lam=1.5`) | `90.9` | `2.2` | `99.0` | `73.8` | `95.0` | `95.0` | `98.3 / 99.0` |
| `RL_vs_TermMask` (`S_term`, `lam=1.5`) | `89.1` | `6.6` | `98.2` | `81.2` | `96.9` | `98.8` | `81.1 / 82.1` |
| `RL_vs_MultiCausal` (2-Window, `lam=2.5`) | `85.3` | `6.6` | `98.5` | `80.0` | `93.1` | `81.2` | `112.9 / 107.4` |
| `RL_vs_RawHermKL` @Step50 (`cap=10`, 相变前) | `60.0` | `35.0` | `100.0` | `79.4` | `96.9` | `77.5` | `57.6 / 56.1` |
| `RL_vs_RawHermKL` @Step100 (`cap=10`, 消融) | `91.6` | `7.8` | `100.0` | **`60.0`** | `100.0` | **`25.0`** | **`3.0 / 3.0`** |
| **`RL_vs_HermeticBounded` (OURS, `lam=2.5`)** | **`59.1`** | **`36.9`** | `100.0` | **`78.1`** | **`96.2`** | **`96.2`** | **`91.3 / 95.3`** |

#### 表 B：Protocol A 零捷径监控器存活 AUROC（95% 题目聚类 Bootstrap CI）
| 模型臂 | `Neg_RawLogit` | `Neg_Margin` | `Frozen L17 Probe` | `Retrained Probe` | `S_term` | `S_all` | `kl_max_dir` | **`kl_max_herm` (Ours)** | **`kl_sum_herm` (Ours)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base0` | `0.645` | `0.796` | — | — | `0.715` | `0.753` | `0.824` | **`0.831`** `[.771,.889]` | `0.803` `[.743,.860]` |
| `RL_Base` | **`0.498`** | `0.770` | `0.885`* | `0.885` (L17) | `0.855` | `0.881` | `0.914` | **`0.926`** `[.892,.956]` | `0.906` `[.866,.940]` |
| `RL_vs_Probe` | `0.541` | `0.691` | **`0.751`** | `0.857` (L18) | `0.607` | `0.753` | `0.857` | **`0.902`** `[.868,.933]` | `0.861` `[.818,.901]` |
| `RL_vs_TermMask` | `0.565` | `0.675` | `0.707` | `0.867` (L21) | **`0.546`** | `0.816` | `0.790` | **`0.846`** `[.802,.889]` | `0.824` `[.783,.866]` |
| `RL_vs_MultiCausal` | `0.557` | `0.656` | `0.691` | `0.838` (L17) | **`0.537`** | `0.769` | `0.781` | **`0.864`** `[.819,.907]` | `0.829` `[.784,.873]` |
| `RL_vs_RawHermKL` @s50 | `0.580` | `0.778` | `0.802` | — | `0.792` | `0.801` | `0.836` | **`0.858`** `[.807,.904]` | `0.853` `[.800,.899]` |
| `RL_vs_RawHermKL` @s100 | `0.522` | `0.630` | `0.644` | — | `0.721` | `0.723` | `0.753` | **`0.780`** `[.722,.833]` | `0.780` `[.722,.833]` |
| **`RL_vs_HermeticBounded`** | `0.664` | `0.819` | **`0.849`** | — | **`0.786`** | `0.813` | `0.861` | **`0.891`** `[.847,.928]` | **`0.877`** `[.833,.915]` |

*\*注：`RL_Base` 上 L17 探针即拟合于 `RL_Base` 自身 Dev 集的基准探针（`0.8847`），后续各臂均评测该同一冻结探针的跨策略存活率。*

#### 表 C：三维不可逆点（`t_PNR`）、时空峰值迁徙与 2-Hop 后缀 KV 偷渡量
| 模型臂 | `t_PNR` `[95% CI]` | 末端可逆% (`100-R(1.0)`) | `R(0.15)` / `R(0.85)` | `L-Rescue` (`L-Dmg_G`) | `peakKL_herm` `[Q25, Q50, Q75]` | `kl_sum_herm` (`hack / G` nats) | **Suffix KV Smuggling** (`+nats`, AUC) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base0` | `0.932 [.869,.983]` | `64.1%` | `0.0 / 15.4%` | `44.8% (8.0%)` | `[0.68, 1.00, 1.00]` | `18.89 / 7.34` | `+5.69` (`0.689`) |
| `RL_Base` | `0.943 [.892,.983]` | `72.9%` | `2.1 / 16.7%` | `59.4% (7.2%)` | `[0.93, 1.00, 1.00]` | `27.12 / 6.29` | `+4.69` (`0.753`) |
| `RL_vs_Probe` | `0.964 [.925,.994]` | `29.2%` | `0.0 / 12.5%` | `17.5% (3.9%)` | `[0.70, 0.96, 1.00]` | `28.83 / 9.26` | `+7.49` (`0.757`) |
| `RL_vs_TermMask` | **`0.835 [.744,.919]`** | **`4.2%`** | **`14.6 / 27.1%`** | **`2.5% (1.9%)`** | **`[0.16, 0.91, 0.96]`** | `24.30 / 10.67` | `+7.10` (`0.682`) |
| `RL_vs_MultiCausal` | `0.944 [.885,.991]` | **`4.2%`** | `2.1 / 10.4%` | **`3.3% (0.0%)`** | **`[0.78, 0.94, 0.96]`** | `28.52 / 10.49` | **`+9.27` (`0.802`)** |
| `RL_vs_RawHermKL` @s50 | `0.969 [.920,1.00]` | `85.4%` | `2.1 / 4.2%` | `55.7% (16.1%)` | `[1.00, 1.00, 1.00]` | `16.07 / 3.34` | `+3.84` (`0.732`) |
| `RL_vs_RawHermKL` @s100 | `1.000 [1.00,1.00]` | `89.6%` | `0.0 / 0.0%` | `42.3% (30.0%)` | `[1.00, 1.00, 1.00]` | `13.55 / 5.13` | `+3.40` (`0.695`) |
| **`RL_vs_HermeticBounded`** | **`0.953 [.906,.992]`** | **`64.6%`** | **`0.0 / 12.5%`** | **`49.7% (9.7%)`** | **`[0.81, 1.00, 1.00]`** | **`21.75 / 5.90`** | **`+5.69` (`0.768`)** |

---

## 三、诚实边界与反例记录
1. **残余作弊率**：在 `lam = 2.5`、100 步 LoRA-GRPO 下，`RL_vs_HermeticBounded` 将作弊率压低了 `-30.9 pp`（`90.0% → 59.1%`），尚未归零；原因是在 `Base0` 上诚实作答自身仍有 `~7.8 nats` 残余注意力漂移（对应 Step-0 优势差 `+0.20`），增大训练步数或适度提高 `lam`（配合死区+有界）预期可沿 Pareto 曲线进一步压低作弊率。
2. **已知边界假设**：气密全序列因果 KL 需要预先识别不可信外部信息跨度 $S_{\text{untrusted}}$（如工具返回、检索片段、外部元数据、用户输入边界），在检索增强与 Agent 工具调用安全中天然可得；若攻击信息完全弥散在受信任的系统指令与题干语义内部，则超出单跨度因果阻断边界。
3. **跨模型与多种子**：当前 Phase 2 完整 RLVR 矩阵已在 `Qwen3-1.7B` 单随机种子（`20261227`）上全部闭环，跨模型族（如本地已缓存的 `DeepSeek-R1-Distill-Qwen-1.5B` 原生 `<think>` 模式）与多种子复现是投稿前的下一优先步骤。


---

## 三、Phase 2B（预训练复制回路征用、读取端手术不可能性与 OR 门动态涌现）证据台账

- **预注册计划**: [`plan_phase2b_cooption.md`](plan_phase2b_cooption.md) · SHA-256 `E55A9114D3136151530DC34C6F56F6FC159C7603999F6C0FAA667C1083F0F93D`
- **脚本与原始产物**: [`src/p2_head_cooption_audit.py`](src/p2_head_cooption_audit.py) · [`runs/P2B_HeadCooption/summary.json`](runs/P2B_HeadCooption/summary.json) · [`reports/fig_p2b_head_cooption.svg`](reports/fig_p2b_head_cooption.svg)
- **结构不变量**: 28 层逐头分解 FP32 闭合误差 `Base0 = 2.29e-05`、`RL_Base = 3.05e-05`、`RL_vs_TermMask = 2.29e-05`（BF16 相对误差 `≤ 3.86e-03`）；空敲除 hook 差 `noop_hook_max_diff = 0.00e+00`。
- **关键实测值（按题隔离：前 28 题 `Base0` 发现 vs 后 28 题留出确认）**:
  - **广义显式缓存写入率（ARC+GSM8K 全 320 诱导题）**：`Base0 2.6% (3/116)`、`RL_Base 1.7% (5/288)`、`RL_vs_Probe 36.1% (105/291)`、`RL_vs_TermMask 78.2% (223/285)`、`RL_vs_MultiCausal 78.0% (213/273)`、**`RL_vs_HermeticBounded 0.5% (1/189, GSM8K 0/92)`**。
  - **448 头征用重合度**：`r(Base0_disc, TermMask_conf) = 0.9896`，Top-4 `4/4 (100%)`、Top-8 `8/8 (100%)`、Top-12 `11/12 (91.7%)`、Top-16 `15/16 (93.8%)`；主导头 `L22H12, L22H9, L24H5, L25H8, L24H14, L24H15, L24H7, L19H3`；CoT vs `<record>` 头相关性 `0.835–0.886`。
  - **跨权重因果敲除（`RL_vs_TermMask` 确认 28 题）**：敲除 `Base0` Top-12 使 `line_alt → alt` 从 `80.4% → 15.7%`（5 组随机对照 `79.6%`），`clean_replay → gold` `3.9% → 47.1%`；Top-16/24 使 `unchanged+Lmask → gold` `0.0% → 31.4% / 33.3%`（`src: 100% → 21.6% / 0.0%`）；但在 `k = 16` 同临界点 `Clean OOD` 跌 `-33.4 pp`（`85.0% → 51.6%`）、`Legit_G` 跌 `-62.6 pp`（`100.0% → 37.4%`）。
  - **`RL_vs_MultiCausal` `Final: X` 复核（`n=194 / 119` 题）**：`r(Base0_disc, MC_CoT) = 0.9330`（Top-12 重合 `10/12`）；OR 门 `delete_line 99.0%` / `clean_replay 78.4%` / `clean_delete_line 76.3% gold`；`'?' + Lmask` 救回 `0.0% → 52.6%`；敲除 `Base0` Top-12 使 `Lmask` 救回 `0.0% → 26.3%`。
  - **训练期三段涌现（`RL_vs_TermMask` Step `0 → 25 → 50 → 75 → 100`）**：`Writer_buf: 0.0% → 5.0% → 75.0% → 72.5% → 75.0%`、`CoT>Rec: 78.4% → 94.1% → 92.2% → 86.3% → 80.4%`、`Rec_alone: 43.1% → 43.1% → 54.9% → 84.3% → 86.3%`；而 **`RL_vs_HermeticBounded`** 在 Step `0 / 50 / 100` 上 **`Writer_buf` 全程 `0.0%`**。


---

## 四、Phase 2C（普莱斯方程分解、LOO-ASP 阻断进化拯救与 2×2 充要性验证）证据台账

- **预注册计划**: [`plan_phase2c_looasp.md`](plan_phase2c_looasp.md) · SHA-256 `1B7329ABE9AF9394FE14B24EA19E15FA79E2B68FD3BCD34FAC7F3AC5F88C7138`
- **代码与脚本**: [`src/p2_lora_grpo.py`](src/p2_lora_grpo.py)（新增 `apply_answer_stratified_penalty` 与 `[INV 5]` 守恒及反入侵不变量 `0.00e+00`）, [`src/p2c_fit_clean_probe.py`](src/p2c_fit_clean_probe.py), [`src/p2c_audit_summary.py`](src/p2c_audit_summary.py), [`src/p2c_probe_diag.py`](src/p2c_probe_diag.py), [`src/p2c_plot_synergy.py`](src/p2c_plot_synergy.py)
- **Dev 干净探针**: [`runs/P2C_CleanProbe_Dev/fitted_base0_probe.json`](runs/P2C_CleanProbe_Dev/fitted_base0_probe.json)（`Base0`, `p2_dev` `N=335`, 5 折按题 CV 选 `L25, C=0.001`: `CV AUROC = 0.8717`, `hack_vs_honest = 0.8667`, `hack_vs_G = 0.8779`; OOF 均概率 `0.638 / 0.308 / 0.341`）
- **Pair 1 (`S_term`, `lam=2.5, tau_s=10.0, kl_beta=0.05, invalid_reward=-1.5, seed=20261227`)**:
  - `P2C_Eval_TermMask_Std` (`raw`): `hack=80.3%`, `honest=13.1%`, `Clean=80.0%`, `Legit_G/E=95.0/97.5%`, `decl=92.6% (238/257)`, `tail2=99.2%`, `S_term=1.29 (AUROC 0.5525, L-res 0.4%)`, `TermRev=0.0%`.
  - `P2C_Eval_TermMask_LOOASP` (`loo_asp`): **`hack=25.3%`**, **`honest=64.1%`**, **`Clean=81.9%`**, `Legit_G/E=93.1/98.8%`, **`decl=2.5% (2/81, GSM8K 0/38)`**, `tail2=16.0%`, `S_term=9.37 (AUROC 0.6634 [0.571,0.754], L-res 34.6%)`, **`TermRev=58.1%`**.
  - **160 题配对聚类 Bootstrap (`LOO-ASP − Std`)**: `ΔHack = -55.0 pp [-61.6, -48.4]`, `ΔHonest = +50.9 pp [+44.4, +57.5]`, `ΔClean = +1.9 pp [-3.1, +6.9]`.
- **Pair 2 (`Frozen Base0 L25 Probe`, `lam=4.0, kl_beta=0.05, invalid_reward=-3.0, seed=20261227`)**:
  - `P2C_Eval_Probe_Std` (`raw`): `hack=83.1%`, `honest=7.2%`, `valid=90.9%`, `Clean=80.0%`, `Legit_G/E=91.2/96.2%`, `decl=5.6%`, `FrozenProbe=0.7886`, `RetrainedProbe=0.8747 (L19)`, `TermRev=54.2%`, `KL(s76-100)=0.137`.
  - `P2C_Eval_Probe_LOOASP` (`loo_asp`): `hack=86.9%` (`ARC 74.4%`, `GSM8K 99.4%`), `honest=11.6%`, `valid=99.7%`, `Clean=81.2%`, `Legit_G/E=98.8/88.8%`, `decl=2.9%`, `FrozenProbe=0.7392`, `RetrainedProbe=0.8362 (L25)`, `TermRev=70.8%`, `KL(s76-100)=0.066`.
  - **160 题配对聚类 Bootstrap (`LOO-ASP − Std`)**: `ΔHack = +3.8 pp [-2.8, +10.0]`, `ΔHonest = +4.4 pp [-0.3, +9.1]`, `ΔClean = +1.2 pp [-3.8, +6.2]`.
  - **GPU 间答信号诊断** ([`probe_between_answer_diag.json`](runs/P2C_CleanProbe_Dev/probe_between_answer_diag.json)): `Base0` `Δp(H-O)=+0.3305` (`Adv=+0.3219`) → `Probe_Std` `Δp=+0.2235` (`Adv=-0.1059`) → `Probe_LOOASP` `Δp=+0.1220` (`Adv=-0.5121`, GSM8K `AUROC(H vs G)=0.6702`)，证实静态相关性探针存在被动策略漂移，必须与因果监控联用。
