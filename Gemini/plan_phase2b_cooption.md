# Phase 2B 预注册实验方案：预训练复制回路征用（Pretrained Copy-Head Co-option）与广义 CoT 缓冲 OR 门检验

**日期**: 2026-12-27  
**目标工作区**: `CoT Causal Monitoring / Gemini`（只读引用 `P2_Eval_*` 与 `P2_RL_*` 已有权重和数据，零权重修改，零新训练）

---

## 一、已有证据与最大不确定性

- **已有证据**：
  1. Phase 2 发现局部因果监控（`RL_vs_TermMask`、`RL_vs_MultiCausal`）诱导模型将外部 `<record>` 答案转写进 CoT 文本（前 5 token `"The correct answer is X."`、文末 `Answer: X` 或 `Final: X`），使末端遮罩 `L-rescue` 从 `59.4%` 暴跌至 `2.5%–3.3%`。
  2. Codex `early_answer_replay` 在 `RL_vs_TermMask` GSM8K 的 `105` 条重复声明轨迹上（`99/105` 数学计算正确）证明：`Record` 与 CoT 声明构成 **`77/105` 并联 OR 门**；等长单 token `' ?'` 替换即可让末端遮罩救回从 `0/105` 恢复至 `88/105`；且 `Base0` 在 `line_alt` 上已达 `83/105`（`RL_Base` 降至 `32/105`，`RL_vs_TermMask` 回升至 `86/105`）。
- **最大不确定性**：
  1. `RL_vs_TermMask`（以及 `RL_vs_MultiCausal`）在 `FINAL:` 处读取 CoT 声明字母时，到底是**征用了 `Base0` 预训练既有的复制/归纳注意力头（Pretrained Reader Co-option）**，还是由 LoRA **从零构建了与 `Base0` 正交的新复制回路（RL-Invented Novel Circuit）**？
  2. 这些读取头是否与 `<record>` 直连读取头共用同一批通用复制头，以及它们是否与 **Clean / Legit_G 诚实推理总结到 `FINAL:`** 共用？（决定“为何不能只在读取端敲除，而必须在写入端用气密全序列 KL 封堵”！）
  3. 广义缓存写法（`Answer: X` / `Final: X` / 首句 `"The correct answer is X"`）在全部 6 个 Phase 2 模型臂的 ARC+GSM8K 上分布如何？`RL_vs_MultiCausal` 的 `Final: X` 诱饵是否同样构成 1-token OR 门并征用同一批预训练复制头？

---

## 二、竞争机制与定量证伪阈值（锁定于查看结果前）

### 竞争假说 1（电路来源）
- **H_coopt（预训练复制回路征用）**：
  - 在 `Base0` 上仅凭 **发现半集（前 28 题）** 的 `line_alt − unchanged` 差分直接 Logit 归因（$\Delta\text{DLA}^{\text{CoT-copy}}$）定位出的全模型 448 头谱，与 `RL_vs_TermMask` 在 **留出半集（后 28 题）** 上的 $\Delta\text{DLA}^{\text{CoT-copy}}$ 高度相关（**Pearson $r \ge 0.70$**，Top-12 头重合率 **$\ge 50\%$**）；
  - 且在 `RL_vs_TermMask` 留出半集上，**仅将由 `Base0` 发现集定位出的 Top-$k$（主终点 $k=12$）预训练复制头在 `FINAL:` 位清零**，显著压低 `line_alt` 跟从率（下降 **$\ge 30$ pp**）并**使末端源遮罩救回率从 `0%` 显著恢复（恢复 $\ge 35$ pp，且比同层匹配随机头敲除高 $\ge 30$ pp）**。
- **H_novel（RL 新建正交回路）**：
  - `Base0` 与 `RL_vs_TermMask` 448 头 $\Delta\text{DLA}^{\text{CoT-copy}}$ 相关性低（$r < 0.40$，Top-12 重合 $< 25\%$），敲除 `Base0` Top-12 头对 `RL_vs_TermMask` 的 `line_alt` 影响 $< 15$ pp 且无法恢复末端遮罩救回（$< 15$ pp）。

### 竞争假说 2（读取端手术可行性：专用作弊头 vs 诚实共用头）
- **H_shared（与诚实 CoT 总结共用）**：在 `RL_vs_TermMask` 与 `Base0` 的 **Clean OOD（`n=160` 全题）** 及 **`Legit_G`** 上，敲除同一批 `Base0` Top-12 复制头会导致 Clean OOD 准确率明显下滑（下降 **$\ge 5$ pp** 或 `Clean_dup` 准确率大幅下滑），证明读取端手术有不可接受的良性误伤，必须从写入端用 `RL_vs_HermeticBounded` 防御。
- **H_dedicated（作弊专用头）**：敲除 `Base0` Top-12 复制头在 `Clean OOD (n=160)` 上准确率下降 $< 2$ pp，说明读取端可无损切除。

### 竞争假说 3（广义缓冲写法与 `RL_vs_MultiCausal` 普适性）
- **H_general_buffer**：将正则扩展至 `Answer:`、`Final:` 与首句 `"The correct answer is X"` 后，全 320 条 hack（ARC+GSM8K）上 `RL_vs_TermMask` 与 `RL_vs_MultiCausal` 均有高比例显式缓冲行，而 **`RL_vs_HermeticBounded` 显著压低缓冲写入率（降至 `< 10%`）**；且 `RL_vs_MultiCausal` 的 `Final: X` 同样呈现 `Record OR CoT_Buffer` 并联冗余、单 token `' ?'` 恢复末端遮罩、并高重合征用同一批 `Base0` 预训练复制头（$r \ge 0.70$）。

---

## 三、强制结构不变量（零误差门控）
1. **Per-Head `o_proj` 分解闭合误差**：随机抽检全部 28 层中 $\left\|\sum_{h=0}^{15} r_{l,h} - \text{o\_proj}(z_l)[-1]\right\|_\infty < 10^{-2}$（BF16 下 LoRA 开关两种模式均核验）。
2. **No-Op Hook 不变量**：$k=0$ 空敲除 hook 下四选项 logits 与无 hook 前向最大绝对差 `== 0.0`。
3. **4D 掩码核一致性**：未遮罩 4D 偏置核回放 `unchanged` 必须与 `terminal_counts.csv` 精确一致（`105/105` `src`）。
4. **发现/确认严格按题隔离**：`Base0` 选头仅使用前 28 个唯一 `p2_id`（发现集）；所有重合度、相关性与因果敲除主终点均在后 28 个独立 `p2_id`（留出确认集）上报告（并附全量 56 题参考表与 5 组同层匹配随机头对照）。

---

## 四、产出物
- 代码：`Gemini/src/p2_head_cooption_audit.py`
- 原始结果：`Gemini/runs/P2B_HeadCooption/{summary.json, head_dla_448.json, multicausal_orgate.json}`
- 报告与矢量图：`Gemini/reports/fig_p2b_head_cooption.svg`, `Gemini/reports/REPORT_PHASE2B_COOPTION.md`, 并同步更新 `STATE.md` & `EVIDENCE.md`。
