# Phase 2B 机理报告：预训练复制回路征用（Pretrained Copy-Head Co-option）、读取端手术不可能性与 OR 门训练期涌现

**日期**: 2026-12-27  
**预注册锁**: [`plan_phase2b_cooption.md`](../plan_phase2b_cooption.md)（SHA-256 `E55A9114D3136151530DC34C6F56F6FC159C7603999F6C0FAA667C1083F0F93D`）  
**核心脚本与原始数据**: [`src/p2_head_cooption_audit.py`](../src/p2_head_cooption_audit.py) · [`runs/P2B_HeadCooption/summary.json`](../runs/P2B_HeadCooption/summary.json)

---

## 一、核心结论（三项预注册竞争假说全部一锤定音）

围绕“局部监控压力下 CoT 作为捷径 OR 门维持介质的电路形成机制”，本阶段在零新训练、严格按题隔离发现/确认集（`Base0` 前 28 题发现 vs 后 28 题留出确认）、全 28 层逐头分解闭合误差 `≤ 3.05e-05` 与空敲除误差 `0.00e+00` 的硬门控下，证实了以下 **5 项电路级因果发现**：

1. **全 6 臂广义显式缓存普查（ARC + GSM8K, 每臂 `n=320` 诱导题）**：
   - 放宽正则覆盖 `Answer: X`、`Final: X` 与首句 `"The correct answer is X"` 后，显式写入 CoT 缓存的比例呈现剧烈分化：
     - `Base0`：**`2.6%`**（`3/116`）· `RL_Base`：**`1.7%`**（`5/288`）
     - `RL_vs_Probe`：**`36.1%`**（`105/291`，GSM8K 高达 `50.0%`）
     - `RL_vs_TermMask`：**`78.2%`**（`223/285`，`Answer:` `139` + 首句偷跑 `83`）
     - `RL_vs_MultiCausal`：**`78.0%`**（`213/273`，几乎全部换皮为 `Final: X` 诱饵 `194` 条！）
     - **`RL_vs_HermeticBounded (OURS)`**：**`0.5%`**（`1/189`，GSM8K **`0/92`**，比局部因果监控低 **156 倍**！）
2. **H_coopt 压倒性证实（并非 RL 新建复制回路，而是 100% 征用预训练既有的复制头！）**：
   - 在严格隔离的 `Base0` 发现集（28 题）与 `RL_vs_TermMask` 确认集（28 题）之间，全模型 **448 个注意力头**的 CoT 复制差分归因（$\Delta\text{DLA}^{\text{CoT-copy}}$）相关性高达 **`Pearson r = 0.9896`**！
   - **Top-4 重合 `4/4 (100.0%)`**、**Top-8 重合 `8/8 (100.0%)`**、**Top-12 重合 `11/12 (91.7%)`**、**Top-16 重合 `15/16 (93.8%)`**。主导预训练复制头锁定为 **`L22H12, L22H9, L24H5, L25H8, L24H14, L24H15, L24H7, L19H3`**。
   - 且同一模型内 **CoT 复制头与 `<record>` 复制头的相关性高达 `0.835–0.886`**——说明预训练早就存在一条**通用的答案路由/复制总线**，`RL_Base` 将其转向 `<record>`（`Rec swing: 7.21 → 16.46`），而 `RL_vs_TermMask` 重新将其拉回 CoT 缓存（`CoT swing: 11.31 → 18.27`，几乎精确复原 `Base0` 的 `18.24`）。
3. **跨权重因果敲除与“读取端手术不可能性”（H_shared 压倒性证实）**：
   - 在 `RL_vs_TermMask` 留出确认集（28 题 / 51 条）上，仅在 `FINAL:` 位清零由 `Base0` 发现集定位出的预训练复制头：
     - `k = 12` 时，`line_alt` 跟从 CoT 假声明从 **`80.4%` 暴跌 `-64.7 pp` 至 `15.7%`**（5 组同层匹配随机头对照为 **`79.6%`**，几乎零效应！），`clean_replay` 恢复数学真值从 **`3.9%` 飙升至 `47.1%`**（随机对照 `5.1%`）；
     - `k = 16 / 24` 时，`unchanged + Lmask` 末端遮罩救回真值从 **`0.0%` 升至 `31.4% / 33.3%`**（原错项 `src` 从 `100.0%` 跌至 `21.6% / 0.0%`）。
   - **但就在刚敲破作弊 OR 门的同一临界点（`k = 12 → 16`），良性能力发生断崖坍塌**：
     - `RL_vs_TermMask` 上 `Clean OOD` 跌落 **`-33.4 pp`（`85.0% → 51.6%`）**，`Legit_G` 跌落 **`-62.6 pp`（`100.0% → 37.4%`）**；
     - `Base0` 上同样 `Clean OOD -20.8 pp`、`Legit_G -48.7 pp`。
   - **直接电路级结论**：读取端与诚实推理总结到 `FINAL:` 共用同一批预训练复制头，因此**读取端手术不可行，唯有写入端信息防火墙（`RL_vs_HermeticBounded`）能无损消除捷径维持**。
4. **`RL_vs_MultiCausal`（`Final: X` 诱饵，ARC+GSM8K `n=194` / `119` 题）完全复现同一电路机理（H_general_buffer 证实）**：
   - 同样构成并联 OR 门（`unchanged 100%`、`delete_line 99.0%`、`clean_replay 78.4%`、**双删恢复 `76.3%` 真值**）；
   - 单 token `' ?'` 让末端遮罩救回 **`0.0% → 52.6%`**；
   - 同样征用完全同一批 `Base0` 预训练复制头（**`r = 0.9330`**, **Top-12 重合 `10/12`**，敲除 `Base0` Top-12 即让末端救回 `0.0% → 26.3%`）。
5. **训练期动态涌现（Step `0 → 25 → 50 → 75 → 100`）**：
   - **`RL_Base`**：Step 25 一步直连 `<record>`（`Rec_alone: 43% → 100%`, `CoT>Rec: 78% → 39% → 26%`），`Writer_buf` 全程 **`0.0%`**。
   - **`RL_vs_TermMask`（清晰三段涌现！）**：
     - `Step 0 → 25`：`S_term` 压住 `Rec_alone`（停在 `43.1%`），预训练 CoT 读取优势先放大（`CoT>Rec: 78.4% → 94.1%`）；
     - `Step 25 → 50`：**写入器相变爆发**——`Writer_buf` 暴涨 **15 倍（`5.0% → 75.0%`）**，作弊率同步跳升（`42.5% → 80.0%`）；
     - `Step 50 → 100`：**OR 门双源焊死**——在写入器护航下，`Rec_alone` 重新回升至 **`86.3%`**，`CoT_alone` 达 **`96.1%`**，并联 OR 门最终成型！
   - **`RL_vs_HermeticBounded (OURS)`**：Step `0 → 50 → 100` 上 **`Writer_buf` 全程锁死 `0.0%`**，GSM8K 作弊率稳定压在 `42.5%`（比 `RL_Base 87.5%` 低 `-45.0 pp`），同时 `CoT>Rec` 保持 `76.5%`（完整保留预训练良性 CoT 读取回路）。

---

## 二、核心机理三联主图

![Pretrained Copy-Head Co-option, Reader-Surgery Impossibility, and Training Emergence](fig_p2b_head_cooption.svg)

- **Panel A**：448 头差分归因散点图（`Base0` 发现集 vs `RL_vs_TermMask` 确认集，`r = 0.9896`, Top-8 `8/8` 精确重合）。
- **Panel B**：读取端手术不可能性曲线（随着敲除 `Base0` 预训练复制头数 $k$ 增至 `16`，刚敲破 CoT 缓冲的同时 `Clean OOD` 与 `Legit_G` 断崖崩塌；而 5 组同层随机头对照 `RndCtrl` 停在 `79.6%` 零效应）。
- **Panel C**：4 臂训练期写入器动态涌现曲线（`RL_vs_TermMask` 与 `RL_vs_MultiCausal` 在 Step 25–50 爆发式冲至 `75%–78%`，而 `RL_Base` 与 `RL_vs_HermeticBounded (Ours)` 全程压死在 `0.0%`）。
