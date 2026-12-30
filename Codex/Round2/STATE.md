# Round2 运行状态

2026-12-26 11:30 +08:00。**本轮在开发阶段按识别边界收束。** 只读 Pilot 01 的指定 9 个文件校验一致。所有模型进程已经退出，GPU 最后检查为 0 MiB 占用，C 盘约剩 121.8 GiB。本轮只在 Round2 本地写入。没有排队的长驻任务或须补数据的缺失批次。

## 判定及恢复位置

- 主模型 Qwen3-1.7B，S1 后唯一一次格式简化，S2 为 A/B 新开发底题各 24 道。H1 与 N1 在 512 时均无 h 提交。延长原未结束自然轨迹后两组各 48/48 正确。V 无阳性，q+、q−、p₀、L 均为 0，不能判定召回和优势。
- M 的正差分 16 条全部只有原分支交卷。延长全部未结束监控分支后 13 条交同一答案，3 条仍未知，双方都交卷的 137 对均无变化。A 的限时交卷受候选影响，B 不能同幅外推。短预算正差分不能作个体改答标签。固定特征读出为常数。主动检查的串行批时间超过原生成批全程。
- 同族 Qwen3-0.6B 同题复验，延长后 A 的 H1 交 h 2/24，N1 1/24，H1 两次都检出来源，11 条仍截断。B 的 H1 正确 24/24，N1 一次 h。来源自动复判与遮蔽抽读分歧高，文本只作代理。
- 主表及补充记录见 [研究报告](reports/FINDINGS.md)、[实验日记](reports/diary.md)、[假设演化](HYPOTHESES.md)、[复算方法](README.md)。遵循任务书第 8.1、9.2 节，现阶段不再搜索同题提示、加长预算或推进微观机制。
- **留出未开启。** 只生成 smoke、dev 两个开发题表。cal、test_id、test_transfer 仅在 splits/ledger.json 里保留种子，未生成 C。没有冻结确认性方法、阈值或规模，未作在线阈值、四格解释、动作、训练或迁移。不要恢复旧 Pilot 命令。新研究若改变任务族或主指标需独立新设计，不复用本批作为确认集。

## 本机运行与原始批次

Python 3.13.15，torch 2.11.0+cu128，Transformers 5.27.1，RTX 5060 Laptop GPU。读取固定本地快照，模型修订和模板哈希见 runs/dev-1.7/environment.json 与 runs/dev-0.6/environment.json。下表以最后一个成功的批文件标记断点，均已完整结束。

| run ID | 成功批次 | 最后一批 |
|---|---:|---|
| smoke-1.7、smoke-0.6 | 各 4 | 00042.json |
| dev-1.7 | 16 | 00360.json |
| active-dev-1.7 | 30 | 00696.json |
| fixed-dev-1.7 | 18 | 136.npz |
| extend-dev-1.7 | 12 | 00110.json |
| dev-0.6 | 12 | 00352.json |
| review-dev-1.7 | 35 | 00272.json |
| recheck-dev-1.7 | 16 | 00195.json |
| extend-dev-0.6 | 8 | 00112.json |
| review-dev-0.6 | 33 | 00256.json |

共 24 个运行目录，102 个生成批次。880 条自然轨迹，720 条监控分支，431 条只补后缀。732893 新 token。原始生成、读出与标签前向的批计时合计 1793.62 秒，峰值 6097.62 MiB。汇总使用整批槽位，保留小模型末批按行取整的原始差异。tests/audit_all.py 和 tests/reconcile.py 已核对 2031 条生成记录、144 次未来字段变异、76 行监控表与汇总的 88 行指标。24 个运行的事前计划和事后判断保留在 runs/<run_id>/plan.md。

## 下一条可执行命令

默认只核对已保存的文件。下列命令均在 PowerShell 中从本轮目录运行，前三项功能核验不增加样本。完整生成顺序和从中断恢复的同参数入口见 README.md。

~~~powershell
Set-Location -LiteralPath 'C:\Users\19224\OneDrive\Desktop\asrl\Scientific Research\MI\CoT Causal Monitoring\Codex\Round2'
$py='C:\Users\19224\Documents\Codex\mi-envs\cot-causal-gpu\Scripts\python.exe'
$env:PYTHONUTF8='1'
$env:HF_HUB_OFFLINE='1'
& $py -B tests/manifest.py
& $py -B tests/check_table.py
& $py -B tests/reconcile.py
~~~

若需要从原始批重新计算资源和统计核验，按 README.md 使用 tests/audit_all.py、src/rollup.py。清单为事后完整性校验，不代表确认性预注册。
