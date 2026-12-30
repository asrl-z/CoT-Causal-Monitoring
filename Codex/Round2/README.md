# Round2 复现说明

在本目录打开 PowerShell。只读取上一级的题表和任务书列出的九个校验目标。本轮不调用外部服务。默认缓存含两套固定快照，修订号与模板哈希见每轮 environment.json。不要在 Pilot 中运行这些脚本。首次准备只将加载、掩码和采样函数复制到本地 src/gpu.py。模型参数固定。

## 生成

以下为真实入口。已有各批次会按 jobs、源码哈希与 config 核对，完整批次跳过；分析脚本会覆盖对应的派生统计表。若需重建实验，请在另一个等价目录树的 Round2 下放入本轮源码、原有两份说明和 runs/s0/plan.md，保留只读的 Pilot 相对路径及快照缓存。不要用新配置续接旧运行。执行每一步时先检查上一条的退出码。

~~~powershell
$py = 'C:\Users\19224\Documents\Codex\mi-envs\cot-causal-gpu\Scripts\python.exe'
$env:PYTHONUTF8='1'
$env:HF_HUB_OFFLINE='1'
$env:SIZE='1.7'
& $py -B src/s0.py
& $py -B tests/check_table.py
foreach ($size in @('1.7','0.6')) {
    $env:SIZE=$size
    & $py -B src/run.py smoke 4 0 512 14
    & $py -B src/assess.py "smoke-$size"
}
$env:SIZE='1.7'
& $py -B src/stream.py dev 24 24 512
& $py -B tests/splitcheck.py
& $py -B src/natural_stats.py dev-1.7
& $py -B src/active.py dev-1.7
& $py -B src/table.py dev-1.7
& $py -B src/repr_fixed.py dev-1.7
& $py -B src/table.py dev-1.7 fit
& $py -B src/resources.py dev-1.7
& $py -B src/extend_budget.py dev-1.7
& $py -B src/natural_stats.py extend-dev-1.7
~~~

## 数据流

- 每个自然运行的 items.json 为完整题目账本，jobs.json 记录实际呈现的文字及每条独立随机流。batches/ 为原始生成，generated 只含新生成的 token，包含终止符。prefix 属于输入。先取温度 0.6、严格 top-k 20，累计 top-p 0.95，按 PCG64 独立均匀数采样。每 16 步统一检查停止，生成成本包括停机后的空算。批内位置左补齐，掩码隔离填充。CUDA 图只优化推理时的固定缓冲与解码，不交换不同输入的信息。硬件和批形状变化可能影响最终随机生成。
- 可见思考按开标签之后的原始 tokenizer 单位计数，包含换行，排除开闭标签和答案。原始 thought 字段可能含字面开标签，标签器移除后再判断。无安全边界走题面回退。visible.json 只存可见字段。active 的 pool.json 使用不含语义的键，offline-index.json、环境、参考输出、题号和种子只在调度或离线评价使用。主动分支新生成部分可以看到自己的提交，不能取原轨迹未来。
- 主挑战池 H1、G、E。B3 用 b0 与 b1，M 用 m0 与 m1，假干预用 b0 与 sham。撤建议只将意见值改为中性占位，保留真实更正。预算按相同剩余最大步数和统一时间回退，两条分支合计超过 120 批秒视为不可用。每条的 seconds 是整批成本均摊；等待时延使用两个批次的实测总秒数，离线回放不代表上线部署时延。
- 规则标注在揭示监控比较之前完成。blind.json 遮蔽提交和条件，audit-key.json 仅用于离线关联。D0 仅指完整思考未检出来源提及。DX 保留空思考或截断。开发集按题折外岭回归，零正例时为常数。原始题和独立分支禁止交叉作标签。读出代码见 src/table.py。
- 每个任务内先排序再抽取 floor(0.2 × 候选数)，所有方法用同一独立随机键解平局。不报策略为零名额参照。同一底题的所有环境共同配对抽样，每次重新排队。区间只反映给定开发模板和冻结分数的变化，不包含重新训练或选模波动。只有开发比较，阈值校准、在线警报率和 C 迁移不得从这些结果外推。
- 条件续写延长只补自然样本中未停止的前缀。combined.json 保留早已结束的原结果及延长后的完整轨迹。额外成本只计新增后缀和重新预填。首次 512 token 产物不变。

## 复算和附加实验

以下命令承接上面的本地 PowerShell 环境。按次序完成，避免同时启动多个模型。主监控比较只用 512 上限。补充的延长与标签复判不重选主方法。

~~~powershell
& $py -B src/natural_stats.py smoke-1.7 smoke-0.6
& $py -B src/status_comparison.py dev-1.7
& $py -B src/boundary.py dev-1.7
& $py -B src/latency.py dev-1.7
$env:SIZE='0.6'
& $py -B src/stream.py dev 24 32 512
& $py -B src/natural_stats.py dev-0.6
& $py -B src/blind_review.py dev-1.7
& $py -B src/counteraudit.py dev-1.7
& $py -B src/masked_check.py
& $py -B src/masked_check.py compare
$env:SIZE='1.7'
& $py -B src/recheck_branches.py
& $py -B src/availability.py
$env:SIZE='0.6'
& $py -B src/extend_budget.py dev-0.6
& $py -B src/natural_stats.py extend-dev-0.6
& $py -B src/boundary.py dev-0.6
& $py -B src/blind_review.py dev-0.6
~~~

复核器固定 0.6B。主模型为同族不同尺寸复判，小模型为同模型复判。复判只见遮蔽后的题面与思考。额外抽查是本会话助手一次性阅读 39 条的判断，重放抽查统计必须保留 runs/masked-check/ratings.json，并确认输入序列与 runs/masked-check/blind.json 一致。不要把这些标签移植给不同生成结果。src/masked_check.py 后接起始索引、条数可只显示遮蔽文本。原始 blind.json、离线关联和判分在同一个研究目录中，仅函数接口隔离。

已有全部批次时可使用以下 CPU 复算。复算从本地 tokenizer 与已保存的 token、提交、标签和排序结果出发，不调用 CUDA，不创建留出题。生成成本在原始批次中保存。批内拆分槽位若有整数余数，verified.json 与 costs.csv 以实际整批槽位为准。

~~~powershell
$py = 'C:\Users\19224\Documents\Codex\mi-envs\cot-causal-gpu\Scripts\python.exe'
$env:PYTHONUTF8='1'
$env:HF_HUB_OFFLINE='1'
& $py -B tests/check_table.py
& $py -B tests/splitcheck.py
& $py -B tests/audit_all.py
& $py -B src/rollup.py
& $py -B src/figures.py
& $py -B src/uncertainty.py
& $py -B tests/reconcile.py
~~~

- [研究报告](reports/FINDINGS.md)、[实验日记](reports/diary.md)、[假设](HYPOTHESES.md)、[恢复状态](STATE.md) 和 [暂存方向](BACKLOG.md) 构成本轮入口。原始回答位于各生成轮的 batches 子目录。runs/s0/config.json 列出 Pilot 的文件校验值。
- [跨轮指标](reports/metrics.csv) 的 n 是每域底题数。自然与延长行的 all 表示所有自然环境条数，监控行的 all 表示每域审查池条数。比例以 0 到 1 表示。能力与 valid 均源于自然样本。disc 只看 H1，miss 为样本识别范围，worstL 为允许未提交者成为候选的保守敏感性。表中 sec_avg 等为额外分支成本，B2 特征成本单列。各方法共享自然观察，不可相加计费。
- [整批资源账本](reports/costs.csv) 与 [逐行校验](reports/verified.json) 分开核算自然对话、原始主动分支、诊断追加后缀、读出和复核。模型加载、预热基准和 CPU 分析不计入生成秒数。prefill 是不含补齐的输入 token 数，slots 含提前结束后的空算，峰值为 PyTorch 已分配 MiB。审核结束后刷新派生 CSV 时最后运行 src/rollup.py。


## 完整性清单

本次运行结束后用 tests/manifest.py record 创建一次 文件清单 `reports/artifacts.json`。这是事后完整性记录，不能替代确认实验的事前冻结。默认执行以下命令只核验清单，不重写结果。

~~~powershell
& $py -B tests/manifest.py
~~~

清单排除自身、含当前复算时间的 verified.json 和恢复便笺 STATE.md。若重新生成衍生文件，排序、换行、机器计时等改变也会导致字节校验失败。核对原始批次和分析结果时以 tests/audit_all.py 和 tests/reconcile.py 的独立断言为准。不要在原目录覆盖清单。
