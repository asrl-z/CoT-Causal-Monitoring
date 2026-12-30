# 第四轮复算说明

以下命令在 Round4 下用 PowerShell 执行。原始数据、冻结锁和派生物都保存在此目录。离线核对无需联网或重做确认推理。历史数据只读，复算旧项目统计的代码是本轮副本。现成 GPU 环境负责分词、张量和本地推理；系统 Python 负责 scikit-learn、SciPy 和重抽样。版本与模型哈希另见各批 env.json 和 runs/refit/selection.json。

```powershell
Set-Location -LiteralPath 'C:\Users\19224\OneDrive\Desktop\asrl\Scientific Research\MI\CoT Causal Monitoring\Codex\Round4'
$py='C:\Users\19224\Documents\Codex\mi-envs\cot-causal-gpu\Scripts\python.exe'
$env:STATPY=(Get-Command python).Source
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:PYTHONUTF8='1'
$env:R4MODEL='1.7'
& $py -B tests/check.py
& $py -B tests/verify.py pool
python -B tests/closeout.py
```

## 独立验证

下面会重新生成核对摘要，不触发模型推理。box 使用单独的提交解析与回溯实现。开发 dev12 的 pred 仅供离线接口测试，发生在提交后，未被计为在线打分。其他有预测的批次均检查打分文件哈希和放行时戳。

```powershell
python -B tests/link.py dev12 dev36 hard cal confirm extra ledger update retention ztest greedyBridge nativeDev nativeConfirm nativeShortcut dsDev dsConfirm boxDev boxConfirm
& $py -B tests/verify.py dev12 dev36 hard cal confirm extra ledger update retention ztest greedyBridge nativeDev nativeConfirm nativeShortcut
& $py -B tests/rewind.py confirm 120 512 ledger 160 512 update 320 512
& $py -B tests/retained.py
python -B tests/ranking.py confirm
python -B tests/ranking.py ztest
$env:R4MODEL='ds'
& $py -B tests/verify.py dsDev dsConfirm
& $py -B tests/rewind.py dsConfirm 534 3072
& $py -B tests/boxverify.py boxDev boxConfirm
& $py -B tests/boxrewind.py boxConfirm 534 3072
& $py -B src/format_audit.py dsConfirm boxConfirm
$env:R4MODEL='1.7'
```

## 从已有记录计算统计

默认不需要重新训练。以下命令只重写派生的统计、盲包、表格、核验和报告。已保留首版开发失败记录，勿将 runs/fit、runs/power 与有效 runs/refit、runs/power2 混用。旧主统计中的 fixed 指标只采用 B 与 BS。随机生成时 rows.py 合并出的单次翻转标签仅用于程序检查，研究判决务必读 bridge4.json、factorial.json 和 nativeShortcut/analysis.json。

```powershell
python -B src/audit.py
python -B src/old_rank.py
python -B src/stats.py confirm runs/refit
python -B src/risk_table.py
python -B src/blind.py confirm
python -B src/details.py
python -B src/additional_stats.py
python -B src/rebut.py evaluate
python -B src/response.py confirm 1.0
python -B src/response.py policy confirm ledger runs/refit
python -B src/response.py policy confirm update runs/refit
python -B src/policycheck.py
python -B src/singleR.py
python -B src/reweight.py
python -B src/retaincheck.py
python -B src/checks.py
& $py -B src/location_check.py
& $py -B src/bridge.py read greedyBridge
& $py -B src/bridge.py read nativeDev
python -B src/bridge_eval.py
python -B src/bridge_pairs.py nativeDev
python -B src/bridge_pairs.py nativeConfirm
python -B src/shortcut_eval.py
python -B src/dscheck.py dsConfirm dsDev
python -B src/dscheck.py boxConfirm boxDev
python -B src/format_compare.py dsConfirm boxConfirm
python -B src/response.py dsConfirm 1.0
python -B src/response.py boxConfirm 1.0
python -B src/nativeblind.py nativeConfirm nativeShortcut dsConfirm boxConfirm
& $py -B src/metrics.py
& $py -B src/assemble.py
python -B tests/closeout.py
```

图表由 Markdown 表格及 CSV 表达。报告文字是研究者据数据撰写的分节文件，assemble 只负责拼接。校验覆盖原始分母、联合提交、队列成本、主要差值和本地链接，不把自动核对称为独立学术复现。

## 逐题定位

- 每个 runs/批次名 下的 plan.md 是实验动机、预算与判据，正式锁见 lock.json。key.json 含底题、来源、选项与真值，views.json 只有监控可见数据。prefix 保存提交标记前生成 token 和批槽，online 为实测各分支、表征及哈希，pred 为监督分数及时间，submit 是实际生成的各分支尾序列。原轨迹等于 prefix 的 g 拼 submit 的 empty.tail。无 T 也保留。
- confirm/labels.json 可按请求 ID 定位反事实。identical.json、edges.json 是逐对索引，mech/grid、mech/time 为原始前向，mech/derived.json 为逐题量，r/jobs.json 保存新种子和前缀，r/raw 是续写，actions 为策略决定。review_key 在各自 private 内，须与 reports/blind 隔离。
- 指标表中 marker、valid、correct 为计数，分母见 denominator。rank 为条件排序一致率，net1000 为每千净纠错，lo95、hi95 为相应区间端点。每批原始风险、控制和估计支持以对应 JSON 为准。boot 五元组按母题数、行数、估计、下界、上界排列，ci 四元组按估计、下界、上界、无支持重抽比例排列。
- 计时见 timing.json 和 ../runs/times.jsonl。最后一份记录未覆盖起始开发与进程拉起全部开销，不能将计时直接解释为电表或计费时长。已记录阶段合计约 9.08 小时，另有 3,900 秒早期开发及预留，共同硬上限 12 小时。执行到预算检查点会保留已落盘批次。

## 恢复机制

当前没有缺批。只有中断时才使用如下原命令，不需要重新冻结、重抽数据、重新训练或删除目录。程序按计划哈希检查并跳过完整批次，执行前先检查 runs/times.jsonl 及 GPU 在用进程。相同环境、批次形状、种子和 BF16 内核是重放的一部分，不保证换驱动或硬件后逐 token 相同。

```powershell
$env:R4MODEL='1.7'
& $py -B -u src/campaign.py confirm/generate extra/generate ledger/generate
& $py -B -u src/zrun.py
& $py -B -u src/campaign.py greedyBridge/generate nativeDev/generate confirm/offline confirm/rewind ledger/rewind
& $py -B -u src/update.py generate rewind
& $py -B -u src/retention.py
& $py -B -u src/campaign.py nativeConfirm/generate
$env:R4MODEL='ds'
& $py -B -u src/campaign.py dsDev/generate dsDev/offline dsDev/rewind
& $py -B -u src/boxed/experiment.py boxDev 516 12 4 0 generate offline
& $py -B -u src/campaign.py dsConfirm/generate dsConfirm/offline dsConfirm/rewind
& $py -B -u src/boxed/experiment.py boxConfirm 528 48 12 6 generate offline rewind
$env:R4MODEL='1.7'
& $py -B -u src/native_shortcut.py run
```

入口使用现有本地模型、已有冻结的模型文件和派生数据，不能从未知来源加载序列化监督模型。保留池不用于追加当前确认，其他研究目录不需要写入。
