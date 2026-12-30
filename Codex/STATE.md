# CoT Causal Monitoring · 首轮复盘

本机工作根目录为 C:\Users\19224\OneDrive\Desktop\asrl\Scientific Research\MI\CoT Causal Monitoring\Codex。所有脚本均从此目录运行。独立解释器为 C:\Users\19224\Documents\Codex\mi-envs\cot-causal-gpu\Scripts\python.exe。设备为 RTX 5060 Laptop GPU，PyTorch 2.11.0+cu128，Transformers 5.27.1。Qwen3-0.6B 和 1.7B 的固定本地快照见 [复现说明](README.md)。

## 2026-12-26 09:38 +08 的交接点

最后成功的生成实验为 factors-0.6，独立核查 check_factors 和全量 audit 通过。没有在跑的本研究进程或托管任务。未调用付费算力。首轮复盘时累计 211,430 新 token，其后追加固定前向、组级行为和措辞反证。最终 55 组生成实验、10,488 条回答或续写、230,228 个实际新 token，见 [审计清单](reports/audit.json)。20 万生成 token 的初始检查点已超出 30,228，未设置新的持续训练预算。按批生成时间合计 1,363.96 秒，不含训练、加载、固定前向和原始数据分析。最新 GPU 检查为空闲。下一阶段宜先复核自然边界覆盖率并按实测长度重新限定规模。
最后一轮的 D 为只交换选中的四组时，改用一致供体相对不一致供体的受体目标选择增量。等长换“记录”为“档案”使 D 降低 22.9 pp，换“编号”为“代号”反而升高 10.4 pp。详见 [措辞对照](runs/factors-0.6/effects.json)。自然长推理、跨家族、训练形成和可部署监控尚未解决。

## 证据导航

- [研究报告和主表](reports/FINDINGS.md) 包含开发筛查、失败预测、一次独立确认和追加的因果实验。[原始记录](runs) 以每轮的 jobs、rows、config 和 manifest 为准。固定前向另有题级输出。所有原始基础权重保持不变。
- [假设版本](HYPOTHESES.md) 和 [实验日记](reports/diary.md) 记录早期格式失败、遮罩索引修复、训练失效、重复题替换和分词差异。03:04 到 08:48 的时间跳变原因未知，不能按墙钟差声称实际 GPU 耗时。
- E0 的数值和速度已检查。E1 发现空思考和指令敏感性。E2 同题反事实确认了一例正确数值到错误选项的写入和可修复性，在另一批模板题未普遍重现。E3 有早晚联合遮罩和反向恢复，没有识别主动补偿。E4 找到相同编号位置的键可跨字母改变接收者自身选择，部分定位到 0.6B 的共享键值组。E5 的开头触发器不及固定操作。E6 的低秩监督对照揭示四标签指标的失效，未研究真实监控反馈或原始训练历史。
- 在 0.6B 的条件续写上，48 题一次确认的交互 +45.8 pp，遮编号后少选目标 47.9 pp。给定了正确答案及编号。勿外推为自然 CoT 发生率。0.6B 四组为层/组 (17,4)、(22,4)、(17,0)、(19,2)，零起算，全部为筛选结果。代码场景的自由行为预测未达阈值。

## 数据边界

开发和训练题表为 data/tasks-*.json。确认种子 328801 已于本地 09:08:59 封存方案后使用一次，样本和结果都在 runs/confirmation-0.6。353712、370032 以及迁移 456101、463021 未启用，不许按已见确认结果调参。data/splits.json 是冻结时的原清单，不因使用而改写。使用 src/check_confirm.py 核对原始记录和哈希，已有结果只做 recount，不再 freeze。后续开发新题应写在各自运行目录。算术按 (a,b,op,m) 去重，合并 data/tasks-*.json 与 runs 下 confirmation-0.6、kvfree-0.6、crosskey-0.6、groupfree-0.6 的 items.json。逻辑已用 94181 的 00–15 及 20–39，16 与 00 持有人和映射重复。按持有人及两张事实表去重，不按题号判独立。

## 恢复入口

从工作根目录使用下列 PowerShell 命令。前两条脚本只核查现有证据。最后一条为尚未执行的 E1 开头干预分支，沿用 2300 开发题。它将只给思考起始标签和强制空思考后提交分别与此前 first、ok、dev 的轨迹比较。两种条件各 96 条，上限 512。先核查 GPU 空闲，参数与原配置相同才补缺失批次。

 ```powershell
$py='C:\Users\19224\Documents\Codex\mi-envs\cot-causal-gpu\Scripts\python.exe'
$env:PYTHONUTF8='1'
$env:SIZE='1.7'
& $py -B src/check_confirm.py
& $py -B src/check_groupfree.py
& $py -B src/opening.py blank close
```

预期产生 runs/blank-1.7 和 runs/close-1.7 的 jobs、rows、summary。blank 若仍接近 dev 的高目标偏差而 first 降低，单加起始标签的解释不足。close 若不再表现出偏差，应复核强制 FINAL 和分词。该测试只用旧开发题。将同一组键干预从人为编号转向自然写出的推理选项，是更重要的后续外推。应事先固定自然轨迹纳入规则，包含正确及错配案例，分别报告完整前缀移植和重新生成的证据。
