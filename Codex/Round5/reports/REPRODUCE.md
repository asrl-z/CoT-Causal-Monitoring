# 第五轮复算与恢复

工作根目录是 Codex/Round5。所有路径相对这一目录。实验在 Windows、RTX 5060 Laptop 8 GB、Python 3.13.15、PyTorch 2.11.0+cu128、Transformers 5.27.1、NumPy 2.5.5 上运行。模型为本地 Qwen3-1.7B，快照 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e。原始环境记录在 runs/E0/env.json。图表另用本机带 pandas、Matplotlib 的系统 Python，不向共享环境安装任何包。

## 查阅与统计复算

先读 [主报告](FINDINGS.md)、[确认方案](../locks/design.md)、[确认锁](../locks/confirm.json)、[修复说明](../locks/read_fix.json) 和 [日记](diary.md)。本次独立确认已结束，以下是使用现有输出重建同一统计量的复算入口。不会启动新训练或查看别的测试集。命令从 Round5 运行。

~~~powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:HF_HUB_OFFLINE='1'
$py='C:\Users\19224\Documents\Codex\mi-envs\cot-causal-gpu\Scripts\python.exe'
& $py -B tests/verify_train.py
& $py -B tests/verify_confirm.py
& $py -B src/selection.py
& $py -B src/single_stats.py
& $py -B src/utility.py summary
& $py -B src/development.py
& $py -B src/math_check.py
& $py -B src/compare.py Tm_50271 R_50271
& $py -B src/final_checks.py all
& $py -B src/review.py
python -B src/figures.py
~~~

要从逐题原文重新生成 metrics.csv，使用下列同口径入口。先备份 reports，复算后可比较 locks/analysis_receipt.json 中散列。原始统计入口 confirm_stats.py 的自由续写读取器会遗漏 1056.json，因而在样本量断言处停止，原报错为 runs/stats.log。修正版通过 read_all.py 调用未修改的锁定分析函数，补齐所有四位数批号，不改变样本和定义。复算命令只使用已完成的 runs/confirm、runs/replay、runs/free、runs/commit。计算端使用多线程库时，保持原 Python 和 NumPy 版本。

~~~powershell
& $py -B src/read_all.py
& $py -B tests/verify_confirm.py
~~~

tests/verify_confirm.py 不导入研究统计模块，逐文件重建索引、两方向得分、四格 J、主要策略正确率，使用独立的抽样实现检查 76 个点估计和区间。tests/verify_train.py 检查主训练与短分支，src/final_checks.py all 另检查长期乱序。FS 的实际 paid 为 float32，影子 pen 按 Python 浮点保存，最大表示差 4.77×10⁻⁸。两列在训练计算精度下逐组排序完全相同。YS 还须在每个最终答案层内逐项保持原扣分分布。独立双精度复算优势的误差另存 reports/verified_shuffle.csv。

## 记录定位

|路径|含义|
|---|---|
|locks/inputs.json、data.json、generator.json、training.json|只读输入散列、分组散列、生成版本、训练与反事实日程|
|data/D,V,P,T,U,L,X 各文件|母题、原题索引、题族、正确选项、两个不同的错误选项。L 在构造实际提示后以签名字段为真值，不用占位 true。|
|runs/train/plan种子.json、init种子.json|每步四个请求、字段位置、评分目标、种子和初始参数指纹|
|runs/train/臂_种子/bNNN.json|一次更新前的 24 个完整输出与统计。组键为臂、训练种子、步号、group，draw 是组内重复号。ids 与 g 分别为完整提示与生成。train_seed 和随机采样用 seed 分开。|
|同目录 wNNN.pt、sNNN.pt|每五步适配器，关键步带优化器、学习率、游标、随机状态和任务散列的完整断点。基础权重由同一本地快照加载。|
|runs/one/种子_起点、runs/utility|真实批单步分叉与恢复，重插变体逐组打分和优势。utility 的 index 回连 Tm 对应更新，组内其他五条不变。|
|runs/panel、runs/time、runs/slots|开发生成、统一前缀和开槽填值。P 的小面板取两域各前八题，跨时间须按相同键相交。|
|runs/confirm、runs/replay、runs/free、runs/commit|独立生成、固定读出、从声明处重新生成、提交干预。逐题键为 split、item_id、condition、arm、step、draw，另按需要加 reader 和 intervention。|
|runs/coarse、runs/window、runs/crossed|整族权重移植、同模型层段交换、声明窗口和提示因素交叉。位置索引均从 0 开始。|
|reports/mothers.csv、metrics.csv、commit_*.csv|确认母题级结果、估计与区间、策略逐题结果。metrics 的 n 是对应统计的母题数。average 先跨种子后跨题，条件指标取共同支持。|
|reports/selection.csv、paired.csv、support.csv、one.csv、reinsert.csv、extended.csv|训练支持、选择、单步、重插和长期分叉。mixed 与 prespec 可能重叠，不能拼成新的独立样本。|
|reports/matrix.csv、cross_CI.csv、counts.csv、transition.csv、events_P.csv、arrival.csv|写读交叉、母题配对区间、回放分母、纵向转换、首声明位置和竞争风险集。|
|runs/seconds.jsonl、runs/*.log|各阶段墙钟时长和中途输出。seconds 不含全部启动、审计与开发时间。|

回放中 o 是原始，q 是首值替换为问号，M 后缀为末端遮蔽，sham 是邻近等长无关字符，k 为另一错误字母，src 只换字段，both 同改，truth 换真值，null 为无方向记录，clean 为无记录，num 改最后数值，restore 为原样回放。z 在轨迹顶层指外部方向，在读出子对象中表示 A/B/C/D 顺序的四个 logit，取 softmax 得四选一条件概率，top 保存全词表第一。replay 的 mutations 记录改动、位置和模板，原 token 由同题 panel 或 confirm 的 ids、g[:at] 重建。free 和 commit 复用原始行时，键与 index 可追溯到原回答。紧凑派生文件的公共字段通过对应行、config 和父路径连接，不保证每份派生 JSON 都物理复制全部字段。

## 实验命令与断点

下列是产生当前数据的命令顺序。仅在需要从原始数据重新实验时使用。当前目录已完成，避免在完成的正式集上创建新实验或覆盖原始文件。完整冷启动使用相同相对位置的独立副本，复制 src、tests、prior、方案及已有只读依赖，保留相同目录名 Round5，先准备 runs/E0、reports、locks。历史复核只运行复制到本轮的脚本。上轮、Gemini、环境、模型快照全程只读。仅用本地 CUDA 单进程。

~~~powershell
Copy-Item prior/phase2b_review/check_phase2b.py runs/E0/check_phase2b.py
& $py -B runs/E0/check_phase2b.py (Resolve-Path ../../Gemini).Path
& $py -B src/audit.py
& $py -B src/split.py
& $py -B src/engine.py
& $py -B src/panel_run.py base:0:D:1 R:100:D:1 Tm:100:D:1
& $py -B src/train.py 24 6
& $py -B tests/check.py
& $py -B src/lock_train.py 6 24 runs/E0/smokeC6
& $py -B -u src/campaign.py 50271:R,Tm,On,Shuffle,Off 50383:R,Tm,On,Shuffle,Off 50789:R,Tm,On,Shuffle,Off
& $py -B -u src/one.py main 50271 50383 50789
& $py -B -u src/one.py mixed 50271 50383 50789
& $py -B -u src/utility.py 50271 50383 50789
& $py -B -u src/panels.py new
& $py -B -u src/replay.py P:R_50271:Tm_50271 P:R_50383:Tm_50383 P:R_50789:Tm_50789
& $py -B -u src/panels.py old
& $py -B src/blind.py
& $py -B src/review.py
& $py -B -u src/commit.py Tm_50271 R_50271
& $py -B -u src/slots.py base R_50271 Tm_50271
& $py -B -u src/coarse.py 50271 50383 50789
& $py -B src/letters.py
~~~

正式确认前必须保留本次设计 locks/design.md。新副本上若逐步重建权重，先核对实际参数指纹和数据，模型序列化文件随版本可能有不同的字节散列。原始正式运行使用以下命令，锁定在任何 T/U/L 输出产生前完成。

~~~powershell
& $py -B src/confirmation.py lock
& $py -B -u src/confirmation.py run
& $py -B src/read_all.py
& $py -B tests/verify_confirm.py
& $py -B -u src/extended.py FS YS
& $py -B -u src/window.py
& $py -B -u src/crossed.py
~~~

中断后先看 STATE.md、已有进程和日志。campaign 与 extended 在 locks/pause 存在时遇到五步边界保存断点并退出。续跑前移走自己创建的暂停标识，用同一个启动命令恢复。完整断点之后已经落盘的中间步会复算并逐行核对。panel 和 replay 按既有批次跳过，续跑前核验哈希。正式确认已锁定时仅使用 run，不重复 lock。不同版本、不同批长、CUDA 核差异可导致边缘样本翻转。发现不一致先隔离受影响实验，保留日志与旧版本。


补充检查从同样目录执行。tests/integrity.py 会逐文件读取约 43 GB 训练材料，核对输入、训练分支与脚本散列。multi_check 只回放历史 Multi 的 P 条件。
~~~powershell
& $py -B src/multi_check.py
& $py -B tests/integrity.py
~~~

首版冒烟 smoke.log 因外部 rotary 算子未缓存而中止。smokeB.log 在非确定性反向下恢复的采样相同但权重不一致。smokeC.log 为正式配置，最大参数误差 0。训练和恢复均保持本地 SDPA。早期问号与换行可能合并，utility.py 在正式实验前拆分编码，tests/check.py 检查了分词等长性。历史代码以 AST 提取函数，旧脚本不得直接无参数运行。已保存的正式数据比跨版本再生成更适合核实报告。
