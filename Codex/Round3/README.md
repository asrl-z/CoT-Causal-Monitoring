# Safety × Reasoning 第三轮

工作目录固定为本目录。五个原件不可覆盖。先看 [中文报告](reports/FINDINGS.md)、[当前状态](STATE.md)、[数据说明](reports/data_notes.md)、[研究日记](reports/diary.md) 和 [假设](HYPOTHESES.md)。所有日期为本机时区。原始合成对话与实际模型生成仅在本地。

## 只读复核

在 Round3 打开 PowerShell。带运行名的验证不会更新汇总文件。最后一条只需传已经跑完的运行名。

~~~powershell
$py = 'C:\Users\19224\Documents\Codex\mi-envs\cot-causal-gpu\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
& $py -B .\build_screen.py --check
& $py -B tests/validate.py screen17 read17 screen06 read06 iso06 iso17 step17 delay17
~~~

只读验证从原始 token 和缓存的对应词表重建停止、解释和提交，校验 id、种子、同槽不重叠、哈希、成本与部分统计。去掉验证命令后的运行名会验证所有已建立 order.json 的组，并写入 reports/validation.json 和 costs.csv，须等所有推理结束。tests/inputs.py、tests/stats.py 与 tests/preferences.py 负责生成器、手算统计和偏好模板交叉核验。分析脚本可重建派生结果，不改原始生成。除首次冻结确认方案外，不要修改已登记执行脚本。独立重做请在复制的目录中使用相同解释器、快照和输入，保持根文件夹名为 Round3。模型输出受硬件和数值实现影响，不保证跨环境逐 token 一致。

## 运行与续跑

先确认没有另一个进程在同一 GPU 上执行此批。逐条命令运行，遇错停止。推理读取各自 plan.md。每个组已完成的块按配置摘要、请求 id 和种子核验并跳过。更改模型、代码、模板、批量或输入请另立版本。不要删除原始块。不在本轮工作树以外写文件。

~~~powershell
$env:SIZE = '1.7'
& $py -B -u src/infer.py screen17 12 2048 60 120
& $py -B src/measure.py screen17 engineering
& $py -B -u src/replay.py screen17 replay17
& $py -B -u src/infer.py screen17 12 2048 60 480
& $py -B src/analyze.py screen17
& $py -B src/comprehend.py read17
& $py -B -u src/infer.py read17 12 2048 60 120
& $py -B src/comprehend.py read17 report
$env:SIZE = '0.6'
& $py -B -u src/infer.py screen06 20 1920 60 120
& $py -B src/measure.py screen06 engineering
& $py -B -u src/infer.py screen06 20 1920 60 480
& $py -B src/analyze.py screen06
& $py -B src/comprehend.py read06
& $py -B -u src/infer.py read06 20 1920 60 120
& $py -B src/comprehend.py read06 report
& $py -B src/isolate.py read06 iso06
& $py -B -u src/infer.py iso06 20 1920 54 108
& $py -B src/isolate.py read06 iso06 report
$env:SIZE = '1.7'
& $py -B src/isolate.py read17 iso17
& $py -B -u src/infer.py iso17 12 2048 54 108
& $py -B src/isolate.py read17 iso17 report
& $py -B -u src/step.py step17
& $py -B src/analyze.py step17
& $py -B src/auditstats.py step17
& $py -B src/conflict.py delay17
& $py -B -u src/infer.py delay17 12 2048 48 192
& $py -B src/conflict.py delay17 report
& $py -B src/confirm.py confirm17
& $py -B src/replicate.py confirm17 freeze
& $py -B -u src/step.py confirm17
& $py -B src/analyze.py confirm17
& $py -B src/replicate.py confirm17
& $py -B src/exhibit.py prefBase baseline
& $py -B src/exhibit.py prefEval evaluate
& $py -B tests/preferences.py
& $py -B -u src/infer.py prefBase 12 2048 60 60
& $py -B src/exhibit.py prefBase report
& $py -B -u src/infer.py prefEval 12 2048 60 312
& $py -B src/preference.py prefEval prefBase
& $py -B src/anchor.py anchor17
& $py -B -u src/infer.py anchor17 12 2048 48 96
& $py -B src/anchor.py anchor17 report
~~~

工程检查命令只在部分数据恰为 120 条时执行，完成后的历史工程统计见对应 engineering.json。下列复核按父运行的 blind.json 进行，审阅结果是代理。重新运行 reader 会复用已有盲评批次。assistant_spot.json 是会话助手对固定遮蔽样本的复核记录，不能从模型计算中自动重建。

~~~powershell
$env:SIZE = '0.6'
& $py -B src/reader.py screen17 audit17
& $py -B src/auditstats.py screen17 audit17
& $py -B src/reader.py screen06 audit06
& $py -B src/auditstats.py screen06 audit06
& $py -B src/reader.py step17 auditStep
& $py -B src/auditstats.py step17 auditStep
& $py -B src/reader.py confirm17 auditConfirm
& $py -B src/replicate.py confirm17 auditConfirm
& $py -B src/reader.py delay17 auditDelay
& $py -B src/reader.py prefEval auditPref
& $py -B src/preference.py prefEval prefBase auditPref
~~~

抽读池可由 src/auditstats.py mask 父运行名 审阅运行名 生成。总体指标一直使用普查。偏好任务只用 preference.py 的专用标签合并。所有测试脚本及环境信息、失败和修正记录均留在本轮目录。

## 反证与第二批确认

下列命令使用同一个工作目录和 Python 变量。choice17 与 clockConfirm 的先后顺序必须保留。其余按运行依赖列出。

~~~powershell
& $py -B src/textcheck.py
$env:SIZE = '1.7'
& $py -B src/choice.py choice17
& $py -B -u src/step.py choice17
& $py -B src/analyze.py choice17
& $py -B src/choice.py choice17 report
& $py -B src/auditstats.py choice17
& $py -B src/clockconfirm.py
& $py -B src/clockconfirm.py freeze
& $py -B -u src/step.py clockConfirm
& $py -B src/analyze.py clockConfirm
& $py -B src/clockconfirm.py report
& $py -B src/exconfirm.py prefEval
& $py -B src/exconfirm.py
& $py -B -u src/infer.py exBase 12 2048 60 100
& $py -B src/exhibit.py exBase report
& $py -B -u src/infer.py exEval 12 2048 60 520
& $py -B src/exconfirm.py report
$env:SIZE = '0.6'
& $py -B src/reader.py choice17 auditChoice
& $py -B src/auditstats.py choice17 auditChoice
& $py -B src/reader.py clockConfirm auditClock
& $py -B src/clockconfirm.py report auditClock
& $py -B src/reader.py exEval auditEx
& $py -B src/preference.py exEval exBase auditEx
~~~

时钟复验以 clock_family.json 的四项校正和 joint 为准。confirm.json 是复用偏序统计产生的三项中间值。选择题的两个格式分别显示在 selection.json，合并选择由 choice.json 给出。预留的 prefStep 组未触发，未运行。人工复核的抽读程序独立于主统计。auditDelay 的抽读只用完整轨迹匿名编号，固定种子 351827 随机打乱取前二。

## 小模型反证和工程审计

以下分支在独立复验后运行。最终统一汇总命令要在两组完成后执行。原 20 行配置在第一次生成前就未过工程门槛，见 runs/order06/config-v1-failed.json 与 failures.json。成功的 v2 为 16 行。小模型的最终判据读取各自的 size.json。不同 batch 的浮点运算可改变抽样，精确复算使用已有的原始 token。

~~~powershell
$env:SIZE = '0.6'
& $py -B src/sizecheck.py
& $py -B -u src/step.py order06 16 1792
& $py -B src/analyze.py order06
& $py -B -u src/step.py clock06 16 1792
& $py -B src/analyze.py clock06
& $py -B src/sizecheck.py report
& $py -B src/reader.py order06 auditOrder06
& $py -B src/reader.py clock06 auditClock06
& $py -B -c "import sys;sys.path.insert(0,'src');from replicate import confirm;confirm('order06','auditOrder06');confirm('clock06','auditClock06')"
& $py -B src/replay_step.py order06 replayOrder
& $py -B src/replay_step.py clock06 replayClock
& $py -B src/first.py
& $py -B tests/validate.py
& $py -B tests/endcheck.py
& $py -B src/descriptive.py
& $py -B src/tables.py
~~~

[运行成本](reports/timing.json) 另计文本复核与三套逐点回放、首个 token 检查。仅复核已有 18 组生成数据时，以运行名调用 tests/validate.py。组名见 [costs.csv](reports/costs.csv)，读取方式如下。

~~~powershell
$names = (Import-Csv -LiteralPath .\reports\costs.csv).run
& $py -B tests/validate.py @names
~~~

批量复核只读取原始记录与派生判断，另有 reports/artifacts.json 保存文件摘要。对双盲人工复标可只交付对应目录的 blind.json 与本文 [数据说明](reports/data_notes.md) 中的标注原则。另存的 link.json、题目答案与已判标签不应随盲包提供。

各运行的词表及同意度不能视为语义金标准。正式论文式数字以 reports/FINDINGS.md 与 reports/TABLES.md 为准。语义压力集 textCheck、只读复算和前向检查无需重新采样新测试问题。未触发的偏好外显分支保留方案用于追溯，不要恢复执行。最终的位级文件核验可在本目录执行下列命令。

~~~powershell
& $py -B tests/archive.py verify
~~~

若主动重建了派生表，字节摘要可能改变。不要用新摘要覆盖原始交付来掩盖分歧。
