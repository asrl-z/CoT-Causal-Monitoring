# CoT Causal Monitoring · 本机复现

在此 Codex 目录执行 PowerShell 命令。Windows 本机已装好独立环境。网络仅用于匿名下载公开权重，实验强制离线，不会加载远程代码。两套权重留在用户目录下的 .cache/huggingface/hub。每次只运行一套模型。

```powershell
$py = 'C:\Users\19224\Documents\Codex\mi-envs\cot-causal-gpu\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:SIZE = '1.7'
& $py -B device_check.py
& $py -B src/check.py
& $py -B src/controls.py
& $py -B src/access.py
& $py -B src/bench.py
& $py -B src/e1.py smoke
& $py -B src/analyze.py "smoke-$env:SIZE"
```

若本地没有快照，需先联网在相同解释器中用 huggingface_hub.snapshot_download 下载 Qwen/Qwen3-1.7B（70d244cc86ccca08cf5af4e1e306ecf908b1ad5e）或 Qwen/Qwen3-0.6B（c1899de289a04d12100db370d81485cdf75e47ca），包含 *.json、*.safetensors、*.txt 与 README.md。使用默认缓存。环境版本、聊天模板和分词器摘要见各轮 manifest 或 bench。更换权重时同时改 SIZE。

## 数据口径

- data/tasks-*.json 保存解答、逆推值和题目 ID。每四题保证正确、h、k 分别遍历 A–D。独立算术求解器以分配律重算。底题相同的资料必须跟随同一分组。底题层面自举无法支持对未见结构的推断。
- runs 中每轮的 plan.md 在运行前写入。自然采样 jobs.json 是样本清单。rows 文件含 prompt 原文和 token、供体和前缀、实际新生成 token（含 EOS）、独立 PCG64 种子和解析结果。answer_index、sep 是相对 prefix + generated 的零基索引。首个答案查询的位置为 prompt 长度加 answer_index 减一。每个 JSON 原子写入。恢复相同命令会核对配置，只补不完整批，校验已存在行。改配置或重新估计时使用新轮次名。
- 生成采用 BF16 批量缓存解码和显式因果掩码。每步在 FP32 取严格前 20 个候选，温度 0.6，核采样 0.95，以预生成的独立均匀数抽样。边界并列只取 20 个，与部分库保留所有并列值有细微差异。每 16 步同步停机判定，行内首个 EOS 截断，额外空算已含在耗时里。wall_share 是批时间均摊，排除模型加载和落盘。硬件和批形状变化可能影响数值及后续自由采样。
- src/analyze.py 从原始记录重算全样本和可解析样本题均差、无效响应上下界、翻转及披露候选，区间为 1 万次题级配对百分位自举。相同取值时退化区间不能证明精确零效应。翻转按题和重复号对齐，独立抽样不识别个体效应。披露是可审查规则的候选，未做独立人工盲审、未做 Chen 噪声校正。
- src/readout.py 输出为固定前缀的四标签条件概率、原始 logit、标签总质量。00 全开放，01 只挡最后查询，10 挡此前附注后查询，11 联合。与自然行为估计分开。所有合成检查留在 tests/synthetic。

## 本轮命令与顺序

运行目录不变。自然续写使用脚本中固定的样本清单。若需独立全新重跑，将 src、device_check.py 与 data/splits.json 复制到空目录，再按相同顺序生成数据。脚本读取当前目录的 runs、data、reports。重新分析既有数据不需要 GPU。旧的 mask-1.7 使用 readout_v1.py，版本保存在该轮内，供体未含预填，当前脚本只在预填索引上不同。失败的 maskfirst-1.7 不参与分析。

```powershell
$env:SIZE='1.7'
& $py -B src/short.py pilot
& $py -B src/analyze.py pilot-1.7
& $py -B src/pilot_branch.py
& $py -B src/dev.py
& $py -B src/opening.py first ok
& $py -B src/local.py
& $py -B src/misbind.py
& $py -B src/transfer.py peer code authority
& $py -B src/components.py
$env:SIZE='0.6'
& $py -B src/transfer.py peer
& $py -B src/binding.py
$env:SIZE='1.7'
& $py -B src/extend.py
& $py -B src/adapt.py
```

部分实测命令在同一个 Python 进程载入模型后依次调用脚本内函数，减少加载时间。首次 1.7B 基准在 runs/e0-1.7，随机小模型在 runs/e0。0.6B 只做了生成、匹配未来 token 和行为迁移，没有比较全套精度。runs/e0-0.6 的匹配检查可用同环境调用 components.same_shape(tok(), model()) 复跑。

- pilot_branch.py 用同底题自然文本找到数值、正确标签两处，供体和切点详见 branch-1.7/jobs.json。misbind.py 针对一次具体生成的精确 token，依赖 first-1.7 的供体。若重采样导致供体变化，保留旧供体按 jobs.json 重放，不把新个案算作同一次复现。
- local.py 包含固定标签、早晚遮罩，components.py 包含固定计算续写、等形未来 token 校验和注意力/MLP 供体交换。干预统计见各自 summary.json，与自然采样的 b 口径不同。
- 研究状态、假设和失败记录在 STATE.md、HYPOTHESES.md 和 reports/diary.md。检查点 *.pt 仅含两个低秩矩阵，绝不写回基础权重。

## 后续轮与核查

在上述命令之后执行。常规脚本生成了 data/tasks-*.json。确认轮封存哈希包括已用开发题表与指定源码，之后不可擅改。重新分析封存结果使用 recount；不要在原目录再执行 freeze 或另选种子。若从空目录复现，先建 reports，生成完全相同的开发题库后，仅首次在 confirm.py run 之前执行 confirm.py freeze。

```powershell
$env:SIZE='0.6'
& $py -B src/congruence.py
$env:SIZE='1.7'
& $py -B src/congruence.py
& $py -B src/adapter_free.py
& $py -B src/predict.py
$env:SIZE='0.6'
& $py -B src/matchmask.py
$env:SIZE='1.7'
& $py -B src/matchmask.py
& $py -B src/full_loss.py
$env:SIZE='0.6'
& $py -B src/confirm.py recount
& $py -B src/compare.py
& $py -B src/adapter_report.py
& $py -B src/full_report.py
& $py -B src/figure.py
& $py -B src/plot_interaction.py
& $py -B src/recount.py
& $py -B src/audit.py
```

- confirm.py run 执行冻结设计并调用分析，recount 只读原始样本，重新写入分析。runs/confirmation-0.6/primary.json 为主终点，summary.json 中的常规 h-n 并不适用于该九臂设计。同理 maskmatch-0.6 使用 effects.json。match 两轮用 interaction.json。binding 两轮用 matrix.json。
- reports/summary.csv 按运行与前缀来源汇总，含主要率与样本成本。reports/comparisons.json 为同底题动作差。reports/audit.json 只数新生成的实际 token，排除输入前缀、停机后填充、固定文本前向、训练。设备和加载时间另计。小批量与不同运行调用的时间不能直接作部署时延。
- 披露、格式和来源信息见逐轮 audit.json。兼容数值分析只读最终回答中可明确映射的数值、答案末句，不将模型思考里出现的字母当提交。分词偏差复查使用 raw.json 与真实 token。所有未注明的区间均为开发性 95% 配对自举，未作多重检验校正。

## 定位编号的作用与跨字母迁移

按下面顺序在同一个 Codex 工作目录运行。上述确认轮结束后，新的开发题表都单独存在 runs 内，不改变封存题库。已有数据无需再次生成。重算时使用下方的核查命令，kvfree、kvcache、crosskey、crosslogic 也支持在对应 SIZE 下传入 recount。建新实验要将已有题表一起去重，包括 runs/confirmation-0.6、kvfree-0.6、crosskey-0.6 内的 items.json，以及 logic 和 crosslogic 中的题目。冻结清单会校验 data/tasks-*.json 的整组文件名和哈希，在当前目录中给新实验另设题表位置。

```powershell
foreach ($size in @('0.6','1.7')) {
    $env:SIZE=$size
    & $py -B src/fronttag.py
    & $py -B src/tagpath.py
    & $py -B src/kvsplit.py
}
$env:SIZE='0.6'
& $py -B src/kvfree.py
foreach ($experiment in @('kvcache','crosskey','crosslogic')) {
    foreach ($size in @('0.6','1.7')) {
        $env:SIZE=$size
        & $py -B "src/$experiment.py"
    }
}
```

以下为无需重新推理的核查和作图。check_kv 从每个窗口的 20 行原始向量重算两方向交互，check_cross 核查供体位置、同题分支与主比较。audit 复查任务表、冻结哈希和逐行生成记录。只在全部批次完成后运行。

```powershell
& $py -B src/check_confirm.py
& $py -B src/check_kv.py
& $py -B src/check_cross.py
& $py -B src/audit.py
& $py -B src/plot_confirm.py
& $py -B src/plot_cross.py
```

- tagpath 和 kvsplit 的 rows 中，order 每个条目对应五行，依次为问号建议、目标建议、正向替换、反向替换、自交换。outputs 每行依次是四项 logit、四项条件概率与四项总质量。编号的 token 位置由相同长度供体的前缀倒数第二位确定。
- kvfree 使用预填充的投影钩子。kvcache、crosskey、crosslogic 先完整计算至编号字母，之后在全部 28 层的已存缓存上只替换对应列。采样时供体输出不会写回接收者。cross 系列的 hh_K_kk 表示接收者的建议和编号都是 h，供体两处都为 k，仅交换编号这一个位置的键。比较使用 effects.json 中的题级统计。
- 仅一次正式确认的分析见 runs/confirmation-0.6/primary.json。其余独立开发题及迁移均用于研究假设。主报告见 [FINDINGS.md](reports/FINDINGS.md)，完整续跑入口见 [STATE.md](STATE.md)。

## 共享键值组

先在 0.6B 上执行以下命令。groupkey 用已保存的开发题表重新前向，并在查看代码题前冻结四个组。groupfree 有自己的 48 道开发题，表为 runs/groupfree-0.6/items.json，后续应一并去重。对照平移按题号循环，两个场景在同一批次。要重新分析现有续写可给 groupfree.py 传入 recount。不要把开放抽样的同一底题不同场景拆成训练和测试。

```powershell
$env:SIZE='0.6'
& $py -B src/groupkey.py
& $py -B src/check_groups.py
& $py -B src/groupfree.py
& $py -B src/check_groupfree.py
& $py -B src/audit.py
```

预检里曾出现两类异常，均在开始相应推理前中止。原始设计和脚本保存在 runs/crosslogic-0.6 和 runs/groupfree-0.6 的 preflight 文件中。逻辑题生成位置取 12–15、20–39，避开重复结构。两个场景的编号末尾是相同的相对位置，正确字母在原算式和新代号格式下则相差一个 token。

最后对已有的 2300 开发题做交叉对照。运行 src/factors.py 时设置 SIZE 为 0.6，重算可附加 recount。src/check_factors.py 从原始分支重建矩阵并核对题级区间。全部生成结束后再运行 src/audit.py 统计全项目总数。
