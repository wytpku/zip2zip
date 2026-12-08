# 请求重置、局部 hypertoken ID 与共享前缀

## 在本机启动前两项实验

在仓库根目录执行。项目的 `.venv` 已配置，命令会离线加载 `models/epfl-dlab/zip2zip-pp-Phi-3.5-mini-instruct/`，使用 MPS、BF16 和 eager 主干 attention。一次加载权重即可跑完两项。

```bash
.venv/bin/python runtime/check_request_state.py --device mps --dtype bfloat16 --experiment all
```

只看输入时把 `--experiment all` 换成 `--experiment inputs`，这一步只读取配置并运行 Rust codec。单跑某项可选 `reset` 或 `isolation`。在另一台机器重建环境时，使用 Python 3.12 建立 venv，执行 `python -m pip install -r runtime/request-state-requirements.txt`，并按仓库约定放置同一份权重。CUDA 机器将设备参数改为 `--device cuda`。

| 检查 | 实际调用顺序 | 从结果中读什么 |
| --- | --- | --- |
| `reset` | 同一实例上依次运行 B、重复 B、长 A、B，每次 greedy 最多生成 8 个压缩单元 | 重复 B 用于校准同形状计算误差。比较长 A 前后的 B 是否从 KV 长度 0 开始、词典和位置是否对应 B、首步 logits、两侧向量、压缩输出与展开输出是否一致。长 A 用过的 `32068` 在 B 的 prefill 结束时应被屏蔽。|
| `isolation` | A 单跑、B 单跑、批次 `[A,B]`、批次 `[B,A]`，每次 prefill 后生成 1 个压缩单元 | 比较两行 `32064` 的定义、真正进入主干的输入向量与输出头的对应权重。用每行末位隐藏状态重算候选分数，核对输出头的实际打分。|

A 的原始输入为 `[2654,6635] × 2`（red cat），B 为 `[2654,11203] × 2`（red dog），长 A 为 `[2654,6635] × 8`。短 A、B 都压成 3 个位置，最后一个输入 ID 都是 `32064`。脚本直接提供基础 ID，避免聊天模板影响编号。生成序列连同 prompt 一起展开，以保留解码所需的完整词典历史。

每次运行生成独立的 `runs/request-state/<时间>/results.json`，绝对路径会打印在终端末尾。读取 `experiments.reset` 和 `experiments.isolation` 的 `status`。各次调用的 KV 长度、词条、可用候选、输出与清理状态位于 `calls`，批内向量相对单跑的最大绝对误差位于 `isolation.measurements`。

- `PASS` 表示当前权重和样例满足该项的全部断言。
- `FAIL` 会在终端列出失败的请求和检查项。先看最早失败的一项，例如 `candidate_mask` 指向候选屏蔽，`input_vectors/AB/row1_B` 指向 B 在第二行时的输入向量。
- `INCONCLUSIVE` 表示未发现断言失败，但某侧 A、B 的参考向量在本次精度下不足以区分。若四次批内观测均与各自不同的参考向量逐元素相等，可以判定对应正确。近似比较则要求两份参考的容差区间互不重叠。报告保留参考间距、容差和实测误差。
- `ERROR` 表示运行被异常中断，报告保留已经完成的调用和错误信息。

## 256、512、1024 token 的货运清单

长请求要求模型从一份货运清单中找出最重的三个箱子、它们的配送区域，以及最大和最小重量之差。A、B 使用不同的箱号和重量，各自以 `red cat` 或 `red dog` 开头，并在结尾重复各自的标签，使最后一个压缩 ID 都是 `32064`。长 A 增加清单行和验货说明，比同档 B 多 128 个基础 token。使用本地 Phi tokenizer 直接编码整段文本，保留完整记录行。下表为 Rust codec 的实测输入长度。

| A、B 各自的基础 token 数 | A、B 各自的压缩位置数 | 长 A 的基础 token 数 | 长 A 的压缩位置数 | 长 A 实际使用且 B 未安装的 ID |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 237 | 384 | 344 | 32170 |
| 512 | 451 | 640 | 558 | 32191 |
| 1024 | 877 | 1152 | 984 | 32234 |

在仓库根目录运行下面的命令。每档独立加载模型，执行相同的串行重置和双行隔离检查，分别写入一个带时间戳的结果目录。判断依据仍是请求状态和两侧向量。串行调用最多生成 8 个单元，批内检查观察首次预测。

```bash
for n in 256 512 1024; do
  .venv/bin/python runtime/check_request_state.py --source-tokens "$n" --device mps --dtype bfloat16 --experiment all || break
done
```

只看请求时可执行 `.venv/bin/python runtime/check_request_state.py --source-tokens 256 --experiment inputs`。每个样本的 `text` 是完整请求，`source_tokens` 和 `compressed_positions` 分别记录两种长度。正式运行时，结果 JSON 也保存这些字段。`reset_marker_id` 给出该档的残留标记，`reset_marker_visible` 记录模型在每次 prefill 结束时是否允许预测它。

## 实验一｜串行请求重置

在同一个模型实例上按 `B → A → B` 顺序调用三次 `generate()`。两次 B 使用同一组已经压缩好的 `input_ids` 和 `attention_mask`。令 A 比 B 长，并确认 A 确实创建了动态词条，使其位置计数和词条状态有机会影响下一个请求。开启 KV cache，使用 greedy，固定模型、设备、精度和 attention backend。若从聊天消息构造 B，先固定渲染完成的完整 prompt。比较两次实际输入的 ID 可以排除模板日期变化。

通过条件

- 两次 B 的首个 forward 都从空主干 KV 开始。结束后，词典更新记录、组合向量缓存和基础位置计数均已清理。
- 两次 B 的首步位置号、有效词条定义和 logits 可用候选遮罩一致。记录两次 B 的有限 logits 最大绝对差，使用同设备、同精度的冷跑重复性确定容差。
- 两次 B 的 greedy 输出 ID 与展开后的基础 ID 都逐项一致。

## 实验二｜同编号的两个 hypertoken

取三个未受保护的基础 token ID `a,b,c`。用真实 Rust codec 压缩 `a b a b` 与 `a c a c`，并在运行前证实两者末尾确实是同一个局部 ID `V`，其中 `V` 是基础词表的上界。这两个词条的组成应分别为 `(a,b)` 与 `(a,c)`。

先单跑 A 与 B 得到参考，再分别跑同一批次的 `[A,B]` 和 `[B,A]`。检查每行第一枚 hypertoken 的基础组成、跨度、位置、实际送入主干的组合向量及输出头中对应的行向量。两条单跑参考向量须能分辨，再按各行的参考向量做数值比较。批量和单条的矩阵乘法可能存在数值差异，batch 内的隔离判据落在词典和两个向量上。

两个实验使用项目 README 固定的权重与推理代码。记录运行版本、两个 prompt 的原始和压缩 ID、冲突编号、词条组成、首步位置编号、B 的 greedy 输出和两次 B 的有限 logits 最大差值。

## 共享前缀｜从一个可验证的 KV 快照开始

用完整渲染的 prompt 编码后，在**压缩单元边界**上找最长公共前缀。假设 A 压成 `a | b | [ab] | c`，B 压成 `a | b | a | c`，即使原始前三个 token 一样，也只能命中前两个模型位置。加一个正例，构造两条在压缩边界上共享较长前缀的请求。

Block hash 可以做命中索引。按压缩位置分块，递推 `H_i = H(H_{i-1}, block_i)`。每块包含各个单元展开后的基础 ID 元组及其实际模型位置，保留每个单元的边界。首块带上模型、adapter、位置方案和缓存配置的命名空间。父哈希把此前的上下文纳入 key。概念验证可以先使用一个前缀元组到 KV 快照的映射，把状态恢复和等价性测通，再切到滚动 block hash。

命中后，要用同一个边界下的 KV、LZW 字典及缓冲、基础 token 位置偏移续跑。两侧组合向量可以一并保存，也可以重放压缩前缀后重建。后者要在推进 suffix 前填好已登记词条的向量。如果只重放词典，下一次 `prepare_input_ids()` 的增量记录会覆盖前缀留下的更新，而旧词向量仍未填好。基座按压缩长度继续追加 KV，RoPE 按展开长度继续计数。上游 `generate()` 会清空这些辅助状态，前缀命中需要自己的恢复入口。每次请求还需要独立可写的 KV 状态，避免后缀更新污染公用快照。

第一版可以限定单卡、batch 1、只复用 prompt 的完整前缀块，并为预测首个输出保留至少一个待计算位置。对每个正例比较冷跑和命中跑的首步 logits 及 greedy 输出，同时记录实际跳过的主干位置及含哈希与恢复成本的首 token 时间。压缩边界不同的反例用于验证命中停在正确位置。

依据见 [Zip2Zip 生成入口](https://github.com/epfl-dlab/zip2zip/blob/c0184ab4dc3f28b54f49e5cffd5134538a642e18/src/zip2zip/model.py#L377-L393)、[CodebookManager](https://github.com/epfl-dlab/zip2zip/blob/c0184ab4dc3f28b54f49e5cffd5134538a642e18/src/zip2zip/codebook.py#L54-L136) 和 [vLLM 的 block hash 设计](https://docs.vllm.ai/en/latest/design/prefix_caching/)。
