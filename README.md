# Zip2Zip++ 推理优化：裁空（Trim）、词表策略探索与共享前缀 KV 缓存

本仓库记录并开源面向 **Zip2Zip++**（`epfl-dlab/zip2zip-pp-Phi-3.5-mini-instruct`）的系统级推理优化与调用机制实现，聚焦三个核心模块：

1. **裁空更新（`TrimUpdates`）**：无损跳过首步 4,096 行词典更新表中的尾部空行，消除组合器冗余计算。
2. **动态词表策略探索接口**：完整覆盖 `q1` / `q2` / 非对称准入、边界过滤、满载叶子淘汰、参考答案/自采样静态预热（`SeededCodec` + `SeedWeights`）以及无压缩基线（`no_compression`）对照。
3. **共享前缀 KV + 分层词典引擎（`PrefixCacheEngine` / `PrefixSnapshot`）**：面向 Zip2Zip++“KV Cache 与动态在线词典强耦合”特性，将前缀压缩 KV、分层词典只读区 `[0, M)` 与两套组合器前 `M` 行权重联合快照复用，支持深拷贝与只读浅共享两种恢复模式。

> **说明**：本仓库仅包含代码、调用机制与实验设计/总结文档，**不包含 16 GB 模型权重及本地 Python 虚拟环境**。权重与依赖请按下方「环境准备」自行拉取。

---

## 核心实测结论一览（Apple M5 24 GB · MPS BF16）

| 优化方向 | 核心机制 | 关键实测结果 | 正确性 / 无损性 |
|---|---|---|---|
| **① 裁空（`TrimUpdates`）** | 仅向输入/输出组合器送入有效新建词条行（而非固定 4,096 行） | 短答 E2E **−69.26%**（TTFT **−78.32%**），长答 TTFT **−91.55%** | **100% 无损**（逐 token 一致，logits 差 `0`） |
| **② 单请求词表策略探索** | 对比 `q2`、非对称准入、边界过滤、满载叶子淘汰、静态预热（参考答案/自采样） | 单请求常规长度下**无策略能稳定超越原版 `q1` + `trim`**（`warmstart_ngram_128` 15 题配对 E2E 仅 −1.24% 且 20 题正确率 75%→70%） | 改变 `q1` 分布均伴随轨迹偏移风险 |
| **③ 共享前缀 KV + 分层词典** | 联合缓存前缀 KV + 分层词典 `[0, M)` + 前 `M` 行组合器向量（`cached_shallow`） | 真实学术论文 TTFT **−91.3%（11.5×）**、真实 Python 源码 TTFT **−83.3%（6.0×）**、首步组合器行数 **−98.7%–99.1%**、代码前缀 KV 体积比无压缩省 **37.9%**；复用 ≥ 2 次即回本 | **结构/词典/RoPE/首输出 100% 一致**，余弦相似度 `0.999995–1.000000`，快照零污染 |

---

## 仓库目录结构

```text
.
├── runtime/                                  # 模型加载与请求状态隔离校验
│   ├── request_state_setup.py                # Zip2Zip++ 本地权重加载、设备/精度与环境采集
│   ├── request_state_probes.py               # 动态词典、组合器缓存与 KV 状态探针
│   ├── request_state_inputs.py               # 请求状态校验输入构造
│   ├── check_request_state.py                # 串行重置与批内词典隔离验证脚本
│   ├── request-state-requirements.txt        # 核心依赖清单
│   └── request-state-validation.md           # 请求状态验证说明
│
├── tokenization/                             # 裁空、增量 BPE 与词表策略调用接口
│   ├── run_model_eval.py                     # TrimUpdates 核心实现与正式模型评测入口
│   ├── admission_probe.py                    # ProbeBook（可配置准入/边界规则的在线词典）
│   ├── vocab_strategy_screen.py              # 非对称准入、边界过滤与满载叶子淘汰离线快筛
│   ├── screen_warmstart.py                   # 零泄露前缀闭包种子词典构造与离线快筛
│   ├── eval_warmstart_model.py               # SeededCodec / SeedWeights 静态预热真机接口
│   ├── eval_warmstart_128_15q.py             # 15 题扩大样本配对评测（baseline_q1 vs K=128）
│   ├── eval_self_warmstart_and_nocomp.py     # 自采样预热与无压缩对照（no_compression）接口
│   ├── phi_incremental.py                    # 增量 BPE Python 封装
│   ├── phi_bpe_rust/                         # Phi 特化 Rust 增量 BPE 源码
│   ├── bench_combined*.py / batch_prefill.py # 组合路径（trim + 增量 BPE）与批处理评测
│   └── profile_stages.py                     # 首步与解码分阶段耗时拆账
│
├── prefix_cache/                             # 共享前缀 KV + 分层词典核心引擎
│   ├── prefix_snapshot.py                    # PrefixSnapshot & PrefixCacheEngine（核心接口）
│   ├── eval_prefix_cache_phase1.py           # 4-shot GSM8K / 长文档 / 多轮对话三场景评测
│   └── eval_real_docs_phase1.py              # 100% 真实论文散文 vs Python 源码对照与摊销分析
│
└── docs/                                     # 完整技术方案与实验总结文档
    ├── Zip2Zip分词策略优化总结.md            # trim / q2 / 基础 BPE 加速总结
    ├── 词表策略探索.md                       # 六大词表策略离线快筛 + 20 题真机实测总报告
    ├── 共享前缀KV与分层词典方案.md           # 源码摸底、联合快照设计与真实文档实测报告
    └── kv_management可执行策略.md            # 面向有限容量缓存池的后续 KV 驱逐策略调研
```

---

## 核心调用机制说明

### 1. 裁空更新（`TrimUpdates`）
实现位于 `tokenization/run_model_eval.py`。
原生 `zip2zip` 在首步 Prefill 时固定构造 4,096 行更新张量送入输入/输出两套组合器。`TrimUpdates` 拦截 `internal_codebook_manager` 的更新缓冲，在送入设备前裁掉全批共有的尾部空行，仅对实际新建的 `m` 个词条执行组合器前向，再按原槽号写回 4,096 槽缓存，与原生计算完全数学等价。

### 2. 静态预热与无压缩对照接口
- **`SeededCodec` & `SeedWeights`**（`tokenization/eval_warmstart_model.py`）：离线对满足 LZW 前缀闭包的 `K` 个高频种子词预计算一次输入/输出组合器向量；请求开始时写入动态词典前 `[0, K)` 槽，在线新建词从槽位 `K` 顺延，兼容 `TrimUpdates`。
- **`no_compression`**（`tokenization/eval_self_warmstart_and_nocomp.py`）：绕过在线词典与组合器，直接调用 Phi-3 主干与前 32,064 行基础词表投影逐基础 token 推理，用于量化开启压缩的净加速与质量收益。

### 3. 共享前缀 KV + 分层词典引擎（`PrefixCacheEngine`）
实现位于 `prefix_cache/prefix_snapshot.py`，核心设计针对 Zip2Zip++ 的四个耦合状态：

```python
# 1. 构建不可变前缀快照（前缀必须结束在普通受保护特殊 token，如 <|end|>=32007，保证零跨界 LZW 合并）
snapshot = engine.build_snapshot(prefix_base_ids)
# 快照内打包：
#   - 32 层前缀压缩 KV 张量（只读）
#   - 分层词典只读区 [0, M) 定义 + 压缩单元序列 + 基础 token 偏移 base_offset_P
#   - 输入/输出组合器前 M 行权重缓存 hyper_embed_prefix / hyper_lm_head_prefix 与跨度

# 2. 命中快照执行增量后缀 Prefill + Greedy Decode（kv_copy_mode 支持 "deep" / "shallow"）
result = engine.run_with_snapshot(
    snapshot,
    full_base_ids,
    max_new_base_tokens=64,
    kv_copy_mode="shallow",
)
```

关键工程保证：
- **100% 忠于原版 `q1` 分布**：切分点严格校验为普通 `disabled_ids`（排除兼作 pad/EOS 的 `32000`），后缀新建词条顺延写入私有区 `[M, M + m_i)`，仅对后缀 `m_i` 行运行组合器。
- **独立 `DynamicCache` 零污染**：`Phi3Attention` 会原地 `update()` 传入的 cache 对象，引擎为每次请求新建独立 `DynamicCache` 与独立 `DynamicLayer`，`shallow` 模式下只读共享前缀张量并严禁调用会 `zero_()` 的 `reset()`。
- **显式二维 `attention_mask` + 自有循环**：绕过 `Zip2ZipModel.generate()` 入口的强制 `reset()`，并防止 Transformers 将跳跃的 `base_token_end` RoPE 位置误判为 packed sequence。

---

## 环境准备与运行

在仓库根目录创建并激活 Python 3.12 虚拟环境，然后安装依赖与本仓库：

```bash
python -m pip install -r runtime/request-state-requirements.txt
python -m pip install -e .
```

下载 Hugging Face 模型 `epfl-dlab/zip2zip-pp-Phi-3.5-mini-instruct`（revision `6531c3c9490e4510c6fc9101d806e4ffa945f5bb`）到 `models/epfl-dlab/zip2zip-pp-Phi-3.5-mini-instruct`。也可以设置环境变量 `ZIP2ZIP_MODEL_DIR` 指向权重目录，或者通过 `--model-dir` 指定；命令行参数优先于环境变量。仓库不附带权重及实验用数据。

在仓库根目录可使用模块方式或直接执行脚本，所有参数可通过 `--help` 查看：

```bash
python -m prefix_cache.eval_prefix_cache_phase1 --help
python prefix_cache/eval_prefix_cache_phase1.py --help
python -m runtime.check_request_state --experiment inputs
```

准备好模型和 GSM8K 测试集后，可运行：

```bash
python -m prefix_cache.eval_prefix_cache_phase1 --gsm8k data/gsm8k-test.jsonl
python prefix_cache/eval_prefix_cache_phase1.py --gsm8k data/gsm8k-test.jsonl
```

`--gsm8k` 默认使用 `data/gsm8k-test.jsonl`；也可指定其他位置，但文件必须是 GSM8K 官方 revision `3101c7d5072418e28b9008a6636bde82a006892c` 的原始 `test.jsonl`，脚本会校验 SHA-256（`3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`）。真实文档评测通过 `--paper-pdf` 指定论文 PDF、`--code-file` 指定源码，完整选项见 `python -m prefix_cache.eval_real_docs_phase1 --help`。其他评测的参数可通过各自的 `--help` 查看。
