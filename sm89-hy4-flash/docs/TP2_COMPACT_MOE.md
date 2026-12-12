# Hy4-Flash 双卡 MXFP4 紧凑图部署

两张 RTX 4090 48 GiB 上，配套的紧凑图引擎与 MoE 核心实测可用 **456,960 个共享 KV tokens**。最大预填充块为 4,096，最多 4 路并发，图像并发 1，保留 16,384 patch 视觉图。预填充块决定一次处理多少输入，KV 容量决定各请求共享的上下文预算。单个请求的输入和输出也要共用预算。

## 选择启动路径

- **从公开权重导出**时使用[双卡部署指南](PART1_TP2_MXFP4.md)。通用脚本默认导出 8,192 分块，启动采用 `balanced`。指定 `PREFILL_CHUNK=4096` 可以导出较小块的核心，但不会自动生成下述显存映射、算子和并行依赖。
- **已有配套引擎和签名核心**时使用 `--compact-moe`。脚本核对下表的三个文件。仓库提供映射、内核源码提取工具和测速用例，不分发引擎二进制、权重、签名核心或开发密钥。配套核心的完整离线图改写与重签流程未包含在公开导出脚本中。

| 文件 | 实测构件 SHA-256 |
|---|---|
| 紧凑图可执行文件 `flare` | `c48311334f3193c3d17fb2c0b6b5b04764f372e67551b37720169614b3e06251` |
| 引擎同目录的 `flare.placement.json` | `254563e15f53db6f457eb7eea628f700741bd4312f5ae30ee924f13d4cbc8e66` |
| MoE 核心清单 `model.safetensors` | `d4c2f4be29f8d9991d95841fe9bc60bddce3158bbccdd489160818d9d3d871dc` |

在仓库根目录执行，使用与核心匹配的本地发布者公钥、信任库和配置。将引擎放在专用目录，映射文件须与可执行文件的实际路径相邻。

```bash
export WORK_DIR=/data/flare-hy4-work
export CUDA_VISIBLE_DEVICES=0,1
export FLARE_BIN="$WORK_DIR/compact/flare"
export FLARE_HOST=127.0.0.1
CORE="$WORK_DIR/cores/compact-moe/model.safetensors"
KIT=sm89-hy4-flash
cp -n "$KIT/config/tp2-compact.placement.json" "$WORK_DIR/compact/flare.placement.json"
bash "$KIT/scripts/serve_tp2_mxfp4.sh" "$CORE" --compact-moe --check
bash "$KIT/scripts/serve_tp2_mxfp4.sh" "$CORE" --compact-moe
```

`--check` 核对文件摘要与基础路径、读取发布者公钥、运行引擎版本检查。实际启动仍由 Flare 验签、检查载荷并分配缓存。该档启用 `throughput`，每卡预留 1,110 MiB，固定 DFly2 两个草稿和一个目标 token，关闭自适应验证。实测启动后每卡剩余 1,142 MiB。其他显存占用和机器配置会改变可用容量。若需回到通用档，停止前台进程，取消 `FLARE_BIN` 覆盖，用原始核心执行通用启动命令。

## 显存与计算路径

- 原始捕获最大块为 8,192。引擎保留不超过 4,096 的预填充图，校验保留图的临时区范围，维持虚拟地址并把共享临时区的物理映射从 868 降至 576 MiB。节省 292 MiB/卡。
- [映射文件](../config/tp2-compact.placement.json)按 MiB 半开区间指定主机 NUMA 内存。每卡 `device-41` 中的 `[0,354)` 和 `[41390,41426)` 共 390 MiB，加上 `device-27` 和 `device-28` 共 144 MiB，合计 534 MiB。60.9 GiB Engram 表另计。GPU 保留活跃 KV、视觉主干、注意力、MoE、输出头和 DFly2 计算。不要把这组偏移套到其他导出布局。
- 预填充的稀疏索引按 4 行查询分组，K 维使用 16 个程序循环处理 128 个位置一组的分块。只写到这组查询的最大有效末端。跳过的输出区可能含有旧数据。只有下游 Top-K 使用相同有效区间、全局位置和分块偏移时才可使用。
- 单路宽度 3 的解码图 `speculative1x3` 中，41 组共享专家与路由分支重叠，门控与独立注意力计算重叠，在消费结果前汇合。每卡 41 次 FC1 和 41 次 FC2 引用专用函数。FC1 使用 8 个 warp、二次预取和不分配 L1 的读取，FC2 对每个 K 切分的 3 个完整分块展开循环。保持累加顺序和每个 token 的 16 个专家。其余并发图不使用这两份专用函数。

### 离线内核源码

```bash
python3 sm89-hy4-flash/scripts/prepare_tp2_kernels.py \
  "$WORK_DIR/src/flashinfer" "$WORK_DIR/tp2-kernel-sources"
```

输入为 `setup_env.sh` 应用补丁后的 FlashInfer `9bf66487`。工具按文件摘要检查源版本，输出到独立空目录，不修改依赖。输出供离线编译和源码比对，不能直接覆盖安装目录。

| 输出 | 限定条件 |
|---|---|
| `dsa_logits.py` | 查询行数 128、256 或 512，16 头，头维 128，键块上限 32,768，输出块 32 × 256，网格 `(Q/4,16)` |
| `fc1/w4a8_sm89.py` | 只提取 FC1，关闭权重优先驱逐，去掉 128 字节 L2 提示 |
| `fc2/w4a8_sm89.py` | 只提取 FC2，保持权重优先驱逐，K=768、两路切分、每块 128 |

两份 MoE 源码分别编译，限定 `max_tokens=3`、512 专家、Top-16、隐藏维 1,536、中间维 768、BF16 I/O、预量化输入和内联 CSF 尺度。固定循环只适用于上述 FC2 形状。重新导出时需要独立核对图依赖、函数签名、临时区边界和数值输出。

## 复核性能

在独占服务上运行，同组对照保持启动状态、硬件、请求顺序和缓存条件一致。模型清单将请求温度 0 限定为 0.9，Top-K 固定为 −1。脚本设置 seed 0 并关闭思考。输出为逐行 JSON。

```bash
BENCH=sm89-hy4-flash/scripts/benchmark_tp2.py
python3 "$BENCH" --check-compact
python3 "$BENCH" --decode
python3 "$BENCH" --prefill 512 1024 2048
python3 "$BENCH" --prefill 4096 8192 16384 32768
python3 "$BENCH" --prefill 128000 256000 456700
```

`--check-compact` 检查 HTTP 接口报告的窗口、分块与并发。预填充目标为近似长度，以返回的实际输入量、缓存命中量和首字耗时为准。每次插入随机码检查检索。近满窗时须留出模板与输出空间。脚本的占位文本和分词长度与下表英文段落样本有差异。

| 场景 | 结果 | 口径 |
|---|---:|---|
| 单路 20 题 | 153.68 tok/s | 每题扣除首 token，总解码量除以总解码秒数 |
| 单路中文木构题 | 132.84 tok/s | 正式服务 3 次各 1,024 tokens 的中位数 |
| 约 1K / 2K 预填充 | 7,231 / 6,501 tok/s | 相同预填充图，英文段落，每档 3 次中位数 |
| 约 4.23K / 12.61K / 33.56K 预填充 | 8,335 / 8,283 / 8,609 tok/s | 相同预填充图，英文段落，每次命中 14 个模板 tokens |
| 456,834 tokens 单路检索 | 57.35 秒首字，约 7,965 tok/s | 正式服务单次，缓存命中 0，约 48% 处随机码正确，生成 10 tokens |

[20 题用例](../config/tp2-prompts.json)先用首题热身 128 tokens，接着三次生成 1,024 tokens，只计第三次，其余 19 题各生成 512 tokens。共 5,268 轮，接受 5,464 / 10,486 个草稿，每轮平均输出 2.037 tokens。不同任务的接受率不同，单题、混合任务和并发总吞吐须分别比较。近满窗检索未覆盖多路同时满载。

同一方法首轮端到端提升低于 5% 时停止小参数扫描。单路预填充选图在 32 条打乱长度的独立样本上仅快 0.44%，草稿分卡回传在 20 题上仅快 0.37%，自适应验证的共享窗口为 447,488。这三项均未启用。
