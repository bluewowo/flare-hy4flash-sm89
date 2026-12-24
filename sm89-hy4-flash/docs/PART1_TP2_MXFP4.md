# Hy4-Flash 双卡 MXFP4 四路并发部署

用两张 48 GB RTX 4090 从[腾讯 Hy4-flash-FP8 原始权重](https://huggingface.co/tencent/Hy4-flash-FP8/tree/c658d020bd502f2d388328caf73dbda42668de54)生成本机签名核心。双卡通用配方保留视觉、DFly2 和工具调用。每次最多同时生成四路文本，图像编码并发为一。四张卡运行八路的配置见[TP4 FP8 指南](PART2_TP4_FP8.md)。

## 准备环境

在 Linux x86-64 上按[主机准备](../../QUICKSTART.hy4.md#准备主机)安装系统工具、CUDA Toolkit、Rust 和 Python 3.12。导出时独占两张卡，预检查要求每卡至少有 46 GiB 可用显存。编译期间每卡剩余显存一度降至约 150 MiB。先用 `nvidia-smi topo -m` 选卡，优先同一个 PCIe 交换机下的卡。两个方向都要支持 CUDA P2P。普通 24 GB 版无法运行这套配置。

建议主机内存 256 GiB 以上，同一块盘预留 1 TiB 给原始 FP8（约 267 GiB）、转换检查点、签名核心、临时文件和编译缓存。工作目录使用支持硬链接的本地文件系统。已有原始权重时，两条配方可以共用同一个只读的原始模型目录。转换目录、签名和缓存各自独立。

## 从零启动

下面的命令用同一普通用户执行。首次使用先克隆仓库。已在仓库内的读者从设置显卡开始。

```bash
git clone https://github.com/bluewowo/flare-hy4flash-sm89.git
cd flare-hy4flash-sm89
export CUDA_VISIBLE_DEVICES=0,1
W="$HOME/hy4-tp2"
bash sm89-hy4-flash/tp2.sh up "$W"
```

已有原始权重时，把最后一行换成下面这条，路径指向包含索引和全部 148 个分片的目录。

```bash
bash sm89-hy4-flash/tp2.sh up "$W" /models/Hy4-flash-FP8
```

首次运行创建独立的 Python 环境、编译两个 Rust 组件、检查上游配方导入、生成密钥、检查显卡、转换和导出，最后在前台运行服务。无需预装全局 `ignition`、查找时间戳目录或手工组装 `PYTHONPATH`。默认监听 `127.0.0.1:8075`。若已有其他服务占用端口，可在启动和验收终端都执行 `export FLARE_PORT=8076`。两套服务同时运行时还须分配互不重叠的显卡。

## 分步构建与日常操作

在仓库根目录设置 `W="$HOME/hy4-tp2"` 和 `export CUDA_VISIBLE_DEVICES=0,1`。已运行 `up` 的用户无需重复构建。

| 操作 | 命令 |
| --- | --- |
| 仅安装、编译并生成本地密钥 | `bash sm89-hy4-flash/tp2.sh setup "$W"` |
| 从已有原始权重构建，完成后退出 | `bash sm89-hy4-flash/tp2.sh build "$W" /models/Hy4-flash-FP8` |
| 在 CPU 上核对签名、图规格、引擎与配套文件 | `bash sm89-hy4-flash/tp2.sh check "$W"` |
| 启动已构建的核心 | `bash sm89-hy4-flash/tp2.sh serve "$W"` |
| 在另一个终端验收空闲服务 | `bash sm89-hy4-flash/tp2.sh bench "$W"` |
| 正常停止 | 在服务终端按 Ctrl+C，等待显存释放 |

验收时先调用 `curl -fsS http://127.0.0.1:8075/v1/models`。核对 `Hy4-Flash`、`max_concurrency=4` 和 `prefill_chunk_size=8192`。按实际的 `max_model_len` 分配输入和输出，显存 KV 池供所有请求共享。用[第一条请求示例](../../README.md#发送第一条请求)测试聊天。`bench` 检查 High 算术、1/2/4 路生成、红蓝图片和工具参数。四路验收应报告 `C=4 active_peak=4`。

## 首次构建的进度

下表使用两张 48 GB RTX 4090、本地已校验的 148 个 FP8 分片和空内核缓存。原始文件和工作目录置于内存文件系统。使用 SSD 时读写耗时会变化。表中不含下载和安装依赖的时间。

| 阶段 | 实测耗时 | 验收依据 |
| --- | ---: | --- |
| 转换为 MXFP4 检查点 | 313.7 秒 | 49 个分片，2,285 个张量，约 145.3 GiB |
| 构建计算图目录 | 197.6 秒 | 每卡 36 个规格，包括 4 张视觉图 |
| 内核调优 | 718.6 秒 | PCIe 通信调优 721/721，5,159 次候选测量 |
| 编译前向计算 | 1,715.1 秒 | 两个编译进程，期间可能长时间没有新日志 |
| 加载与预热 | 215.9 秒 | `Load and warm compiled forwards` 完成 27/27，随后服务图预热完成 36/36 |
| 导出本机核心 | 158.9 秒 | 核心及配套文件约 144 GiB，日志应有 `Verified 4 signatures` |

编译时可在另一终端运行 `find "$HOME/hy4-tp2/kernel-cache" -type f -mmin -3 | wc -l`，查看最近三分钟的文件更新情况。预热中若出现 `CUDACachingAllocator` 的 `memory allocation failed with OOM` 警告，先看后续阶段是否完成。实测一次 192 MiB 分配告警后，两张卡均顺利完成预热。若进程因 `OutOfMemoryError` 退出，请先检查其他显存占用，排除后用同一目录和命令重试。最终以构建退出状态、验签和真实请求为准。

## 双卡验收实测

按上面的分步命令从原始权重构建，环境安装完成后，`build` 耗时约 57 分钟。将工作目录的签名私钥移到离线存储后，`check` 和 `serve` 均通过。服务启动用时 30.9 秒，共享 KV 池为 **389,888 token**。启动时上传 66 张图，文本并发 4，预填充块 8,192。实际容量取决于可用显存。

在空闲服务上运行 `bash sm89-hy4-flash/tp2.sh bench "$W"`。测试按并发数选取不同问题，每路生成 512 token，使用流式输出、温度 0、`no_think`。合计吞吐为整批输出 token 总数除以从首个请求发出到最后一条流结束的时间。

| 服务端活跃峰值 | 输出总数 | 整批耗时 | 合计吞吐 | 首 token 延迟中位数 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 3.365 秒 | 152.1 tok/s | 52.5 ms |
| 2 | 1,024 | 3.933 秒 | 260.4 tok/s | 51.7 ms |
| 4 | 2,048 | 5.495 秒 | 372.7 tok/s | 62.3 ms |

另测 High 算术、红蓝两张 576×576 单图、工具名和 JSON 参数，均通过。以上为单次短请求验收，未测满窗口或持续负载。

## 本机签名与恢复

工作目录放在仓库外并设为 0700。第一次运行由原生扩展生成 Ed25519 私钥 `development-signing-key.pem`（0600）和只包含公钥及发布者信息的 `development-publisher.json`。导出使用本机私钥。检查和启动用公钥分别验证一份核心签名、一份部署签名及两个 rank 的签名。首次启动在目录内创建 `trust.toml`。无需作者私钥、GitHub 令牌或公用的核心摘要。

`raw-core.txt` 指向签名核心。保留核心所有配套文件，单独复制 `model.safetensors` 无法恢复模型。私钥只在准备和签名时使用，离线保管后仍能执行 `check` 和 `serve`。重新执行 `setup`、`build` 或 `up` 时请先恢复同一密钥。丢失密钥时可以换一个空工作目录，从原始权重生成新密钥和核心。更多说明见[签名排障](../../QUICKSTART.hy4.md#本地签名与排障)。

## 转换与导出参数

- 环境安装和依赖补丁见[固定提交表](PART2_TP4_FP8.md#自动完成的构建与补丁)。TP2 使用同一套准备工具与编译器，服务采用 `balanced` 调度，默认主机前缀缓存 64G，Engram 表另占约 61 GiB。可用 `PREFIX_CACHE_MEMORY=16G` 调小主机缓存。
- [MXFP4 转换器](../converters/convert_hy4_to_mxfp4.py)在第一张可见卡上转换 41 层专家，每层保存 gate、up、down 三个打包权重和各自的尺度。总计 49 个文件、2,285 个张量。转换报告在 `checkpoint/sm89_conversion_report.json`。指定 `TP2_CHECKPOINT_DIR` 可将检查点放到独立的空目录。
- [双卡导出脚本](../scripts/export_tp2_mxfp4.sh)使用 `--online-mxfp8`、两枚 DFly2 草稿、固定验证宽度策略和 8,192 token 预填充块。启用分片词嵌入、SM89 混合 FP8 稠密投影，以及 `B12X_SM89_MOE_FC1_WARPS=8`、`B12X_SM89_MOE_ROUTE_GROUP_WIDE=1`、`B12X_SM89_W13C_FC2_BN256_MIN_M=6`。内核原理见[SM89 预填充优化](SM89_UNLOCK_660TF_TUNING.md)。
- [视觉预取和紧凑图配置](TP2_COMPACT_MOE.md)需要匹配的历史引擎和已签名产物。保留对应的参数与摘要检查供已有产物的用户使用。通用配方不加载这些文件，也不承诺 559,360 token 窗口。四卡脚本的图改写和映射专用于 TP4。

## 权重和显存布局

只有路由专家采用 MXFP4。下表中的相似度为转换过程中的抽样参考，无法代表模型的任务准确率。

| 模块 | 存储精度 | 说明 |
|---|---|---|
| 41 层 MoE 路由专家（512 选 16） | **OCP MXFP4 (`E2M1 + UE8M0 K/32`)** | ~4.25 bpw，离线 GPU 转换实测余弦 **`cos ≈ 0.9937`**，16/16 专家零跳过全算 |
| Attention / 共享专家 / 稠密层 / DFly2 投机头 | **MXFP8 (~8.25 bpw) + BF16** | 配合 `--online-mxfp8` 压缩剩余 BF16 线性层，实测单层输出 `cos = 0.99965` |
| `embed_tokens`（120K 词表） | **BF16 TP2 列切分** | `HY4_SHARDED_EMBEDDING=1`，每卡 `708 → 354 MiB`（**逐位 `torch.equal` 零误差**，具体容量以实机为准） |
| 4 张 Engram 大表（Layers 1/11/21/31） | **`FP8_E4M3_E8M0` (8.25 bpw)** | 共 `60.85 GiB`，`cos = 0.99964`，常驻主机 RAM，零显存占用 |
| KV Cache（30 层 SWA + 12 层 Sparse MLA） | **原生 BF16（SWA）+ 原生 FP8 Latent（MLA）** | 计算图内保存的 KV 格式 |

---

## 指定引擎的独立基准参考（2× RTX 4090 48G `PIX`，`Flare v0.7.3`）

| 测试项 | 实测数据 |
|---|---|
| `<think:opensource>` 思维链与算术 | 通过（`37×43 = 1591`，默认开启深度思考；传 `chat_template_kwargs.reasoning_effort="no_think"` 可关闭） |
| `HyArgumentTags` 工具调用 | 通过（原生解析 `<tool_calls:opensource>` / `<arg_key:opensource>`） |
| `RowNewline` 高清识图 | `64×64` 74 ms / `1024×1024` 383 ms，全通过 |
| `1 并发 Decode` | **138 tokens/s** |
| `2 并发 Decode（总吞吐）` | **230 tokens/s** |
| `4 并发 Decode（总吞吐）` | **382 tokens/s** |
| `100K / 280K / 315K Prefill` | **7,969 / 7,689 / 7,616 tokens/s**（100% NIAH 命中） |
| **`380,246 / 383,488`（99.2% 满 KV）极限压测** | **7,481 tokens/s Prefill / 124 tokens/s Decode / 100% NIAH / 零 OOM** |

> **关于思考挡位提示**：Hy4-Flash 原生模板仅识别 `"high"`（默认）和 `"no_think"` 两个 `reasoning_effort` 值，切勿传入 `low` / `medium` / `max`（会触发模板校验报错）。
