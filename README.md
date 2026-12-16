# flare-hy4flash-sm89

**在消费级 RTX 4090 48G（Ada Lovelace / SM89）上基于官方 [NVIDIA/hyperflare-inference (`v0.7.3`)](https://github.com/NVIDIA/hyperflare-inference) 全栈部署与深度调优腾讯混元 [Hy4-Flash](https://huggingface.co/tencent/Hy4-flash)（支持完整 `16384` patch / `2048×2048` 高清识图、`<think:opensource>` 深度思考、`HyArgumentTags` 工具调用、60.9 GiB 主机内存 Engram 表与 `DFly2` 投机解码）。**

> **English Summary**: Full-stack SM89 (RTX 4090 48G) fork of `NVIDIA/hyperflare-inference v0.7.3` for **Tencent Hy4-Flash**, providing reproducible zero-to-production pipelines, custom SM89 Triton kernels (`dense_mla_sm89`, `dsa_indexer`, `sm89_fp8_moe`), bit-exact sharded embeddings, and offline converters for both **Part 1: 2× RTX 4090 48G (TP2 MXFP4)** and **Part 2: 4× RTX 4090 48G (TP4 FP8)**.  
> Original upstream README is preserved at [README.upstream.md](README.upstream.md).

---

## 核心特性与两套完整方案

本仓库直接基于官方 **`NVIDIA/hyperflare-inference v0.7.3`**（含 PR #894 原生 SM89 规划器、PR #849 自动 ELF64 CUDA Stack 裁剪、PR #851 Prefill 尾块串联、PR #726 零拷贝快启）构建，补齐了 4 项 Hy4-Flash 运行时兼容（96 维 Engram、`RowNewline` 视觉、`HyArgumentTags` 工具解析、Jinja `.format()`），并随附完整的 SM89 自研 Triton 算子、离线权重转换器与一键导出/部署脚本，分为两个独立方案：

- **Part 1 — 双卡 2× RTX 4090 48G（TP2 MXFP4 高精度混合量化 · V2 破万 Prefill）**：[完整复现教程 → `sm89-hy4-flash/docs/PART1_TP2_MXFP4.md`](sm89-hy4-flash/docs/PART1_TP2_MXFP4.md)
  - 41 层 MoE 路由专家转为 OCP **MXFP4**（`E2M1 + UE8M0 K/32`，`cos ≈ 0.9937`，16/16 专家零跳过全算）；Attention / 共享专家 / DFly2 / Engram 保持 MXFP8/BF16；
  - **2026-12-16 V2 算力释放升级（`SM89_PREFILL_FP8_DENSE=1`）**：叠加 1-pass 向量化行量化 + Hybrid cuBLASLt/K=128 FP8 稠密预填充 + `mutates_args` 零泄漏图池 + 126/126 BF16 无损解码压缩 + 27-block 视觉 DMA 预取，实测 **16K–100K Prefill 稳破 `10,023–10,140 tok/s`（200K `9,680 tok/s`）**，`speculative1x3` 单步 **`14.72 ms`**（代码 Decode **`173.7 tok/s`**），双图 `1024²` **`1.07s`**。
- **Part 2 — 四卡 4× RTX 4090 48G（TP4 原生 FP8 / MXFP8 · V2 13.3K Prefill + 661.5K KV）**：[完整复现与 V2 深度优化教程 → `sm89-hy4-flash/docs/PART2_TP4_FP8.md`](sm89-hy4-flash/docs/PART2_TP4_FP8.md) · [SM89 解锁 660 TF 算力释放指南 → `sm89-hy4-flash/docs/SM89_UNLOCK_660TF_TUNING.md`](sm89-hy4-flash/docs/SM89_UNLOCK_660TF_TUNING.md)
  - **2026-12-16 V2 ULTIMATE（`SM89_PREFILL_FP8_DENSE=1` + `SM89_PREFILL_FP8_MOE=1` + `27-block Vision DMA`）**：原地同字节 `MXFP8 K/32 → K=128 FP8 + FP32 Scale` 重排 + W8A8 NoAtomic MoE（单层 `M=8192` **2.03×** 提速，0 额外权重显存）+ 全量 Dense Hybrid FP8 V2 + 27-block 视觉双缓冲 DMA 预取；实测 **GPU KV 反超跃升至 `661,504` tokens（+54.3K）**、**Prefill 峰值 `13,301.5 tok/s`**（220K `12,412` / 291K `12,207 tok/s`）、**Decode `193–205 tok/s`**、130K 换题复用 **`9.81s → 0.75s`**、**6 张 `1024²` 多图识图仅 `2.60s`（`0.43s/图`，提速 5.57×）**。
- **底层原理与 SM89 移植调优手册**：[架构与移植 → `SM89_ARCHITECTURE_AND_TUNING.md`](sm89-hy4-flash/docs/SM89_ARCHITECTURE_AND_TUNING.md) · [解锁 660 TF 调优实录 → `SM89_UNLOCK_660TF_TUNING.md`](sm89-hy4-flash/docs/SM89_UNLOCK_660TF_TUNING.md)

---

## 实测性能总览（RTX 4090 48G × 2 / × 4，Flare `v0.7.3`）

下表的 TP2 列为通用导出档。紧凑图档的预填充按输入长度分组，解码按单题、20 题分别报告，[查看测速条件与命令](sm89-hy4-flash/docs/TP2_COMPACT_MOE.md#复核性能)。

表内成绩均在完整保留 **`16384` patch（`2048×2048` px）高清识图**、**60.9 GiB 主机 RAM Engram**、**固定 `width=3` MTP 投机解码**、**16/16 路由专家零跳过** 条件下实测获得：

| 指标 | **Part 1: 2×4090 TP2 MXFP4 (V2)** | **Part 2: 4×4090 TP4 FP8 (V2 `8192` + Vision DMA)** | **Part 2: 4×4090 TP4 FP8 (V1 `0949-opt` 基线)** |
|---|---:|---:|---:|
| **路由专家精度** | OCP MXFP4 (`cos ≈ 0.9937`) | **K=128 FP8 + FP32 Scale** (`cos = 0.99971`, 0 额外显存) | MXFP8 E4M3 (`cos ≥ 0.99992`) |
| **Prefill 算力路径** | Dense Hybrid FP8 V2 (`SM89_PREFILL_FP8_DENSE=1`) | **Dense Hybrid FP8 V2 + W8A8 NoAtomic MoE (`2.03×`)** | W8A16 BF16 + `atomic_add` |
| **GPU KV 池** | **`370,688`**（含 `-1110M` 预留）/ **~440K+**（无预留） | **`661,504 tokens`**（+56 GiB RAM，262 快照槽） | `607,232 tokens` (+56 GiB RAM) |
| **1 并发 Decode** | **`147–173.7 tok/s`** (`spec1x3 14.72 ms`) | **`192.8–205.0 tok/s`** (`spec1x3 11.46 ms`) | `160.8–213.2 tok/s` (`11.38 ms`) |
| **4 并发 Decode（总吞吐）** | **`305.5–382 tok/s`** | **`392–425+ tok/s`** | `425.6 tok/s` |
| **12K–220K Prefill** | **`9,680 – 10,140 tok/s`**（100K 稳破万） | **`12,034 – 13,301.5 tok/s`**（291K 仍达 **`12,207 tok/s`**） | `10,026 – 10,584 tok/s` |
| **长材料换题复用 / 多图 `1024²` 识图** | 双图 **`1.07s`**（27-block DMA） | **130K 换题 `9.81s → 0.75s` / 6×1024 多图 `2.60s` (`0.43s/图`)** | 130K `12.26s → 0.80s` / 双图 `~1.0s` |

---

## 仓库目录结构

```text
flare-hy4flash-sm89/
├── helios/                                       # 官方 Flare v0.7.3 + 4 项 Hy4-Flash Rust 运行时补丁
├── flare-cli/                                    # Flare CLI 入口（编译产出生效的 `flare` 二进制）
└── sm89-hy4-flash/
    ├── config/
    │   ├── ignition.example.toml                 # 通用 Ignition/Flare 路径配置模板
    │   ├── tp4-fp8-fast-vision-600k.placement.json # TP4 FP8 生产默认 VMM 映射（607,232 KV, ~1.0s 双图）
    │   ├── tp4-fp8-fast-vision.placement.json    # TP4 FP8 极速视觉 VMM 映射（597,760 KV, ~0.5s 双图）
    │   └── tp4-fp8-max-kv.placement.json         # TP4 FP8 极限容量 VMM 映射（706,304 KV）
    ├── patches/
    │   ├── ignition-exporter-3627402-ad102.patch # 导出器（ignition/heliopause）AD102 (0x2684) 补丁
    │   ├── flashinfer-sm89-hy4.patch             # 1.81x 融合 dsa_indexer + SM89 MXFP8 反重排补丁
    │   ├── hyperflare-recipes-sm89-hy4.patch     # Hy4-Flash 配方 + 分片词表 + 48G 调优钩子 + engram.handle
    │   └── helios-tp4-reuse-and-rank-placement.patch # Rank 感知 VMM 映射 + 尾部换题前缀复用 + 匿名 Engram 加载
    ├── kernels/
    │   ├── dense_mla_sm89.py                     # 4.56x Split-K SWA MLA Triton 内核 (cos >= 0.999997)
    │   └── sm89_fp8_moe.py                       # 11.63x Roofline W8A16 BF16-TC Triton MoE (cos = 0.999997)
    ├── converters/
    │   ├── convert_hy4_to_mxfp4.py               # Part 1 离线 GPU 转换器（官方 FP8 -> SM89 MXFP4 + FP8 Engram）
    │   └── convert_hy4_to_mxfp8.py               # Part 2 离线 GPU 转换器（官方 FP8 -> SM89 MXFP8 + FP8 Engram）
    ├── scripts/
    │   ├── setup_env.sh                          # 一键编译 flare v0.7.3 并搭建/打补丁导出环境
    │   ├── export_tp2_mxfp4.sh                   # Part 1 (2×4090) 导出脚本
    │   ├── benchmark_tp2.py                      # 单路 20 题、按长度检索和首字时间
    │   ├── prepare_tp2_kernels.py                # 提取双卡专用投影与索引内核源码
    │   ├── serve_tp2_mxfp4.sh                    # Part 1 (2×4090) 服务启动脚本
    │   ├── export_tp4_fp8.sh                     # Part 2 (4×4090) 导出脚本
    │   ├── generate_tp4_placement.py             # 自动解析任意自导出 TP4 核心并生成专属 VMM placement.json
    │   ├── optimize_tp4_core.py                  # 自复现离线优化器（本地编译持久化 DSA + speculative1x3 重叠 + 本地重签）
    │   ├── serve_tp4_fp8.sh                      # Part 2 (4×4090) 启动脚本（支持 --custom-profile 自编译引擎与三档参考预设）
    │   ├── warm_tp4_8192.py                      # TP4 FP8 14 桶（128..8192）长材料前缀复用预热脚本
    │   └── verify_deployment.py                  # 全功能 + 1/2/4 并发 + 长文 NIAH 自动化验收脚本
    └── docs/
        ├── TP2_COMPACT_MOE.md                    # 紧凑图部署、内存布局和性能复核
        ├── PART1_TP2_MXFP4.md                    # Part 1: 2× RTX 4090 48G (TP2 MXFP4) 从零复现指南
        ├── PART2_TP4_FP8.md                      # Part 2: 4× RTX 4090 48G (TP4 FP8) 从零复现指南
        └── SM89_ARCHITECTURE_AND_TUNING.md       # SM89 算子设计、调优方法论与高频排错总表
```

---

## 快速开始（4 步从零复现）

### 0. 硬件与系统前提
- **GPU**：2× RTX 4090 48G（Part 1）或 4× RTX 4090 48G（Part 2，优先同 PCIe Switch；非同 Switch 仍可完整受益于 VMM 600K+ KV 与持久化 DSA Prefill 提速），**须开启 P2P**（消费卡建议使用支持 P2P 的开源驱动模块）。
- **主机内存**：建议 **≥ 192 GiB RAM**（60.9 GiB 常驻 Engram 表 + 56–64 GiB 主机前缀缓存）；**128 GiB RAM 也可稳定运行**，启动时设置 `PREFIX_CACHE_MEMORY=16G`（或 `24G`）即可（TP4 `fast-vision-600k` VMM 映射 4 卡合计仅多占 `1.65 GiB` RAM）。
- **磁盘空间**：原始官方 FP8 权重 ~287 GB；转换后检查点 ~143 GB（MXFP4）或 ~210 GB（MXFP8）；导出后的核心 ~90 GB（TP2）或 ~170 GB（TP4）。
- **基础软件**：Linux x86_64、CUDA Toolkit 12.8+ / 13.x、Rust 1.94+、`cmake`、`nasm`、`protoc`、`liburing-dev`、`pkg-config`、Python 3.12 + PyTorch（cu128/cu132）+ `triton` + `maturin` + `safetensors` + `pillow` + `tokenizers` + `protobuf`。

### 1. 克隆本仓库并一键搭建环境
```bash
git clone https://github.com/bluewowo/flare-hy4flash-sm89.git
cd flare-hy4flash-sm89

# 激活你的 Python 3.12 + PyTorch CUDA 环境后执行：
export WORK_DIR=/data/flare-hy4-work
bash sm89-hy4-flash/scripts/setup_env.sh
```

### 2. 下载官方 `tencent/Hy4-flash` 并转换权重
- **走 Part 1（2 卡 TP2 MXFP4）**：
  ```bash
  python sm89-hy4-flash/converters/convert_hy4_to_mxfp4.py \
    --src /data/models/Hy4-flash \
    --dst /data/models/Hy4-flash-SM89-MXFP4
  ```
- **走 Part 2（4 卡 TP4 FP8）**：
  ```bash
  python sm89-hy4-flash/converters/convert_hy4_to_mxfp8.py \
    --src /data/models/Hy4-flash \
    --dst /data/models/Hy4-flash-SM89-FP8
  # 若已经转过 MXFP4，可加 --reuse-from /data/models/Hy4-flash-SM89-MXFP4 硬链接复用稠密层与 60.9G Engram
  ```

### 3. 导出原生 CUDA Graph 核心并拉起 Flare `v0.7.3` 服务
- **Part 1（2× RTX 4090 48G TP2 MXFP4）**：
  ```bash
  export WORK_DIR=/data/flare-hy4-work
  export CKPT=/data/models/Hy4-flash-SM89-MXFP4
  export CUDA_VISIBLE_DEVICES=0,1   # 用 nvidia-smi topo -m 优先选 PIX 同 Switch 卡对
  bash sm89-hy4-flash/scripts/export_tp2_mxfp4.sh

  # 启动服务（默认监听 0.0.0.0:8075，OpenAI 兼容接口）
  bash sm89-hy4-flash/scripts/serve_tp2_mxfp4.sh \
    "$WORK_DIR/cores/models/Hy4-flash-SM89-MXFP4/<exported-core-dir>/model.safetensors"
  ```
- **Part 2（4× RTX 4090 48G TP4 FP8 · 含 Stage 2 通用自复现优化）**：
  ```bash
  export WORK_DIR=/data/flare-hy4-work
  export CKPT=/data/models/Hy4-flash-SM89-FP8
  export CUDA_VISIBLE_DEVICES=0,1,2,3   # 优先选择同 PCIe Switch 的 4 张卡
  bash sm89-hy4-flash/scripts/export_tp4_fp8.sh

  RAW_CORE="$WORK_DIR/cores/models/Hy4-flash-SM89-FP8/<exported-core-dir>/model.safetensors"

  # （可选，强烈推荐）开启 Stage 2：补丁引擎 + 自动生成 VMM 607K 映射 + 离线持久化 DSA & speculative1x3 重叠
  git apply sm89-hy4-flash/patches/helios-tp4-reuse-and-rank-placement.patch
  cargo build --release --bin flare --manifest-path flare-cli/Cargo.toml
  cp target/release/flare "$WORK_DIR/flare-tp4-opt"

  python3 sm89-hy4-flash/scripts/generate_tp4_placement.py \
    --core "$RAW_CORE" --profile fast-vision-600k \
    -o "$WORK_DIR/flare-tp4-opt.placement.json"

  python3 sm89-hy4-flash/scripts/optimize_tp4_core.py \
    --core "$RAW_CORE" --out "$(dirname "$RAW_CORE")-opt" \
    --signing-key "$WORK_DIR/development-signing-key.pem" \
    --flashinfer "$WORK_DIR/src/flashinfer"

  # 用 --custom-profile 启动（128 GiB RAM 机器请设 PREFIX_CACHE_MEMORY=16G）
  FLARE_BIN="$WORK_DIR/flare-tp4-opt" PREFIX_CACHE_MEMORY=64G \
    bash sm89-hy4-flash/scripts/serve_tp4_fp8.sh \
      "$(dirname "$RAW_CORE")-opt/model.safetensors" --custom-profile

  # 就绪后执行 14 桶（128..8192）长材料前缀复用预热
  python3 sm89-hy4-flash/scripts/warm_tp4_8192.py
  ```
  > 详细原理、三档 VMM 映射、参考摘要校验及 128 GiB RAM / 跨 Switch 注意事项见 [`sm89-hy4-flash/docs/PART2_TP4_FP8.md`](sm89-hy4-flash/docs/PART2_TP4_FP8.md)。

### 4. 一键功能与性能验收
```bash
python sm89-hy4-flash/scripts/verify_deployment.py \
  --base-url http://127.0.0.1:8075 \
  --niah 100,200
```

---

## 致谢与上游项目

本项目建立在以下优秀开源社区成果之上，特此致谢：
- [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)（官方 Flare 推理框架与 `v0.7.3` SM89 底座 / PR #849 ELF64 栈裁剪）
- [hughmadden/flashinfer](https://github.com/hughmadden/flashinfer) & [hughmadden/hyperflare-recipes](https://github.com/hughmadden/hyperflare-recipes)（SM89 `b12x` 算子底座与社区配方）
- [timothysu/hyperflare-inference](https://github.com/timothysu/hyperflare-inference)（Hy4-Flash `RowNewline` 视觉、`HyArgumentTags` 与 Engram 96 维支持参考）
- [Tencent-Hunyuan / Hy4-flash](https://huggingface.co/tencent/Hy4-flash)（腾讯混元 Hy4-Flash 模型权重与架构）

## License

遵循上游 [Apache-2.0 License](LICENSE)。
