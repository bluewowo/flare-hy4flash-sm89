# Part 1：双卡 2× RTX 4090 48G（TP2 MXFP4）完整部署与调优指南

> **2026-12-16 V2 算力释放更新**：`export_tp2_mxfp4.sh` 现已默认集成 **`SM89_PREFILL_FP8_DENSE=1`（Hybrid FP8 Dense V2）**，通过 1-pass 向量化行量化 + `cuBLASLt FP8 (use_fast_accum=True)`（`K≥3072, N≥1536`）+ Triton K=128 FP8（`K<3072`）+ `mutates_args` 零泄漏图池复用，充分释放 RTX 4090（特别是 `gpu-unlock-ada` 解锁 660 TFLOPS FP8）稠密预填充算力：在 TP2 MXFP4 上实测 **16K–100K Prefill 稳破 `10,023–10,140 tok/s`（+16%–18%），200K 达 `9,680 tok/s`**，完整原理与基准见 [SM89_UNLOCK_660TF_TUNING.md](SM89_UNLOCK_660TF_TUNING.md)。

> 本文介绍从公开权重导出的通用档。已有配套引擎和签名核心时，参阅[视觉权重预取与常驻部署指南](TP2_COMPACT_MOE.md)。预取档保留 16,384 patch 视觉图，实测共享窗口 559,360 tokens，预填充块上限 4,096，单路 20 题合计 153.91 tok/s。通用导出不会自动生成这套显存布局。

通用档将 **Tencent Hy4-Flash** 全部 42 层主干权重完整装入 **2 张 RTX 4090 48G（96 GiB VRAM）**，60.9 GiB Engram 表常驻主机内存，实现 **16/16 路由专家零跳过全算**、完整 **`16384` patch（`2048×2048` px）高清识图**、**383K–405K 纯显存 KV + 56–64 GiB 内存前缀缓存**，以及 **4 并发 381.9 tok/s 硬件解码**。

---

## 1. 精度架构与显存账本

本方案不是全局 4-bit 量化，而是**高精度混合量化**：

| 模块 | 存储精度 | 说明 |
|---|---|---|
| 41 层 MoE 路由专家（512 选 16） | **OCP MXFP4 (`E2M1 + UE8M0 K/32`)** | ~4.25 bpw，离线 GPU 转换实测余弦 **`cos ≈ 0.9937`**，16/16 专家零跳过全算 |
| Attention / 共享专家 / 稠密层 / DFly2 投机头 | **MXFP8 (~8.25 bpw) + BF16** | 配合 `--online-mxfp8` 压缩剩余 BF16 线性层，实测单层输出 `cos = 0.99965` |
| `embed_tokens`（120K 词表） | **BF16 零损 TP2 列切分** | `HY4_SHARDED_EMBEDDING=1`，每卡 `708 → 354 MiB`（**逐位 `torch.equal` 零误差**，立省 +45K KV） |
| 4 张 Engram 大表（Layers 1/11/21/31） | **`FP8_E4M3_E8M0` (8.25 bpw)** | 共 `60.85 GiB`，`cos = 0.99964`，常驻主机 RAM，零显存占用 |
| KV Cache（30 层 SWA + 12 层 Sparse MLA） | **原生 BF16（SWA）+ 原生 FP8 Latent（MLA）** | 与官方模型精度一致 |

---

## 2. 硬件拓扑选卡建议（强烈建议先查！）

在多卡机器上，请先运行：
```bash
nvidia-smi topo -m
nvidia-smi --query-gpu=index,name,vbios_version,pci.bus_id --format=csv
```
选卡原则：
1. **优先选择连接在同一颗 PCIe Switch 下（拓扑矩阵显示 `PIX`）的两张 4090**，PCIe P2P 延迟最低；
2. **优先选择相同 VBIOS 版本**的两张卡，避免满载显存频率或 Boost 曲线不一致导致 TP 同步木桶效应（实测同 `PIX` + 同 VBIOS 相比跨节点/混 VBIOS 可直接白嫖 **3%–5%** 步时收益）；
3. 若使用消费卡 P2P 开源内核模块，`serve_tp2_mxfp4.sh` 已默认传入 `--bypass-performance-check`。

---

## 3. 完整复现步骤

### 步骤 1：搭建环境并编译 `flare v0.7.3`
```bash
export WORK_DIR=/data/flare-hy4-work
bash sm89-hy4-flash/scripts/setup_env.sh
```

### 步骤 2：离线 GPU 转换权重（官方 FP8 → SM89 MXFP4）
```bash
python sm89-hy4-flash/converters/convert_hy4_to_mxfp4.py \
  --src /data/models/Hy4-flash \
  --dst /data/models/Hy4-flash-SM89-MXFP4 \
  --device cuda:0
```
- 支持断点续跑（已通过校验的分片自动跳过），单张 4090 全流程约 **10–15 分钟**；
- 转换完成后输出约 **143 GB**，并在目标目录生成 `sm89_conversion_report.json` 记录每层余弦相似度。

### 步骤 3：导出 TP2 MXFP4 原生核心（36 张 CUDA Graph）
```bash
export WORK_DIR=/data/flare-hy4-work
export CKPT=/data/models/Hy4-flash-SM89-MXFP4
export CUDA_VISIBLE_DEVICES=0,1   # 改为你选定的 PIX 双卡物理序号
bash sm89-hy4-flash/scripts/export_tp2_mxfp4.sh
```

脚本已固化以下经过单卡 CUDA Graph 微基准严格筛选的 SM89 最优参数：
- **SM89 Wave-13C MXFP4-CSF MoE 三联参数**（面向 128-SM 满血 4090 + `E=512, topk=16` 再校准，`M=1..8192` 全线提速、`cos = 0.9999999`）：
  - `B12X_SM89_MOE_FC1_WARPS=8`（Decode `M=3/6/12` 单层直降 `-4.3% ~ -6.4%`）
  - `B12X_SM89_MOE_ROUTE_GROUP_WIDE=1`（1024 线程 4-way banked SMEM 直方图，Prefill 全线 `-1.4% ~ -2.6%`）
  - `B12X_SM89_W13C_FC2_BN256_MIN_M=6`（覆盖 2 并发 / 4 并发 `d2_fixed` 投机验证）
- **明确剔除的负收益项**：不要开启 `--native-dense-activations`（SM89 上 Decode `M=3/6/12` 反慢 `1.12x–2.75x`），也不要设 `B12X_SM89_MOE_PREFILL_V4=1`（反慢 29%）。
- **零损词表列切分 + 48G 调优解锁**：`HY4_SHARDED_EMBEDDING=1`（`-354 MiB/卡`）+ `HY4_TUNING_HEADROOM_MB=0`（保留 Ignition 内置 1 GiB 安全增长缓冲，使 `--autotune-effort default` 在 48G 显存上顺利完成 5,000+ 次含本机 `comm.pcie` 的实测择优，耗时仅 ~10 分钟）。
- **精简 36 图 + 满血识图**：`--mtp-only --mtp-draft-tokens 2 --no-mtp-adaptive-verification --image-concurrency 1`（保留完整 `16384` patch / `2048×2048` px 识图能力，不裁剪分辨率）。

> 如希望首次调试更快完成（跳过 10 分钟实测赛马），可临时传 `AUTOTUNE_EFFORT=off`；正式生产强烈建议保持默认 `AUTOTUNE_EFFORT=default`。

### 步骤 4：启动官方 `Flare v0.7.3` 服务
```bash
export WORK_DIR=/data/flare-hy4-work
export CUDA_VISIBLE_DEVICES=0,1
bash sm89-hy4-flash/scripts/serve_tp2_mxfp4.sh \
  "$WORK_DIR/cores/models/Hy4-flash-SM89-MXFP4/<exported-core-dir>/model.safetensors"
```
启动日志中可确认官方 `v0.7.3` 的核心红利：
- `stack 96 B (max 72 B, recorded 1024 B)`（PR #849 ELF64 自动栈裁剪，每卡再白嫖 ~175 MiB 显存 ≈ `+22K` KV）；
- 满显存（不传 `--memory-limit`）KV 池约 **`~405,000` tokens**；若因其他常驻进程需预留少许显存（如 `--memory-limit=-620M`），仍可保住 **`383,488` KV tokens** + **`56.0 GiB` 主机前缀缓存**。

### 步骤 5：运行验收脚本

确认服务实际容量后选择检索长度。单路分长度测速可执行 `python3 sm89-hy4-flash/scripts/benchmark_tp2.py --prefill 512 1024 2048 4096 8192 16384 32768`。逐条检查缓存命中与实际输入长度。
```bash
python sm89-hy4-flash/scripts/verify_deployment.py \
  --base-url http://127.0.0.1:8075 \
  --niah 100,200,380
```

---

## 4. 实测性能参考（2× RTX 4090 48G `PIX`，`Flare v0.7.3`）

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
