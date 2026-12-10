# Part 2：四卡 4× RTX 4090 48G（TP4 FP8）完整部署与调优指南

本方案在 **4 张同 PCIe Switch 的 RTX 4090 48G（192 GiB VRAM）** 上彻底告别 4-bit 量化，将全部 41 层 512 专家保留为 **MXFP8（`E4M3 + UE8M0 K/32`，`cos = 0.99961–0.99970`）**，并借助自研 Roofline 分治 **W8A16 BF16-TC Triton MoE (`sm89_fp8_moe.py`)** 在 SM89 上实现 **4 并发 403.2 tok/s E2E / 444.3 tok/s 硬件解码**、**近 10,000 tok/s Prefill** 与 **`556K`–`~650K` 超长上下文 KV 池**（完整保留 `16384` 高清识图）。

---

## 1. 为什么四卡 FP8 比双卡 MXFP4 既更准又更快？

一个非常关键的显存带宽几何巧合：
- **TP2 MXFP4**：每卡专家中间维 `I_local = 768`，每权重 `0.5 B` → 单专家体积 `768 × 1536 × 3 × 0.5 ≈ 1.74 MiB`；
- **TP4 MXFP8**：每卡专家中间维 `I_local = 384`（减半），每权重 `1.0 B`（翻倍） → 单专家体积 `384 × 1536 × 3 × 1.0 ≈ 1.74 MiB`！

**每卡每个 token 读出的活跃专家字节数完全相同**，但 4 卡同时把 Attention、稠密层和分片词表（`708 → 177 MiB/卡`）再次减半、总算力翻倍，因此在 SM89 上做到：**精度升回全 FP8 + 上下文冲到 556K–650K + Decode 反而比 TP2 再快 ~16%–20%！**

---

## 2. 硬件拓扑铁律（必须同 PCIe Switch！）

4 卡 TP4 对通信拓扑极度敏感，**切忌按序号盲选 `0,1,2,3`**！请先执行：
```bash
nvidia-smi topo -m
lspci -t
```
务必选出**挂在同一颗 PCIe Switch（如单颗 PEX88096）下的 4 张卡**（例如某些 8 卡机上同板组是 `0,1,6,7` 而非 `0,1,2,3`）。导出与服务脚本统一遵循：
- `CUDA_VISIBLE_DEVICES=<物理4卡序号>`（如 `0,1,6,7`）；
- Ignition / Flare 命令行参数固定传相对序号 `--gpus 0,1,2,3`。

---

## 3. 双档位选择：`chunk=8192`（极速档） vs `chunk=4096`（~650K 超长文档）

TP4 下每 `1 MiB/卡` 显存约折合 **`124.3` 个 KV tokens**。经精确逐项 MiB 对账，两种 `PREFILL_CHUNK` 取舍如下：

| 档位 | `PREFILL_CHUNK` | 单卡固定占用 | **GPU KV 池 (`pure`)** | 100K–200K Prefill | **1 / 2 / 4 并发 Decode（硬件）** |
|---|---:|---:|---:|---:|---:|
| **极速档（默认）** | **`8192`** | `42,890 MiB`（`Graph pool 1,354 MiB`） | **`556,032 tokens`** (+56 GiB RAM) | **`9,834 / 9,534 t/s`** | **`165.7 / 273.6 / 444.3 t/s`** |
| **超长文档** | **`4096`** | `~42,146 MiB`（省 **`744 MiB/卡`**） | **`~648,000+ tokens`** (+56 GiB RAM) | ~9,200–9,400 t/s | **`165.7 / 273.6 / 444.3 t/s`（零损失！）** |

> 两种档位均叠加了 `HY4_SHARDED_EMBEDDING=1`（`-531 MiB/卡`）与官方 `Flare v0.7.3` ELF64 自动栈裁剪（`stack 64 B`，`-175 MiB/卡`），且 **Decode 速度完全一致**。如果你主要需要 500K–640K 超长上下文，直接设 `PREFILL_CHUNK=4096` 导出即可！

---

## 4. 完整复现步骤

### 步骤 1：搭建环境并编译 `flare v0.7.3`
```bash
export WORK_DIR=/data/flare-hy4-work
bash sm89-hy4-flash/scripts/setup_env.sh
```

### 步骤 2：离线 GPU 转换权重（官方 FP8 → SM89 MXFP8）
```bash
python sm89-hy4-flash/converters/convert_hy4_to_mxfp8.py \
  --src /data/models/Hy4-flash \
  --dst /data/models/Hy4-flash-SM89-FP8 \
  --device cuda:0

# 如果之前已经转过 Part 1 的 MXFP4 检查点，可硬链接复用稠密层和 60.9G Engram 省时省空间：
# python sm89-hy4-flash/converters/convert_hy4_to_mxfp8.py \
#   --src /data/models/Hy4-flash \
#   --dst /data/models/Hy4-flash-SM89-FP8 \
#   --reuse-from /data/models/Hy4-flash-SM89-MXFP4
```
- 全 41 层 512 专家转换后最低余弦 **`0.999613`**、最高 **`0.999696`**，无 4-bit 量化损失；
- 转换产物总大小约 **210 GB**（硬链接复用后增量仅 ~138 GB）。

### 步骤 3：导出 TP4 FP8 原生核心（36 张 CUDA Graph）
```bash
export WORK_DIR=/data/flare-hy4-work
export CKPT=/data/models/Hy4-flash-SM89-FP8
export CUDA_VISIBLE_DEVICES=0,1,2,3   # 改为你实测的同 PCIe Switch 4 张卡！

# 默认极速档（556K KV + 9,834 t/s Prefill）：
bash sm89-hy4-flash/scripts/export_tp4_fp8.sh

# 若需要 ~650K 超长上下文档：
# PREFILL_CHUNK=4096 bash sm89-hy4-flash/scripts/export_tp4_fp8.sh
```

脚本已内置 2 项关键的 TP4 48G 导出防坑保护：
1. **`TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS=ATEN` + `CONV_BACKENDS=ATEN`**：导出主进程在每卡占 ~45.4 GiB 后，可彻底避免 TorchInductor 编译子进程对超大视觉/Prefill 辅助矩阵做 Triton 融合压测 OOM（`NoValidChoicesError`），同时**100% 保留 `b12x` 全部 685 组 / 3,334 次默认调优结果**；
2. **显式 `unset PYTORCH_CUDA_ALLOC_CONF`**：严禁开启 `expandable_segments:True`（CUDA VMM 虚拟内存的 `CU_POINTER_ATTRIBUTE_CONTEXT` 为 `0x0`，会在最后一步 `flare_heliopause.export_capture` 校验失败）。

### 步骤 4：启动官方 `Flare v0.7.3` 服务
```bash
export WORK_DIR=/data/flare-hy4-work
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash sm89-hy4-flash/scripts/serve_tp4_fp8.sh \
  "$WORK_DIR/cores/models/Hy4-flash-SM89-FP8/<exported-core-dir>/model.safetensors"
```
启动日志确认关键指标：
- `Prepare kernels: 11132 kernels · stack 64 B (max 64 B, recorded 1024 B)`
- `Plan cache: per GPU: 42.50 GiB loaded · 4.37 GiB cache budget · 2172 KV pages`
- `Allocate cache: 17.5 GiB · 556032 KV tokens`（`chunk=8192`）或 `~648,000+ KV tokens`（`chunk=4096`）

### 步骤 5：运行验收脚本
```bash
python sm89-hy4-flash/scripts/verify_deployment.py \
  --base-url http://127.0.0.1:8075 \
  --niah 100,200,380,540
```

---

## 5. 实测性能参考（4× RTX 4090 48G 同板 PEX88096，`chunk=8192`，`Flare v0.7.3`）

| 测试项 | 实测数据 |
|---|---|
| `<think:opensource>` 思维链与算术 | 通过（`37×43 = 1591`，557 ms） |
| `HyArgumentTags` 工具调用 | 通过（`get_weather`，339 ms） |
| `RowNewline` 高清识图 | `64×64` 79 ms / `1024×1024` 364 ms，全通过 |
| `C=1` Decode (`b=1, w=3`) | **`11.68 ms/轮` · `165.7 t/s` 硬件 / `160.3 t/s` E2E** |
| `C=2` Decode (`b=2, w=3`) | **`14.03 ms/轮` · `273.6 t/s` 硬件 / `257.1 t/s` E2E** |
| `C=4` Decode (`b=4, w=3`) | **`17.73 ms/轮` · `444.3 t/s` 硬件 / `403.2 t/s` E2E** |
| `108.8K` NIAH | **`9,833.8 t/s` Prefill（TTFT 11.07s）/ `179.2 t/s` Decode / 命中** |
| `217.6K` NIAH | **`9,533.8 t/s` Prefill（TTFT 22.82s）/ `191.6 t/s` Decode / 命中** |
| `413.4K` NIAH | **`8,978.5 t/s` Prefill（TTFT 46.04s）/ `185.2 t/s` Decode / 命中** |
| **`544,439 / 556,032`（97.9% 满 KV）极限压测** | **`8,811.2 t/s` Prefill（TTFT 61.79s）/ `160.4 t/s` Decode / 100% NIAH / 零 OOM** |
