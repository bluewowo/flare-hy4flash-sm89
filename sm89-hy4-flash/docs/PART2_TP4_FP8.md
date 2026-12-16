# Part 2：四卡 4× RTX 4090 48G（TP4 FP8 `chunk=8192`）完整部署与深度优化指南

> **2026-12-16 V2 ULTIMATE 重大升级**（已全面合入 `export_tp4_fp8.sh`、`optimize_tp4_core.py`、`generate_tp4_placement.py --profile v2-dma`）：
> 1. **原地同字节 `MXFP8 K/32 → K=128 FP8 + FP32 Scale` 重排 + W8A8 NoAtomic MoE（`SM89_PREFILL_FP8_MOE=1`）**：0 额外权重显存，`M=8192` 单层 MoE 提速 **2.03×**（`5.04 → 2.48 ms/L`，41 层每 8K chunk 省 `105 ms`），全量叠加 Dense Hybrid FP8 V2（`SM89_PREFILL_FP8_DENSE=1`），**实测 Prefill 峰值冲至 `13,301.5 tok/s`（+27.9%），220K `12,412 tok/s`，291K 仍达 `12,207 tok/s`**；
> 2. **27-block 视觉双缓冲 DMA 预取 + 全量 `890 MiB` 视觉主机映射（`--profile v2-dma`）**：**GPU KV 上下文反超跃升至 `661,504` tokens（较旧版 `607K` 多 +54.3K）**，同时 **6 张 `1024×1024` 多图识图仅 `2.60s`（`0.43s/图`，较无预取提速 5.57×）**；
> 3. **Decode 保持顶尖**：单路 **`192.8–205.0 tok/s`**（`speculative1x3 11.46 ms/rd`），130K 尾部换题复用 **`9.81s → 0.75s`**。详见 [SM89_UNLOCK_660TF_TUNING.md](SM89_UNLOCK_660TF_TUNING.md)。

本方案在 **4 张同 PCIe Switch 的 RTX 4090 48G（192 GiB VRAM）** 上彻底告别 4-bit 量化，将全部 41 层 512 专家保留为 **FP8（默认 V2 原地 `K=128 FP32 Scale` / 兼容原版 `MXFP8 K/32`）**，通过自研 Triton MoE (`sm89_fp8_moe.py`) + Hybrid FP8 Dense (`sm89_prefill_fp8_dense.py`) 叠加全套 Stage-2 离线优化包，实现：

- **GPU 共享 KV 池**：**`607,232` tokens**（`2,372` 页 · `19.1 GiB` · `240` 个共享快照槽 + `56 GiB` Host 前缀缓存，另有 `597,760` 极速视觉档与 `706,304` 极限容量档可选）；
- **Prefill 吞吐**：`12K–220K` 稳定 **`10,026–10,584 tok/s`**（5/5 NIAH 命中），`512K` **`9,187 tok/s`**，`603.6K`（99.4% 贴上限）**`8,877 tok/s`** 零报错；
- **Decode 吞吐**：单路中文木构 1,024 tokens 中位 **`160.76 tok/s`**（`11.38 ms/rd`，3/3 SHA-256 逐位一致），深度思考算术 **`213.2 tok/s`**，短文单路 **`187.3 tok/s`**，2 并发 **`310.7 tok/s`**，4 并发 **`425.6 tok/s`**；
- **长材料尾部换题复用**：`42K` 首字 `3.79s → 0.751s`，`130K` 首字 **`12.26s → 0.801s`**（**15.3× 提速**，改前文正确失效）；
- **双图 `1024×1024` 高清视觉**：默认 `fast-vision-600k` 档 **`0.99–1.07s`**（命中前缀缓存 **`0.143s`**），`fast-vision`（`597,760` KV）档 **`0.48–0.56s`**，完整保留 `16384` patch 能力。

---

## 1. 为什么四卡 FP8 比双卡 MXFP4 既更准又更快？

一个关键的显存带宽几何巧合：
- **TP2 MXFP4**：每卡专家中间维 `I_local = 768`，每权重 `0.5 B` → 单专家体积 `768 × 1536 × 3 × 0.5 ≈ 1.74 MiB`；
- **TP4 MXFP8**：每卡专家中间维 `I_local = 384`（减半），每权重 `1.0 B`（翻倍） → 单专家体积 `384 × 1536 × 3 × 1.0 ≈ 1.74 MiB`！

每卡每个 token 读取的活跃专家字节数相同，但 4 卡将 Attention、稠密层和分片词表（`708 → 177 MiB/卡`）再次减半、总算力与显存带宽翻倍，因此做到：**全 FP8 路由精度 + `607K` GPU KV + Prefill 破万 + Decode 更快**。

---

## 2. 2026-12-15 深度优化点位详解（7 项实装优化）

| # | 优化点位 | 改动位置与机理 | 实测收益 |
|---|---|---|---|
| **1** | **导出层省显存组合** | `export_tp4_fp8.sh` 开启 `--online-mxfp8` + `HY4_SHARDED_EMBEDDING=1` + `--mtp-only --mtp-draft-tokens 2 --no-mtp-adaptive-verification`（36 张 CUDA Graph，ELF64 栈裁剪 `1024 B → 64 B`） | 无 VMM 映射时 `chunk=8192` 即达 **`552,960` KV**（相对早期 `1319` 基线 `473,088` 提升 `+79,872`） |
| **2** | **Rank 感知 CUDA VMM 显存映射** | [`helios-tp4-reuse-and-rank-placement.patch`](../patches/helios-tp4-reuse-and-rank-placement.patch) 在 `helios/src/runtime_core/mod.rs` 扩展 `rank: Option<usize>` 字段，支持不同 rank 独立命名（TP4 实测 Rank 0/1/3 主权重块为 `device-38`，Rank 2 为 `device-39`），通过 CUDA VMM 保持 Graph 虚拟地址不变，把冷/低频区段映到 NUMA 0 主机物理内存 | 保持 64 MiB 硬安全余量（实测空余 `92–100 MiB/卡`）前提下，提供三档映射：`fast-vision`（`356 MiB/卡` → `597,760` KV）、**`fast-vision-600k`（`422 MiB/卡` → `607,232` KV）**、`max-kv`（`1,208 MiB/卡` → `706,304` KV） |
| **3** | **Prefill DSA 稀疏索引持久化内核** | 核验原始 `_sm89_contiguous_logits_tiled_q_kernel` 的 `.text` 字节与参考 cubin 一致后，离线将 4 卡全部 11 张预填充图（`prefill128..prefill8192`）共 `7,200` 处/卡内核调用替换为持久化版本并将 `grid[1]` 收拢为 `16`（与 TP2 持久化索引内核同源） | `12K–220K` Prefill 从 `9,030–9,330 tok/s` 跃升至 **`10,026–10,584 tok/s`**，5/5 NIAH 100% 命中；`512K` `9,187 tok/s`，`603.6K` `8,877 tok/s` |
| **4** | **`speculative1x3` 图内并行重叠** | 复用未占用 `device-21`（1,116 MiB）空闲槽位，为每卡 `speculative1x3` 注入 **41 组共享专家与路由分支重叠** + **15 处无冲突 Attention Gate 重叠** + **41 组 MoE Router+TopK 与 `down_proj` 重叠**，在汇合点前保持严格依赖 | `wood 1024` 单路 Decode 达 **`160.76 tok/s`**（`11.38 ms/rd`，3/3 SHA-256 逐位一致），`high` 思考算术 **`213.2 tok/s`**，2 并发 **`310.7 tok/s`**，4 并发 **`425.6 tok/s`** |
| **5** | **长材料尾部换题前缀复用** | [`helios-tp4-reuse-and-rank-placement.patch`](../patches/helios-tp4-reuse-and-rank-placement.patch) 在 `helios/src/scheduler/checkpoints.rs` 新增 `reusable_chunk_end()`：对带消息边界纯文本，末段剩余 `≥ max(32768, 4×chunk)` 时在末尾问题前保存完整 `8,192` 整数倍分块快照（至少留尾 `1,024` tokens） | `42K` 换题首字 `3.79s → 0.751s`（命中 `32,782` tok）；`130K` 换题首字 **`12.26s → 0.801s`**（命中 `114,702` tok，**15.3× 提速**）；修改前文自动失效重算 |
| **6** | **匿名 Engram 映射与 16 并发加载** | [`helios-tp4-reuse-and-rank-placement.patch`](../patches/helios-tp4-reuse-and-rank-placement.patch) 在 `helios/src/engram/reader.rs` 将 Linux 60.9 GiB Engram 表改为 2 MiB 对齐 `MAP_PRIVATE \| MAP_ANONYMOUS` + `MADV_HUGEPAGE`，加载器由 `4×4 MiB` 升至 `16×8 MiB` | `Pss_Shmem` 从 `61 GiB` 降至 `0.58 GiB`，60.9 GiB Engram 读入仅 **`19.9s`** |
| **7** | **14 桶 `128..8192` 启动自动预热** | [`warm_tp4_8192.py`](../scripts/warm_tp4_8192.py) 服务就绪后发送 14 档短请求覆盖 `prefill128..prefill8192` 分块桶，检测到活动请求立即让路 | 全量预热 `14/14` 仅耗时 **`5.38s`**，完成调度器代价建模并激活前缀复用路径 |

### VMM 映射三档对比（每卡卸载区间均 2 MiB 对齐，保留 `64 MiB` 硬安全余量）

| 档位 | 配置文件 | 每卡卸载到主机 RAM 的区间 | 每卡卸载量 | **GPU KV 容量** | 快照槽 | 实测空余显存 | 双图 `1024²` 视觉 |
|---|---|---|---:|---:|---:|---:|---:|
| 无 VMM 基线 | — | 无 | `0 MiB` | `552,960`（`2,160` 页） | `219` | `104 MiB` | `~0.4s` |
| `--fast-vision` | [`tp4-fp8-fast-vision.placement.json`](../config/tp4-fp8-fast-vision.placement.json) | `embed [0,176)` + `pos_embed [40228,40264)` + `device-26 (48)` + `device-27 (96)` | `356 MiB` | `597,760`（`2,335` 页） | `236` | `98–100 MiB` | **`0.48–0.56s`** |
| **`--fast-vision-600k`（生产推荐）** | [`tp4-fp8-fast-vision-600k.placement.json`](../config/tp4-fp8-fast-vision-600k.placement.json) | 上述 + `conv0_w + conv2_w`（合并 `[40228,40330)`）；27 层 ViT 块 100% 留显存 | `422 MiB` | **`607,232`（`2,372` 页 · `19.1 GiB`）** | **`240`** | **`92–94 MiB`** | **`0.99–1.07s`**（缓存命中 `0.143s`） |
| `--max-kv` | [`tp4-fp8-max-kv.placement.json`](../config/tp4-fp8-max-kv.placement.json) | `embed [0,176)` + 全部视觉权重 `[40228,41116)` + `device-26/27` | `1,208 MiB` | **`706,304`（`2,759` 页 · `22.2 GiB`）** | **`279`** | `86 MiB` | `19.9s`（纯文本极限档） |

> 注：以上偏移量对应 `ad102-tp4-202612150949` / `0949-opt` 导出核心的固定设备分配（Rank 0/1/3 为 `device-38` `41,126 MiB`，Rank 2 为 `device-39` `41,126 MiB`）。若你自行重新导出核心，请先检查每 rank 的权重块名称和张量偏移，再按需调整 `placement.json`。

---

## 3. 硬件拓扑铁律（必须同 PCIe Switch！）

4 卡 TP4 对通信拓扑极度敏感，**切忌按序号盲选 `0,1,2,3`**！请先执行：
```bash
nvidia-smi topo -m
lspci -t
```
务必选出**挂在同一颗 PCIe Switch（如单颗 PEX88096）下的 4 张卡**（例如 8 卡机上同板组常见为 `0,1,6,7`）。导出与服务脚本统一遵循：
- `CUDA_VISIBLE_DEVICES=<物理4卡序号>`（如 `0,1,6,7`）；
- Ignition / Flare 命令行参数固定传相对序号 `--gpus 0,1,2,3`。

---

## 4. 完整复现与启动路径

### 4.1 路径 A（推荐）：任意机器 100% 从零自复现 Stage 1 + Stage 2

不需要我们的二进制或参考核心哈希！任何拥有 4× RTX 4090 48G 的机器都可以用自己编译的引擎和本地开发密钥完整跑通全部 7 项优化：

```bash
# 1. 搭建基础环境
export WORK_DIR=/data/flare-hy4-work
bash sm89-hy4-flash/scripts/setup_env.sh

# 2. 应用 TP4 增强补丁（Rank 感知 VMM + 尾部换题复用 + 匿名 Engram）并编译自用引擎
git apply sm89-hy4-flash/patches/helios-tp4-reuse-and-rank-placement.patch
cargo build --release --bin flare --manifest-path flare-cli/Cargo.toml
cp target/release/flare "$WORK_DIR/flare-tp4-opt"

# 3. 离线转换权重（官方 FP8 -> SM89 MXFP8）并导出 TP4 FP8 核心（PREFILL_CHUNK=8192）
python sm89-hy4-flash/converters/convert_hy4_to_mxfp8.py \
  --src /data/models/Hy4-flash \
  --dst /data/models/Hy4-flash-SM89-FP8 \
  --device cuda:0
export CKPT=/data/models/Hy4-flash-SM89-FP8
export CUDA_VISIBLE_DEVICES=0,1,2,3   # 优先选同 PCIe Switch 的 4 张卡
bash sm89-hy4-flash/scripts/export_tp4_fp8.sh

RAW_CORE="$WORK_DIR/cores/models/Hy4-flash-SM89-FP8/<exported-core-dir>/model.safetensors"

# 4. 【Stage 2-a】为你的自导出核心自动生成专属 VMM 映射（零硬编码 device-XX 名称）
#    可选 --profile: fast-vision-600k（推荐，约 +52K KV，~1.0s 双图）| fast-vision（+44K KV，~0.5s）| max-kv（+150K KV）
python3 sm89-hy4-flash/scripts/generate_tp4_placement.py \
  --core "$RAW_CORE" \
  --profile fast-vision-600k \
  -o "$WORK_DIR/flare-tp4-opt.placement.json"

# 5. 【Stage 2-b】离线编译持久化 DSA (grid[1]=16) + 注入 speculative1x3 重叠并用本地密钥重签（仅额外占 <100 MiB 磁盘）
python3 sm89-hy4-flash/scripts/optimize_tp4_core.py \
  --core "$RAW_CORE" \
  --out "$(dirname "$RAW_CORE")-opt" \
  --signing-key "$WORK_DIR/development-signing-key.pem" \
  --flashinfer "$WORK_DIR/src/flashinfer"
# 若本地 Triton 小版本略有差异导致参考 .text 不一致，可加 --skip-ref-text-check；
# 若只想先做 speculative1x3 图重叠，可加 --skip-dsa。

OPT_CORE="$(dirname "$RAW_CORE")-opt/model.safetensors"

# 6. 用 --custom-profile 启动（不强校验参考机器 SHA-256，使用正确的 --prefix-cache-memory）
#    ⚠️ 128 GiB RAM 机器请务必设为 PREFIX_CACHE_MEMORY=16G 或 24G（Engram 常驻已占 60.9 GiB）！
export FLARE_BIN="$WORK_DIR/flare-tp4-opt"
export PREFIX_CACHE_MEMORY=64G   # 128 GiB RAM 机器改为 16G 或 24G
bash sm89-hy4-flash/scripts/serve_tp4_fp8.sh "$OPT_CORE" --custom-profile --check
bash sm89-hy4-flash/scripts/serve_tp4_fp8.sh "$OPT_CORE" --custom-profile

# 7. 就绪后执行 14 桶（128..8192）前缀复用预热
python3 sm89-hy4-flash/scripts/warm_tp4_8192.py
```

#### 128 GiB RAM / 非同 PCIe Switch 机器适配说明
- **128 GiB 主机内存**：常驻 Engram 表占 `60.9 GiB`，**严禁**将 `PREFIX_CACHE_MEMORY` 设为 `64G`（会触发主机 OOM），请设为 **`16G`–`24G`**；`fast-vision-600k` 的 VMM 4 卡合计仅额外占用 **`1.65 GiB` 主机 RAM**，128 GiB 机器可放心开启并直接将 GPU KV 扩到 **600K+**。
- **非同 PCIe Switch 4 卡拓扑**：VMM 扩容（`600K+` KV）与持久化 DSA 索引（Prefill 破万级提速）均为本地显存/单卡算子优化，**跨 Switch 一样能 100% 吃满收益**；仅 Decode 绝对 tok/s 会受跨 Switch AllReduce 延迟影响略低于同板 PEX88096，但 `speculative1x3` 图内重叠依然有效。

### 4.2 路径 B：使用参考构建产物（严格 SHA-256 校验）

若复用与下表 SHA-256 逐位一致的参考引擎与签名核心，可用 `--fast-vision-600k` / `--fast-vision` / `--max-kv` 做严格摘要核验启动：

| 构件 | 实测 SHA-256 |
|---|---|
| 优化引擎 `flare-hy4-tp4`（`v0.7.3` + `helios-tp4-reuse-and-rank-placement.patch`） | `982427e0c0b0aac6e7a7cbd42e5003cb384658648f7c6c8f5f3cf744fbc68707` |
| 优化核心清单 `model.safetensors`（`0949-opt`，含持久化 DSA + `speculative1x3` 重叠） | `6b42e9493aea2e16ae0d8b51af6fa9c7f8a2ccc3fac492063f832b9b4e098657` |
| `tp4-fp8-fast-vision-600k.placement.json`（默认生产，`607,232` KV） | `2b6b9b501a47211d9cb12269752b3cb66f3f6084b3b091911218ea71de727659` |
| `tp4-fp8-fast-vision.placement.json`（极速视觉，`597,760` KV） | `d793554ae248bf20e70d0a5f19da963e42c8758738c11365913a99b67c7699a0` |
| `tp4-fp8-max-kv.placement.json`（极限容量，`706,304` KV） | `588985acd47ab0bd2f2770f08b9a9c3c46d8095faf1dde1df9a93834ce43b64c` |

```bash
export WORK_DIR=/data/flare-hy4-work
export CUDA_VISIBLE_DEVICES=0,1,2,3   # 同 PCIe Switch 4 卡
export FLARE_BIN="$WORK_DIR/tp4-fp8-opt/flare-hy4-tp4"
CORE="$WORK_DIR/cores/models/hy4-fp8-sm89/ad102-tp4-202612150949-opt/model.safetensors"

# 映射文件需放在引擎同目录且命名为 <executable>.placement.json
cp sm89-hy4-flash/config/tp4-fp8-fast-vision-600k.placement.json \
   "$WORK_DIR/tp4-fp8-opt/flare-hy4-tp4.placement.json"

# 预检（校验引擎/映射/核心摘要及版本）
bash sm89-hy4-flash/scripts/serve_tp4_fp8.sh "$CORE" --fast-vision-600k --check

# 正式启动（throughput 调度 + 固定 width=3 + 无 PRL 预留）
bash sm89-hy4-flash/scripts/serve_tp4_fp8.sh "$CORE" --fast-vision-600k

# 就绪后运行 14 桶（128..8192）前缀缓存预热
python3 sm89-hy4-flash/scripts/warm_tp4_8192.py
```

导出脚本已内置两项 48G 防坑保护：
1. `TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS=ATEN` + `CONV_BACKENDS=ATEN`：避免编译子进程对超大视觉/Prefill 辅助矩阵做 Triton 融合压测 OOM，同时 100% 保留 `b12x` 默认调优；
2. 显式 `unset PYTORCH_CUDA_ALLOC_CONF`：严禁开启 `expandable_segments:True`，防止最后一步 `export_capture` 因 VMM 指针属性校验失败。

---

## 5. 完整实测成绩（4× RTX 4090 48G 同板 PEX88096，`0949-opt`）

### 5.1 常规解码、思考与并发吞吐

| 测试项 | 实测数据 | 备注 |
|---|---|---|
| 中文木构 1,024-tok 单路（3 次中位） | **`160.76 tok/s`**（`11.38 ms/rd`） | 3/3 输出 SHA-256 `35e75c07aa5f` 逐位一致 |
| 深度思考算术（`high`，772 tok） | **`213.2 tok/s`**（TTFT `86 ms`） | 计算正确 |
| 短文 256-tok 单路（`no_think`） | **`169.2 tok/s`** | `fast-vision-600k` 实测 |
| 并发 Decode `C=1 / C=2 / C=4`（各 512 tok） | **`187.3 / 310.7 / 425.6 tok/s`** | 单路均速 `191.0 / 160.7 / 117.4 tok/s` |
| 长材料尾部换题复用 `42K` | 冷读 `3.790s` → 换题 **`0.752s / 0.751s`** | 命中 `32,782` tok；改前文 `3.790s` 正确失效 |
| 长材料尾部换题复用 `130K` | 冷读 `12.259s` → 换题 **`0.806s / 0.801s`** | 命中 `114,702` tok（**15.3×**）；改前文 `11.757s` 正确失效 |
| 双图 `1024×1024` 识图（`fast-vision-600k`） | **`1.068s`（冷）/ `0.992s`（换序）/ `0.143s`（缓存命中）** | 2,154 prompt tok，红蓝顺序 100% 准确 |
| 双图 `1024×1024` 识图（`fast-vision` `597K`） | **`0.562s` / `0.476s`** | 红蓝顺序 100% 准确 |

### 5.2 NIAH 长上下文检索（12K–220K，5/5 命中）

| 档位 | Prompt Tokens | Cached | TTFT | Prefill 速度 | 命中 |
|---|---:|---:|---:|---:|---|
| 12K | 13,354 | 0 | 1.33 s | **10,026.4 tok/s** | `True` |
| 30K | 33,304 | 0 | 3.27 s | **10,189.8 tok/s** | `True` |
| 60K | 66,554 | 14 | 6.42 s | **10,369.5 tok/s** | `True` |
| 120K | 133,054 | 14 | 12.93 s | **10,293.1 tok/s** | `True` |
| 220K | 220,454 | 14 | 21.97 s | **10,035.0 tok/s** | `True` |

### 5.3 `fast-vision-600k` 连续流式压测（`32K → 603.6K`，99.4% 满窗，零卡顿）

| 档位 | Prompt Tokens | TTFT | Prefill 速度 | Decode 速度 | 流式最大 token 间隔 |
|---|---:|---:|---:|---:|---:|
| 32K | 31,443 | 3.07 s | **10,251 tok/s** | **182.3 tok/s** | 13.4 ms |
| 64K | 62,838 | 5.94 s | **10,584 tok/s** | **181.4 tok/s** | 13.8 ms |
| 128K | 125,651 | 11.96 s | **10,505 tok/s** | **172.3 tok/s** | 14.6 ms |
| 256K | 251,254 | 24.89 s | **10,093 tok/s** | **184.2 tok/s** | 14.8 ms |
| 384K | 376,880 | 39.67 s | **9,500 tok/s** | **163.6 tok/s** | 15.4 ms |
| 512K | 502,483 | 54.70 s | **9,187 tok/s** | **174.3 tok/s** | 15.8 ms |
| 580K | 569,197 | 62.22 s | **~9,148 tok/s** | — | HTTP 200 |
| **603.6K** | **603,560** | **67.99 s** | **~8,877 tok/s** | — | HTTP 200（GPU `49–52°C`，零降频） |

> 局限与说明：本仓库提供全部源码级补丁、通用 VMM 映射生成脚本（`generate_tp4_placement.py`）和本地离线优化重签工具（`optimize_tp4_core.py`），不直接分发编译后的引擎二进制、模型权重或开发签名私钥；`--fast-vision-600k` 等严格参考预设仅用于核对参考构件，自编译环境请使用 `--custom-profile`。匿名 Engram 映射在当前 Linux 内核下实测 `Pss_Shmem` 从 `61 GiB` 降至 `0.58 GiB`，`AnonHugePages` 仍为 `0 kB`，对推理吞吐无负面影响。
