# SM89（RTX 4090 48G）底层架构、自研算子与 Flare 移植调优手册

本文档总结了将 **Tencent Hy4-Flash**（MoE 512 选 16 + 30 层 SWA + 12 层 Sparse MLA + 4 层 96 维 Engram + `RowNewline` 16384 高清识图 + DFly2 投机解码）移植到消费级 **RTX 4090 48G（Ada Lovelace / SM89）** 与 **Flare `v0.7.3`** 的核心底层设计与避坑经验。

---

## 1. 为什么 SM89（4090）不能直接套用 Blackwell（SM120）方案？

| 硬件维度 | Blackwell (SM100/SM120) | Ada Lovelace (SM89 / RTX 4090 48G) | 工程对策 |
|---|---|---|---|
| **块缩放 MMA 指令** | 原生 `MmaMXF8Op`（硬件消费 128×4 swizzled UE8M0） | 无硬件块缩放指令；具备原生 FP8 (`m16n8k32`) / BF16 (`m16n8k16`) Tensor Core，且 `UE8M0 → FP32` 仅需 1 条位移指令 `(u8 << 23)` | **SM89 跳过 Blackwell scale swizzle**，保留行主序 `[E, N, K//32]`，寄存器内即时反缩放 |
| **异步搬运** | TMA / `mbarrier` / `wgmma` | `cp.async` + 128-bit 向量加载 | Triton 规则向量加载 + `num_stages=2` 流水 |
| **SM 数量与缓存** | — | **128 SM、72 MiB 大 L2、1,008 GB/s HBM、165/330 TF TC** | 严格按 **Roofline 算术强度** 拆分 Decode（带宽受限）与 Prefill（算力受限）双路径；微基准计时前必须刷 ≥128 MiB L2 |
| **CUDA Stack 显存开销** | 80G–192G 显存不敏感 | 128 SM × 并发线程 × 1024 B 默认栈吃掉 ~200 MiB/卡 | 升级官方 **Flare `v0.7.3`（PR #849）**，自动分析 ELF64 调用栈深度裁剪至 `64–96 B`，直接回收 ~175 MiB/卡 |

---

## 2. 官方 `Flare v0.7.3` 运行时与 4 项 Hy4-Flash 补丁

截至 `v0.7.3`，官方 `NVIDIA/hyperflare-inference` 已原生支持 SM89 规划器与 `AD102 (0x2684)`（PR #894），但尚未合并 Hy4-Flash 特有的 4 个前端/运行期特性。本仓库在 `v0.7.3`（`026d20da`）之上提交了 4 处最小手术补丁：

1. **`helios/src/runtime_core/engram.rs`**：放开 `Fp8E4m3E8M0` 宽度校验从硬编码 `256` 泛化为 `% 32 == 0`（支持 Hy4 96 维），并放开 `XorModulo` 阶数支持 `2 | 3 | 4`（16/24 heads）。
2. **`RowNewline` 视觉流水线**：移植 `helios/src/frontend/images/row_newline.rs`、`layouts/row_newline.rs` 以及 `packing.rs` 中的 `pixel_width=768`、插值索引/权重打包与 protobuf 定义，完整支持最高 `16384` patch（`2048×2048` px）。
3. **`HyArgumentTags` 工具解析器**：在 `helios/src/output/argument_tags.rs`、`pipeline.rs` 与 `protobuf.rs` 中支持 `<tool_calls:opensource>` / `<arg_key:opensource>` 标签解析（并兼容旧版导出核心的 `GlmArgumentTags` 自动升级）。
4. **`helios/src/frontend/jinja/vm.rs`**：补齐 Python 字符串 `.format()` 方法，解决 Hy4 原生 `chat_template.jinja` 渲染报错。

---

## 3. 三套自研 SM89 Triton 算子设计范式

所有自研算子均严格遵守 **“Flare CUDA Graph 友好型 `custom_op`”** 范式：
- 封装为纯函数式 `@torch.library.custom_op` + `@register_fake`，杜绝 512 专家循环展开进 Dynamo 图；
- **零 CPU-GPU 同步**：不确定 tile 数统一用静态上界 grid + 设备端计数器早退；
- 权重属性必须调用 `record_numeric_tensor()`，跨卡不同的 CUDA Event / Stream 句柄属性名必须以 `.handle` 结尾（匹配 `aot_forward` 的 `unbacked_sources` 正则，避免 rank 1 复用 `.bin` 触发 `BindingMismatch`）。

### 3.1 `dense_mla_sm89.py`（30 层 SWA 注意力，**4.56× 提速**）
- **瓶颈**：原实现 grid 仅 `(total_q, ceil(H/16))`，Decode `total_q=1..6` 时只发 2–12 个 CTA，128 SM 空转 >90%（41.9 µs/层 × 30 层 = 1.26 ms/步）。
- **优化**：沿 KV 窗口引入 **Split-K**（`NUM_SPLITS = 8` for `total_q ≤ 8`，`4` for `total_q ≤ 24`）+ 单页标量页表寻址 + `num_stages=2` + 二阶段 FP32 online-softmax 归约。
- **实测**：`total_q=1` **`41.8 → 9.2 µs`（4.56×）**，`total_q=6` **`41.9 → 10.4 µs`（4.05×）**，`cos ≥ 0.999997`。

### 3.2 `dsa_indexer/paged.py`（12 层稀疏索引打分核，**1.81× 提速，逐位零误差**）
- **优化**：Prefill 路径改 **`TILE_Q=4 × CHUNK_K=128` 融合打分**（FP8 `tl.dot` 复用 K 瓦片 4 次，HBM 读流量降为 1/4）；Decode Paged 路径改 **`PAGES_PER_CTA=4` 多页合批**。
- **实测**：Prefill 打分 **1.77×–1.81×**，Paged 打分 **1.24×–1.33×**，全 7 组用例 `torch.equal` **0.00e+00 逐位一致**。

### 3.3 `sm89_fp8_moe.py`（TP4 MXFP8 MoE，**11.63× 提速**，三段 Roofline 分治）
- **关键防坑**：`b12x` 的 `prepare_w8a8_mxfp8_weights()` 默认会为 SM120 执行 128×4 `swizzle_block_scale()`（且 TP4 维度下重排前后 shape 完全相同、静默破坏数值导致 `cos=0.024`）。我们的 `flashinfer-sm89-hy4.patch` 在 SM89 上跳过该 swizzle，同时严格遵循 `b12x` 布局约定 **`w13[:I] = up_proj`, `w13[I:] = gate_proj`**。
- **三段自适应执行路径**：
  1. **小批量 Decode (`M ≤ 12`) — 零路由直连模式**：512 选 16 在 `M=3` 时碰撞率仅 ~4%，省去直方图/前缀和/原子散射，直接按 `grid=(R, N_blocks)` 发射并打 `eviction_policy="evict_first"`；冷 HBM 实测 `M=12` 达 **789 GB/s**。
  2. **中批量 (`13 ≤ M ≤ 64`) — GPU 计数排序分组 + `BLOCK_M=16` BF16 `tl.dot`**：权重复用率升至 1.45×–2.3×，冷 HBM 实测 **806 GB/s**，FC2 按原始 `route_id` 升序归约保 100% 确定性。
  3. **大批量 Prefill (`M > 64`) — W8A16 BF16-TC (`BLOCK_K=64`)**：经实测对比，SM89 Triton 上 W8A16 BF16-TC（寄存器内解 FP8×UE8M0 转 BF16 喂 `tl.dot`）**比 W8A8 FP8-TC 快 27%**（免激活量化 kernel、K-tile 翻倍、免每 K=32 步输出缩放），且精度高达 **`cos = 0.999997`**；FC2 使用 `out_f32 [M, H]` + `tl.atomic_add`，避免分配 192–384 MiB 路由中间缓冲。

---

## 4. 系统级优化：零损分片词表、Wave-13C 调校与固定 `width=3` MTP

1. **零损 TP 列切分 `embed_tokens`（`HY4_SHARDED_EMBEDDING=1`）**：
   - 将 `120,832 × 3,072`（`708 MiB` BF16）词表通过原生 `PreparedShardedEmbedding` 按列切分（TP2 `1536`/卡、TP4 `768`/卡）+ 轻量 `PreparedChunkedAllGather`，真实权重验证 **`torch.equal == True`（零误差）**，TP2 每卡立省 **`354 MiB`（+45K KV）**、TP4 每卡立省 **`531 MiB`（+130K KV）**，解码端 AllGather 开销 < 20 µs/轮（<0.1%）。
2. **大专家 MoE 投机解码黄金法则（固定 `width=3`）**：
   - 512 专家 MoE 每增加 1 个验证宽度都会多激活 ~12–15 个冷专家，且自适应验证探针在长跑中偶发锁死到 `width=1` 导致掉速 40%；
   - 通用双卡和四卡启动脚本使用 `--scheduler-policy balanced`。[双卡紧凑图档](TP2_COMPACT_MOE.md)使用 `--scheduler-policy throughput`。两者都设置 `--mtp-draft-tokens 2 --no-mtp-adaptive-verification`。评估时同时记录每轮耗时、每轮有效 token 数和固定任务的端到端速度。


---

## 5. 高频故障排错速查表

| 报错 / 现象 | 根因 | 解决方案 |
|---|---|---|
| `cute.nvgpu.warp.MmaMXF8Op expects [sm_120a...], got sm_89` | 上游 W8A8 动态 MoE 依赖 Blackwell 指令 | 确认已打上 `hyperflare-recipes-sm89-hy4.patch` 并拷入 `sm89_fp8_moe.py` |
| 模型能出字但智力异常 / 乱码 | `prepare_w8a8_mxfp8_weights` 未跳过 SM120 scale swizzle，或 `w13` gate/up 顺序反转 | 确认已打上 `flashinfer-sm89-hy4.patch` 并清理旧 `kernel-cache/forwards` 重导 |
| rank 1 加载 `.bin` 报 `BindingMismatch` | 组件把跨卡 CUDA Event 指针存成非 `.handle` 后缀 | 确保 `engram.py` 使用 `self.handle`（已包含在补丁中） |
| 48G 显卡开 `--autotune-effort default` 报 `session scratch limit of 0 bytes` | Ignition 默认按 80G 卡扣 4 GiB headroom + 1 GiB 增长缓冲 | 设置 `HY4_TUNING_HEADROOM_MB=0`（保留 1 GiB 安全缓冲） |
| TP4 编译报 `torch._inductor.exc.InductorError: NoValidChoicesError` | 主进程占 ~45 GiB 后，Inductor 子进程对超大辅助 GEMM 做 Triton 融合微基准 OOM | 设置 `TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS=ATEN` 与 `CONV_BACKENDS=ATEN`（不改 `torch_key()`，保留全部 `b12x` 调优） |
| `Export native core` 报 `external allocation ... is not device memory in the serving context (memory 2, context 0x0)` | 设置了 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（CUDA VMM 指针无单一 `CUcontext`） | 导出前务必 `unset PYTORCH_CUDA_ALLOC_CONF` |
| `--gpus 0,1,6,7` 报 `GPU this host does not have` | Ignition/Flare 在 `CUDA_VISIBLE_DEVICES` 后只认 0 起始相对序号 | 物理卡放 `CUDA_VISIBLE_DEVICES=0,1,6,7`，命令参数固定传 `--gpus 0,1,2,3` |
| 删完旧 core 目录但 `df` 磁盘不释放 | `cores/blobs/` 内容寻址硬链接仍持有孤儿文件 | 停导出后仅删除 `cores/blobs/` 中 `st_nlink == 1` 的孤儿文件 |
| `Too many open files` 或 P2P 检查拦截 | fd 限额过低或消费卡独立 P2P 驱动 `RO=0` | `ulimit -Sn 65536` 并传 `--bypass-performance-check` |
| 升级 `v0.7.3` 后单条占满 99% KV 时紧接着 4 并发短暂变慢 ~15s | `v0.7.3` 后台将占满的 GPU KV 异步卸载至主机前缀缓存并临时降并发防 OOM | 属正常保护机制，~15s 卸载完成后自动恢复 4 并发满速 |
