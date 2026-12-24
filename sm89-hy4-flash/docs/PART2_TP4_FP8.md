# Hy4-Flash FP8 四卡八并发部署手册

`sm89-hy4-flash/tp4.sh` 把构建、转换、导出、优化、签名验证和启动串成一次操作。文中命令都在克隆的仓库根目录运行。保留 Git 元数据，构建脚本从当前提交导出运行时源码，避免将未提交的本地改动编入引擎。

## 主机准备

首次部署先按[快速指南](../../QUICKSTART.hy4.md)克隆代码并检查设备 ID。两卡用户请看[双卡独立配方](PART1_TP2_MXFP4.md)。

- 单机 Linux x86-64，四张 SM89 RTX 4090 48 GB。每卡启动前至少空闲 46 GiB。用 `nvidia-smi topo -m` 查看拓扑，优先选择同一个 PCIe 交换机上的卡。脚本用 PyTorch 检查十二个有向 P2P 连接。四张独立可见的卡仍可能缺少互访能力。
- 容量按原始文件约 267 GiB、转换检查点约 214 GiB、导出核心及临时分片、构建依赖和缓存估算。同一块盘建议预留 1 TiB。工作目录内必须能创建硬链接。主机需容纳约 61 GiB Engram 表、默认 64G 前缀缓存和编译及运行时开销。建议内存至少 256 GiB，预留更多空间可减少导出期间的换页。此为容量规划建议，未验证最低内存。
- 复现环境使用 Ubuntu 24.04、595.71.05 驱动、CUDA Toolkit 13.0、Python 3.12、PyTorch 2.14.1+cu132 和 Rust 1.94.1。系统 Toolkit 与 PyTorch 的 CUDA 运行库版本分别列出。先装好驱动、完整 Toolkit 和 rustup，确认当前用户能使用 GPU。
- 在 Ubuntu 24.04 上准备工具。其他发行版安装对应软件包。构建、导出与服务都使用同一普通用户。设置足够的文件描述符上限，服务管理器中也要设置。不要用 sudo 运行导出脚本。

```bash
sudo apt-get update
sudo apt-get install -y git build-essential cmake ninja-build nasm pkg-config curl ca-certificates \
  libssl-dev liburing-dev libzstd-dev protobuf-compiler python3.12-dev python3.12-venv
rustup toolchain install 1.94.1
export RUSTUP_TOOLCHAIN=1.94.1
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
rustc --version
protoc --version
ulimit -Hn
nvidia-smi topo -m
```

首次构建需要访问 GitHub、Cargo、PyPI 和 PyTorch 的 cu132 wheel 源。未提供权重目录时还需要访问 Hugging Face。下载凭证按各服务的官方方式在本机配置，切勿写入仓库。

## 一条命令部署

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
W="$HOME/hy4-tp4"
bash sm89-hy4-flash/tp4.sh up "$W"
```

已有官方权重时，改用 `bash sm89-hy4-flash/tp4.sh up "$W" /models/Hy4-flash-FP8`。四卡机器通常用默认编号。八卡机器可显式选择四卡，脚本内的逻辑序号始终是 0、1、2、3。不要在运行中改变卡序。工作目录需独占，权限 0700，路径固定，放在仓库外。避免使用含空格或冒号的构建路径。

| 可设置项 | 默认值 | 作用 |
| --- | --- | --- |
| `JOBS` | 12 | Cargo 并行编译数 |
| `COMPILE_WORKERS` | 4 | 导出期间的 CPU 编译进程数 |
| `TP4_CHECKPOINT_DIR` | 工作目录下的 checkpoint | 独立的转换目录，首次必须为空，与原始权重分开 |
| `PREFIX_CACHE_MEMORY` | 64G | 主机前缀缓存预算，内存紧张时可降低 |
| `FLARE_HOST` / `FLARE_PORT` | 127.0.0.1 / 8075 | 默认仅本机访问，局域网服务应配合防火墙或鉴权网关 |

## 自动完成的构建与补丁

脚本 `scripts/setup_tp4.sh` 以本仓库内的 `sm89-hy4-flash/` 为基准读取补丁，克隆的依赖放在工作目录的 `src/`。无需切分支或手工逐个打补丁。

| 组件 | 来源 | 本地变更 |
| --- | --- | --- |
| Python Ignition | [hughmadden/hyperflare-inference 543d9c5](https://github.com/hughmadden/hyperflare-inference/tree/543d9c55b5d853f6bd629a7d6759c59dc423aec1) | `ignition-hy4-543d9c5.patch` 补齐 Engram、视觉行换行处理及对应协议 |
| 原生导出扩展 | [hughmadden/hyperflare-inference 3627402](https://github.com/hughmadden/hyperflare-inference/tree/3627402b0d56f75592bf176ea3527df41d314052) | `ignition-exporter-3627402-ad102.patch` 支持 AD102 导出，用 maturin 编译到独立的 native 目录 |
| Hy4 模型配方 | [hughmadden/hyperflare-recipes 0defd0d](https://github.com/hughmadden/hyperflare-recipes/tree/0defd0de8ba0525adf8867f78dd6c8b942c14946) | 依次应用 `hyperflare-recipes-sm89-hy4.patch` 和 `hyperflare-recipes-sm89-v2-fp8-unlock.patch`，放入 `kernels/` 的三个 SM89 内核文件 |
| FlashInfer | [hughmadden/flashinfer 9bf6648](https://github.com/hughmadden/flashinfer/tree/9bf66487cd30170a4925821261eb2cfd4d34020f) | `flashinfer-sm89-hy4.patch` 适配 DSA 和 MXFP8，初始化 cutlass、cccl、spdlog 子模块及 b12x 导入路径 |
| Flare CLI 及 Helios | 本仓库提交中的 Rust 源码 | `helios-tp4-reuse-and-rank-placement.patch` 启用显存复用和分 rank 的主机映射，Cargo 使用锁文件构建 |

Python 准备层和原生扩展使用各自的提交。替换其中一个会改变接口或计算图布局。脚本在开始转换前检查五个模块的实际导入路径，防止意外载入全局安装的同名模块。工作目录绑定这组版本。升级时用新的工作目录构建，保留可用的原目录便于回退。

## 权重和计算图

1. 从 [tencent/Hy4-flash-FP8 的固定修订](https://huggingface.co/tencent/Hy4-flash-FP8/tree/c658d020bd502f2d388328caf73dbda42668de54) 读取配置、模板、分词器、索引和 148 个 safetensors 分片。核对配置、处理器配置、生成配置、分词器、分词器配置、聊天模板和索引的 SHA-256，并检查各分片与索引中的 2,199 个张量名。需要检查每个权重文件的完整字节时执行[完整源文件校验](../../QUICKSTART.hy4.md#可选的完整源文件校验)。
2. `converters/convert_hy4_to_mxfp8.py` 重新打包普通张量。对 41 层各 512 个路由专家，按原始 128×128 块尺度还原，拆出 gate、up、down，每 32 个 K 方向元素在相邻的两个 E8M0 尺度中选重建平方误差较小的一组，保存 E4M3 值和 E8M0 尺度。四张 Engram 表分块转换。此步骤会引入量化误差，抽样余弦相似度只能发现明显异常。
3. `scripts/export_tp4_fp8.sh` 导出 TP4，文本并发 8，图像并发 1，预填充块长 8,192，开启在线 MXFP8、分片 embedding、SM89 混合稠密投影与 MoE 预填充内核。PCIe 集合通信使用 `i6_ring`。DFly2 每轮最多提两枚草稿，关闭自适应验证。验证行预算 48，容纳批次 8 × 宽度 3。仅改变服务命令无法把四路核心扩展成八路。
4. `scripts/optimize_tp4_core.py` 在同一文件系统用硬链接复用未改动的文件，改动的图与内核存入独立文件。它编译并对比 DSA logits 内核，缩小 K 方向执行网格，在单路三行验证图中重叠共享专家与路由计算，并对 27 层视觉权重安排双缓冲 DMA。若符号、内核指令、依赖关系或临时空间不符合预期，停止构建并检查原因。
5. `scripts/generate_tp4_placement.py` 逐 rank 读取分配表和张量偏移，按 2 MiB 对齐生成 `bin/flare.placement.json`，用于 embedding、视觉权重与视觉缓冲区。保持它与同目录的 `flare` 可执行文件配套。启动使用 throughput 调度，KV 按设备内存确定容量，Engram 表放主机内存。前缀缓存预算不代表每路都拥有同样大小的独享上下文。

## 本机签名和信任

首次运行在工作目录生成 `ignition.toml`，由原生发布者接口创建权限受限的 `development-signing-key.pem` 和仅含公钥的 `development-publisher.json`。脚本核对 Ed25519 公私钥是否匹配。备份时把私钥与公开材料分开加密保管，禁止将整个工作目录推到 GitHub。请勿复用把私钥写进 JSON 的历史脚本。

导出与图优化使用同一把本机密钥。图文件改写后，脚本同步更新 rank、部署清单和文件定位表中的资源摘要与长度，再更新 rank 和部署承诺、核心标识并重新签名。脚本对原始核心及优化核心分别验证一份核心签名、一份部署签名和四份 rank 签名，逐卡检查并发与图规格。检查和启动都重新对比显存映射与实际核心，并通过 `flare inspect` 核对本地文件布局。启动时向 Flare 传入公开配置、公钥指纹和本地信任文件路径。两者均无需私钥。首次使用允许 Flare 创建 `trust.toml`。脚本自动接受本机开发发布者，工作目录只应包含本人构建的内容。公钥校验无法证明陌生来源的构建者值得信任。

不同机器的私钥、核心摘要和内存布局可以不同。当前入口用自建核心的配置启动，不需要作者的摘要白名单。Flare 的 `--bypass-performance-check` 用于跳过性能资格检查，签名、图校验和运行测试仍然执行。

## 验收、重启和故障恢复

服务运行后在另一个终端设置 `W="$HOME/hy4-tp4"` 并进入同一仓库。使用非默认端口时也要导出 `FLARE_PORT`。

```bash
bash sm89-hy4-flash/tp4.sh check "$W"
curl -fsS http://127.0.0.1:8075/v1/models
bash sm89-hy4-flash/tp4.sh bench "$W"
```

`check` 不占 GPU，检查优化后签名、图、映射文件和引擎版本。`bench` 要求本机服务空闲，用 High 算术、1/4/8 路不同提示的流式文本、红蓝两张独立图片验证完整链路。每路最多 512 个输出 token，吞吐按服务端返回的总输出 token 除以第一路发出至最后一路收完的墙钟时间。每 50 ms 采样 `flare_active_requests`，八路时必须观察到八个活跃槽。仅看到八个 HTTP 成功无法排除排队。基础检查不代表全面的准确率、长文本或稳定性评估。

前台运行按 Ctrl+C 停止。`serve` 只加载已生成的服务文件，无需重新下载或量化。需要将构建和运行分开时使用 `setup` 仅安装并编译，`build` 一直执行到生成签名核心和映射文件。三者沿用相同的工作目录参数。已有完整产物时重复执行 `up` 会复用它，替换权重或改配方请使用其他目录。

| 症状 | 排查方法 |
| --- | --- |
| 缺 `b12x`、找错模型或导出参数不识别 | 检查子模块拉取、可访问的固定提交、Python 3.12 和本地模块路径。使用统一入口，避免全局 ignition 命令。 |
| 原始目录不匹配 | 检查 FP8 固定修订的原始配置、分片、模板与索引，排除 Git LFS 指针和未完成下载。不要混入 BF16、MXFP4 或四卡成品核心。 |
| 密钥缺失、权限过宽、公私钥不配对 | 恢复原工作目录的密钥和公开配置，核对所有者，私钥权限 0600。密钥丢失且需要重新签名时，用新的私有目录重新导出。 |
| 转换中止 | 用同一源目录、同一命令重试，脚本复用完整分片。请保留原始目录到导出和验收完成。 |
| 导出失败或显存不足 | 确认四张卡都空闲并具备全互联 P2P，检查系统内存、临时空间和锁页上限。并发上限或 chunk 变化需要重新捕获。 |
| 缺少 `bin/flare.placement.json` | 确认使用同一份源码、原来的工作目录和完整签名核心。恢复配套私钥后，在服务停止时执行 `bash sm89-hy4-flash/tp4.sh build "$W"`。已有 `optimized` 核心通过校验后，脚本会重新生成映射，无需重新量化。不要借用其他机器的映射。 |
| 图签名或指令不匹配 | 核对 Triton、FlashInfer、两个 Ignition 提交和补丁。保留日志，不要强行跳过指令校验。原始核心已通过校验时 `raw-core.txt` 会指向它，重试沿用这份导出。 |
| 重启失败 | 保留 `bin/`、`optimized/`、本机公开配置、信任文件、工作目录和 Python 环境。请勿单独拷走 model.safetensors。 |

## 实测条件和限制

2026-12-24 在一台配备四张参与推理的 RTX 4090 48 GB 的主机上，用预先下载的腾讯 FP8 分片、独立 Python 虚拟环境、公开仓库的固定提交和本机开发签名完成导出。主机有可复用的 Cargo 依赖缓存，转换时原始分片和检查点位于大容量 tmpfs。用普通 SSD 时按实际 I/O 速度预留时间。未在另一台独立主机或 24 GB 版显卡上复测。

| 工作 | 实测 |
| --- | ---: |
| 41 层专家、普通张量、Engram 转换 | 375.6 秒，约 215 GiB，49 个分片，127,991 个张量 |
| 构建图目录 | 226.8 秒，50 个规格 |
| 内核准备与调优 | 880.8 秒，827 项就绪，4,669 次候选测量，563 次编译 |
| 四个编译进程编译前向计算 | 1,252.4 秒 |
| 载入与预热编译结果 | 305.2 秒 |
| 原生核心打包 | 453.2 秒，成品约 222 GiB，包含约 61 GiB Engram |
| 服务装载 | 约 86 秒，四卡合计上传 180 张图 |

首次导出期间 CPU 编译可能持续数十分钟。可观察工作目录中 `kernel-cache/forwards` 和 `kernel-cache/triton` 文件的更新时间，结合进程 CPU 使用率判断进度。图目录每个 rank 有 11 种 prefill、15 种投机验证、4 种视觉和 20 种维护规格。运行时上传数单独计量。

每个 rank 的图优化命中 7,200 个 DSA 节点、4 张视觉图、41 处共享专家和 41 处路由重叠，另有 12 处门控路径符合独立执行条件。算子调优可能选择不同的路由内核。`SmallNGemvKernel` 的 logits 位于从零起算的参数 3，BF16 `TensorCoreGemvKernel` 则位于 2。脚本按符号选择输出，核对 Top-K 输入、split-K 临时区与计数器，嵌套分支从实际前驱分叉。若遇到未识别的布局会拒绝生成优化核心。保留原始签名核心便于在明确布局后重试。

每卡映射到主机的范围共 1,208 MiB，设备 KV 预算约 5.09 GiB。四卡共享 636,160 token，252 个共享快照槽。更换驱动、拓扑、固件或内核选择可能改变容量。相同测试机上，历史四路配方约有 66 万 token。选择八路增加了执行与缓存管理的显存需求。

| 文本并发 | 每轮合计输出 | 首次聚合吞吐 | 首次 TTFT 中位数 | 重复运行聚合吞吐 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 512 | 197.1 tok/s | 56.9 ms | 200.9 tok/s |
| 4 | 2,048 | 438.6 tok/s | 101.8 ms | 457.8 tok/s |
| 8 | 4,096 | 620.8 tok/s | 56.4 ms | 639.7 tok/s |

使用 `no_think`、温度 0、流式接口。首轮八路耗时 6.598 秒，较同轮四路聚合吞吐高约 41.5%。第二轮重复同一批短提示。各档提示组合有差异，两轮结果仅用于部署验收。High 算术、红蓝单图、工具名和 JSON 参数均通过。另用 2、6、8 路同时回显不同随机识别码，16 条全部正确。

另一次验收从已签名的 TP4 原始核心重新编译 DSA 内核、优化计算图、生成映射和重签。验证了 198 项载荷标识与定位表一致。启动目录仅放入发布者公钥配置，保留配置、引擎、映射和核心文件，未放入私钥。服务在 88.7 秒内启动，共享窗口 636,160 token。按上述短请求方法实测单路 197.5、四路合计 438.1、八路合计 613.9 tok/s，活跃峰值为 8。High 算术、红蓝单图和工具调用均通过。这组数据覆盖原始核心之后的步骤，未重新量化四卡权重。

使用 `TP4_BENCH_LONG=1 bash sm89-hy4-flash/tp4.sh bench "$W"` 可追加五档长文检索。随机日志中间插入一个核对码，单路流式请求，按服务端输入数除以首 token 等待时间计算有效预填充。各次随机内容长度可能略有差异。以下为相同方法的一次记录。

| 输入 token | 已缓存 | TTFT | 有效预填充 tok/s | 核对码 |
| ---: | ---: | ---: | ---: | --- |
| 13,354 | 0 | 1.07 s | 12,499 | 命中 |
| 33,304 | 0 | 2.51 s | 13,289 | 命中 |
| 66,554 | 0 | 4.95 s | 13,438 | 命中 |
| 133,054 | 14 | 10.06 s | 13,231 | 命中 |
| 220,454 | 14 | 17.15 s | 12,855 | 命中 |

本次未压满整个 KV 池，未验证八路同时输入超长材料，也未做长时间稳定性和整套能力评测。八并发用于增加同时服务的请求数，单路速度和总吞吐须分开解读。
