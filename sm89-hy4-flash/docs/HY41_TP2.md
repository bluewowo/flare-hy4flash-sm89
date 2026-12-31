# Hy4.1-Flash 双卡 MXFP4 部署 · W12-v3

**腾讯 Hy4.1 BF16 → 双卡 TP2 MXFP4**。按同时处理的请求数和所需共享窗口选择入口。五版使用同一份 BF16 源权重，各自生成签名、引擎、放置表和核心。

| 双卡入口 | 文本并发上限 | 每块预填充上限 | 参考机共享窗口 |
| --- | ---: | ---: | ---: |
| [W12-v3，推荐](../hy41-tp2-w12.sh) | 8 | 4096 | 380,416 token，关闭主机 KV 扩展 |
| [D 版八路，长材料换题](../hy41-tp2-d.sh) | 8 | 2048 | 380,416 token（与 C 同配置） |
| [C 版八路，保留原缓存策略](../hy41-tp2-c.sh) | 8 | 2048 | 380,416 token |
| [Short 八路](../hy41-tp2-short.sh) | 8 | 2048 | 354,816 token |
| [原四路](../hy41-tp2.sh) | 4 | 4096 | 389,888 token |

W12-v3 要求每卡显存足以满足固定的 KV 预算。窗口由所有请求的输入和输出共享，实际值以 `/v1/models` 为准。D、C 与 Short 使用相同的权重精度。D 和 C 比 Short 多出 25,600 token，Short 适合对中短输入和大图首字延迟敏感的应用。

[准备双卡主机](#准备双卡主机) · [首次部署](#首次部署) · [本地签名](#双卡本地签名) · [验收](#验收与故障定位) · [重启](#重启双卡服务) · [升级](#仅升级双卡引擎)

五版都支持一路视觉编码。DFly2.1 每轮提议两枚草稿，由主模型验证。为兼容已有客户端，Hy4.1 对外仍用模型名 `Hy4-Flash`，接口地址 `http://127.0.0.1:8075/v1`。这里部署腾讯基础权重，不含外加方向向量、显卡资源切换程序或其他服务配置。

## 主机和权重

使用 Linux x86-64 和两张 SM89 RTX 4090 48 GB。两张卡之间的 CUDA P2P 必须双向可用。每卡总显存至少 47 GiB、导出时空闲至少 46 GiB。24 GB 版不适用。先检查 `nvidia-smi topo -m`，再用下面的 `gpu` 命令实测可访问性。脚本不会安装驱动或停止其他进程。

- [官方 BF16 快照](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash) 固定为 `8e12b6e426a4f7218dedde0b1669415dffda4445`，含 132 个权重分片，下载总量约 410.29 GiB。按文件字节数和索引检查，不能检出同长度的数据损坏。
- MXFP4 检查点约 150 GiB，另需导出核心、编译缓存和临时文件。建议全本地预留 1 TiB，源权重另放时本地预留 500 GiB。工作目录要支持硬链接，保留原始核心和优化核心，勿单独改写共享文件。
- 主机内存建议至少 256 GiB，最低容量未验证。Engram 表约 61 GiB，前缀缓存预算 64G，另有图像、词嵌入、草稿和构建开销。活跃 KV 在显存，64G 前缀缓存用于复用已有输入。
- 仅共享不可变的 Hy4.1 BF16 源目录。不要使用 Hy4 FP8、Hy4.1 INT4、GGUF、TP4 K128 检查点或其他人的签名文件。

## 运行时源码预检

已克隆仓库后，在仓库根目录用 Bash 和 Git 执行。第一条命令应列出 `hy41-tp2-w12.sh`、`hy41-tp2-mxfp4-w12v3` 和 4096。换用 D 版入口会显示 2048。其余命令仅验证 W12-v3 的服务端源码，需要访问上游，不读取权重、私钥或生产工作区。

```bash
bash sm89-hy4-flash/hy41-tp2-w12.sh --help
probe=$(mktemp -d)
bash sm89-hy4-flash/scripts/prepare_runtime.sh "$probe/runtime" &&
  bash sm89-hy4-flash/scripts/prepare_runtime.sh "$probe/runtime" &&
  git -C "$probe/runtime" write-tree
```

两次执行依次验证空目录和同目录复用。结果应与[准备脚本](../scripts/prepare_runtime.sh)的 `expected` 相同。每次都从固定上游提交在临时 Git 索引中应用仓库内的 `runtime-0711.patch`。缺件、错误补丁、非预期源码树或未暂存的源码改动会使校验停止。先核对配方提交与补丁，保留原目录，换新的临时目录再试。预检不编译模型。验证后可移除本次新建的临时目录。

## 准备双卡主机

以下命令适用于 Ubuntu 24.04。先安装 NVIDIA 驱动、完整 CUDA Toolkit 和 rustup。将 `CUDA_HOME` 改为本机的 Toolkit 目录。安装依赖时需要访问 GitHub、PyPI、PyTorch 和 Rust 依赖源，自动下载模型还需访问 ModelScope。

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
python3.12 --version
protoc --version
ulimit -Hn
ulimit -l
nvidia-smi --query-gpu=index,name,pci.device_id,memory.total,memory.free --format=csv
nvidia-smi topo -m
free -h
df -h "$HOME"
```

确认文件描述符硬上限至少为 65536。若锁页失败，核对运行账号的 memlock 限制。拓扑图只显示连接关系，下面的 `gpu` 子命令会检查可见 GPU 数量、SM89、显存余量以及逻辑卡 0 和 1 之间的双向访问。

## 首次部署

用同一普通用户执行，保留 Git 元数据。工作区、仓库和权重目录互不嵌套，工作区路径不要包含空格和冒号。物理卡可自行选择，保持相同可见顺序，脚本内部使用逻辑卡 0、1。示例选择物理卡 0、1。请沿用准备主机时的终端和 CUDA 路径。已克隆仓库时，进入仓库根目录，从第一条 `export` 命令开始。

```bash
git clone https://github.com/bluewowo/flare-hy4flash-sm89.git
cd flare-hy4flash-sm89
export RUSTUP_TOOLCHAIN=1.94.1
export CUDA_VISIBLE_DEVICES=0,1
W="$HOME/hy41-tp2-w12v3"
ENTRY=sm89-hy4-flash/hy41-tp2-w12.sh
bash "$ENTRY" up "$W"
```

默认源目录是 `$W.bf16`。已有完整快照时将最后一行改为 `bash "$ENTRY" up "$W" /models/Hy4.1-flash`。传入显式路径时只读该目录。无需提前导出 TP4，也无需安装其他推理框架。

如需回退 D 版，使用 `W="$HOME/hy41-tp2-d"` 和 `ENTRY=sm89-hy4-flash/hy41-tp2-d.sh`。已有该工作区时直接执行 `bash "$ENTRY" check "$W"`，确认端口空闲后再执行 `bash "$ENTRY" serve "$W"`。

如需 C 版八路，使用 `W="$HOME/hy41-tp2-c"` 和 `ENTRY=sm89-hy4-flash/hy41-tp2-c.sh`。

如需 Short 八路版，将上例最后三行换成下面三行。

```bash
W="$HOME/hy41-tp2-short"
ENTRY=sm89-hy4-flash/hy41-tp2-short.sh
bash "$ENTRY" up "$W"
```

如需原四路版，使用下面三行。后续所有命令均使用所选版本的 `ENTRY` 和 `W`，包括在新终端验收、重启和升级时。五版共用默认端口，切换前先停止原服务。

```bash
W="$HOME/hy41-tp2"
ENTRY=sm89-hy4-flash/hy41-tp2.sh
bash "$ENTRY" up "$W"
```

### 分步部署

如需在下载权重前检查显卡，先执行上面的命令到 `ENTRY=...` 为止，然后用下面的步骤替代 `up`。`up` 已经启动服务时直接进入[验收](#验收与故障定位)。已有模型可跳过 `download`，将 `SRC` 改为已有目录。

```bash
SRC="$W.bf16"
bash "$ENTRY" setup "$W"
bash "$ENTRY" gpu "$W"
bash "$ENTRY" download "$W" "$SRC"
bash "$ENTRY" source "$W" "$SRC"
bash "$ENTRY" prepare "$W" "$SRC"
bash "$ENTRY" offline "$W"
bash "$ENTRY" build "$W" "$SRC"
bash "$ENTRY" check "$W"
bash "$ENTRY" serve "$W"
```

首次初始化后，用 `cat "$W/tensor-parallel"` 核对工作区。W12-v3 为 `hy41-tp2-mxfp4-w12v3`，D 版为 `hy41-tp2-mxfp4-short8d`，C 版为 `hy41-tp2-mxfp4-short8c`，Short 八路为 `hy41-tp2-mxfp4-short8`，原四路为 `hy41-tp2-mxfp4-4096`。五版的检查点路径均为各自的 `$W/mxfp4/checkpoint`。切换版本请新建工作区重新导出。手改标记或只改启动并发数会导致计算图和放置表不匹配。直接运行 `hy41.sh` 会选择四卡。

## 双卡本地签名

`setup` 在当前用户拥有的独立工作目录（权限 0700）中创建本机 Ed25519 开发密钥对。导出器签署核心、部署和两个 rank。优化后使用同一密钥重新签名。启动时根据配套公钥计算发布者指纹，并校验核心和两张卡的放置表。

- 离线备份 `development-signing-key.pem`（权限 0600）、`development-publisher.json` 和本机信任状态 `trust.toml`。私钥留在本机，部署者无需索取作者的密钥。
- `setup`、`build`、`up` 需要配对的密钥。已有签名核心的 `check`、`serve` 使用公钥验签。缺少原配对时先恢复备份，或另用空目录从源权重重新构建。
- `--bypass-performance-check` 用于 SM89 性能资格检查。核心、部署和 rank 的签名仍须通过验证。

`serve` 对同一私有工作区的 `local-development` 公钥计算 SHA-256 指纹。命令行的本机批准参数只用于该公钥，启动前还会验证核心、部署、两个 rank 的签名和摘要。不要从陌生人接收整套工作目录。迁移推理机时独立核对公钥指纹，保留完整相对路径、配置和配套放置表，重新建立本机信任。私钥留在构建机并独立安全备份。丢失私钥后旧签名仍能验证，重新打图需要新工作区和新导出。

## W12-v3 从源码重建

1. `setup` 使用[构建脚本](../scripts/setup_tp4.sh)固定导出工具链和 FlashInfer。服务端单独基于 [Flare 0.7.11](https://github.com/NVIDIA/hyperflare-inference/tree/bf94837e48acaba844eea1718be6f32c2115d4c2)，应用[完整补丁](../patches/runtime-0711.patch)。[准备脚本](../scripts/prepare_runtime.sh)复查整个源码树。保持独立的 Cargo 目标目录，双卡与其他模型的 protobuf 定义可能不同。
2. 从腾讯 BF16 生成 MXFP4 检查点。导出器固定 8 路、4096 分块、一路图像、两枚草稿、CSF 专家尺度压缩。`raw-core.txt` 指向原始签名清单。初始目录含 49 张图，含 128、256 和 512 到 4096 的八个 512 倍数。D 版原始图不含 4096，不能复用。
3. [重建入口](../hy41/fp4/w12/build.py)在临时目录编译本机内核。持久化稀疏打分先与参考函数对照。视觉 DMA 使用双缓冲，单路验证重排共享专家和路由依赖。两层草稿临时区被覆盖后，先用 `restore_vectors` 恢复数据再验证。
4. [专家内核](../hy41/fp4/w12/experts.py)分别以 4 组和 1 组交错遍历 FC1 和 FC2。每卡满块图匹配 82 处专家调用、79 处 iHC、30 处门控融合。[分片计算](../hy41/fp4/w12/distributed6.py)与[依赖重排](../hy41/fp4/w12/ov10.py)分开执行。iHC 编译时固定 `--fmad=false` 以保留参考舍入行为。
5. [图重写](../hy41/fp4/w12/transform.py)精简至每卡 36 张图。预填充保留 128 和 4096，验证批量覆盖 1、2、4、6、8，常用验证宽度 3。保留四张视觉图。精简后的图索引、函数、模块及执行目录一起更新。
6. [BF16 恢复](../hy41/fp4/w12/patch12.py)逐项核对权重名称、形状和地址。每卡恢复 12 处注意力 q_b 和 41 处共享专家 down，使用 BF16 输入、FP32 累加并写回 BF16，去掉对应的 106 个量化节点。这里只调整选中的两类矩阵，路由专家仍用 MXFP4。
7. 每阶段验证输入发布者并重新签名。最终验证通过才发布到 `cores/optimized`。启动还需与[固定布局](../hy41/fp4/w12/placement.json)匹配的 `bin/flare.placement.json`。不能把新放置表拷到旧核心旁边。`HY41_CAP8=thinhot4096` 和 `HY41_NATIVE_TOOL_HINT=1` 由入口自动设置，后者仅在模板支持、请求包含工具且没有明确禁用工具时补充格式提示。

**出错时保留原始核心**。若输入签名失败，核对公钥与工作区。若图数、地址、张量形状、内核参数或放置表不匹配，先检查导出器与依赖提交，禁止删除断言或使用 `python -O`。若提示 CUDA 显存不足，先确认两卡空闲并排查其他进程。不要启用主机 KV 扩展来冒充固定显存窗口。W12-v3 与旧版只能分开安装，停止其中一个再切换。

**本次复核范围**。从公开上游准备固定源码，编译 Flare，复用已有 4096 八路原始导出和 DSA 内核，离线重建两卡图并用本地发布者签名。重建结果与参考核心逐卡对比，36 张图的节点和依赖数据、函数表、分配表及执行目录均一致。四个重编模块的文件摘要有差异，核对反汇编后指令一致。已核对签名、放置表和 `flare inspect`。没有在新主机从 132 个分片开始重做全量 GPU 导出和推理。机器、编译器与数据差异会影响实际速度。

## 转换与执行路径

1. [转换器](../hy41/convert.py) 在 CPU 上从 BF16 读取第 1 至 41 层的路由专家，每层 512 个。拆分 gate 和 up，连同 down 直接编码为 [MXFP4](../hy41/fp4/experts.py)。每 32 个元素共用 E8M0 尺度，两个 E2M1 值打包进一个字节。检查点中其余 46 个分片原样复制，4 张 Engram 表按 32 元素分组转 FP8。中断后使用同一源路径重跑，逐层检查已完成的文件。
2. `offline` 核对 91 个分片、2,136 个张量和 369 个抽样余弦值，每项须大于 0.98。用真实 DFly2.1 辅助参数和受控输入检查校正逻辑。MXFP4 有量化误差，抽样不能证明任务准确率与 BF16 一致。
3. [导出脚本](../hy41/fp4/export.sh) 按表中并发和分块上限生成 TP2 图，固定两枚草稿并启用 CSF 专家尺度压缩。路由专家走 SM89 MXFP4，稠密预填充按形状使用混合 FP8。导出完成先校验核心、部署及两个 rank 的签名，再做图优化。
4. [图优化](../hy41/fp4/optimize.py) 对比 DSA 索引内核输出，重叠视觉 DMA、共享专家和路由计算。把草稿的部分权重放进预填充临时区，大图写入后标记失效，验证前按需恢复。单路三行验证图对 42 层共 126 个 BF16 注意力矩阵做可逆重排，其他图使用前还原。构建阶段检查每个 warp 的例外值数量，布局不匹配时停止。
5. [双卡运行时](../patches/helios-hy41-tp2.patch) 在四路模式保留 128、256、1024、4096 四种预填充图。D 和 C 版保留 128 和 2048。Short 八路保留 128、256、512、1024、1536、2048 六种图。短文本优先小图，独占长文本优先填满大图。已有合法候选能覆盖全部待验证请求时，优先用一次批处理完成。长文本后缀保留可选缓存切点。双卡和四卡都在各自 CUDA 上下文分配 Engram 就绪标记。
6. 修改图后同步更新部署清单、rank 与文件定位信息，使用本机密钥重新签名。启动前核对签名、图、放置表和本机公钥。保留 `--memory-limit=-1110M` 显存余量。不要把这个放置表用于原始导出或另一版核心。

### 旧版八路如何复用临时显存

每卡将两层草稿权重的副本放在预填充临时区。大块预填充或视觉编码可能覆盖副本，运行时标记副本失效，下一次需要草稿时从主机恢复。[图改写脚本](../hy41/fp4/overlay41.py) 检查 128 和 256 两张图的地址与复制范围。通过检查后，这两张图沿用之前的有效状态。C 版在加载阶段只保留其中的 128 图。连续短输入可以复用已有副本，大图后接小图也不会把失效副本误当成有效。首次使用或副本已失效时仍需恢复。

新工作区的 `ignition.toml` 将 `scheduler_checkpoint_extra_work_fraction` 设为 `0.20`。这个比例限制调度器为保留前缀缓存切点可接受的额外工作量。主机前缀缓存预算仍为 64G。共享窗口取决于剩余显存，八路并发也不保证单路解码更快。

### D 和 C 版如何扩大共享窗口

D、C 和 Short 三种旧版八路配方都导出六种预填充图，签名覆盖完整导出。D 和 C 版在独立工作区编译 [图选择补丁](../patches/hy41-tp2-compact.patch)。运行时先做常规过滤，再按两枚草稿、固定宽度 3 和完整打包容量检查各批次。只加载最小和最大的单路预填充图。保留每种批量的满宽验证图、单路宽度 1、所有生命周期图和视觉档。更换验证深度或启用自适应会改变这一前提。

[放置表生成器](../hy41/fp4/profile.py) 逐卡检查额外的 12 个分配。每卡把一个 36 MiB 视觉缓冲区和 11 个 2 MiB 小分配映射到主机。活动 KV 留在显存，前缀缓存仍为 64G。布局、签名或载荷定位不匹配时，保留原工作区，使用源权重在空目录重建。请勿直接修改 `tensor-parallel` 或跨工作区复制引擎、放置表和密钥。

| 双卡参考负载 | Short 八路 | C 版八路 |
| --- | ---: | ---: |
| 32K 冷预填充，token/s | 9,907 | 9,889 |
| 单路六题各 512 token，解码 token/s | 126.94 | 126.90 |
| 八路各 512 token，合计 token/s | 505.2 | 504.2 |
| 432 token 提示首字，毫秒 | 136.5 | 174.3 |
| 1792 像素单图三次中位耗时，秒 | 0.928 | 1.329 |

参考机为两张 48 GB RTX 4090。C 版在 380,210 token 冷输入中找回了中段标记。窗口还要给模板、工具、输出和其他并发请求留空间。表中数据来自同一签名核心上的两种运行配置。公开脚本用已有八路原始导出重新打包，核对了两卡执行内容与放置表。公开构建的运行时单独做了编译和离线测试，未用它重跑整套 GPU 测速。

## 长材料缓存

W12-v3 在满足条件的长文本与工具结果回填上保护可复用前缀。仅在已有 GPU 前缀得到确认时抑制重复保存，保留抢占与恢复流程。带图像、语法约束或提示概率的请求有独立限制。建议先发送 8 份不同长材料，依次原题重发、仅换最后一问、修改材料中段，记录命中 token、重算量、各路首段耗时和回答。不能用命中后的首段速度推算冷预填充。

工具验收先用只读函数，检查工具名、调用 ID、引号与反斜线、数组以及分片拼接后的完整 JSON。回填每个工具结果后继续一轮，确认答案与对应调用一致。视觉另发单图并给足输出预算。检查服务日志、显存和驱动错误后再切换客户端。


D 版在 C 版图选择之后应用[长文本缓存补丁](../patches/hy41-tp2-material-anchor.patch)。它只调整运行时的缓存点选择，不改变权重、签名格式、计算图或 KV 池大小。公开配方基于本仓库固定的运行时，不能将这个增量补丁直接套用到任意上游版本。

- 适用输入为单条用户消息，可带一条系统或开发者消息。渲染后至少 32,768 token。工具、图像、约束生成、打分和需要保留消息边界的请求沿用原流程。
- 设输入长度为 `L`，候选位置为 `floor((L - 64) / 128) * 128`，尾部留 64 至 191 token。调度器先检查消息边界、快照成本与空闲页。预留可以撤回，取消请求时归还。内存紧张时优先保留材料，可能放弃完整题目的终点快照。
- 已命中至少 32,256 token、剩余不超过 512 token 时，符合条件的请求跳过重复写入。修改正文、替换更早的模板字段或穿插其他长材料都可能降低命中率。原题重复也可能重算短尾。

验收时先发一份超过门槛的纯文本，再原样重发，随后只改末尾问题。三次保持系统消息、工具清单和采样配置一致，比较 `usage.prompt_tokens_details.cached_tokens` 与首个非空输出的等待时间。再改正文中的已知编号，核对新答案。流式请求要打开 `stream_options.include_usage`。分别记录冷启动和其他任务挤占 KV 后的结果。多路测试需使用不同正文，并给每路输出留出空间。

## 验收与故障定位

第一次启动先请求 `curl -fsS http://127.0.0.1:8075/v1/models`，确认 API 名 `Hy4-Flash`。W12-v3 的 380,416 是输入和输出共享容量。`check` 检查本地签名与布局，不会发起推理。`bench` 才需要在线服务。参考机一次零命中 255,964 token 到首段约 25.20 秒，约 10,156 token/s。使用相同的模板和缓存条件比较。


在仓库根目录打开第二个终端，使用相同端口。下例为 W12-v3，其他配方请替换 `W` 和 `ENTRY`。只在服务空闲时运行基准。

```bash
curl -fsS http://127.0.0.1:8075/v1/models
W="$HOME/hy41-tp2-w12v3"
ENTRY=sm89-hy4-flash/hy41-tp2-w12.sh
bash "$ENTRY" bench "$W"
```

三种八路配方均应显示 `max_concurrency=8`、`prefill_chunk_size=2048` 和 `C=8 active_peak=8`。原四路对应 `max_concurrency=4`、`prefill_chunk_size=4096` 和 `C=4 active_peak=4`。核对实际 `max_model_len`、算术、红蓝单图、工具参数与长文检索。正常停止可在前台按 Ctrl+C，确认显存释放后再启动。局域网部署使用 `FLARE_HOST` 指定可信内网地址，用 `FLARE_PORT` 改端口，并由受控网关限制访问。

| 两张 48 GB RTX 4090 原四路参考数据 | 实测 |
| --- | ---: |
| 共享窗口 | 389,888 token |
| 32,818 / 131,122 token 冷预填充 | 9,818 / 9,981 token/s |
| 单路混合题解码 | 139.44 token/s |
| 四路混合题合计 | 278.4 token/s |

参考数据来自基础权重的双卡部署。单路为四道不同问题各 512 token，排除首段等待，四路为每路 384 token，按整组墙钟计时。温度 0.3，种子 550，关闭思考。此处的测量口径与 `bench` 功能验收不同。W12-v3 要求每卡显存足以满足固定的 KV 预算。窗口由所有请求的输入与输出共享，显存、互联和提示都会影响结果。

- `Wrong recipe` 表示工作区属于其他配方。请换空目录，保留原目录。
- 缺失分片或文件大小不符时，检查源路径和修订。已有错误文件不会被自动覆盖。
- `check` 只做离线检查。布局或签名不匹配时不要改摘要或跳过检查，先核对引擎和核心所属工作区。
- 工具调用可在客户端按请求使用 [Hy4.1 工具格式提示](../hy41/tool_hint.py)。它不会修改模型权重。

## 重启双卡服务

等 `/metrics` 中的 `flare_active_requests` 和 `flare_pending_requests` 都为 0，在原终端按 Ctrl+C，确认进程退出。在仓库根目录用相同卡序和工作目录执行以下命令。下例为 W12-v3，其他配方请替换 `W` 和 `ENTRY`。正常重启会复用 `cores/optimized/model.safetensors` 及 `bin/flare.placement.json`。

```bash
export CUDA_VISIBLE_DEVICES=0,1
W="$HOME/hy41-tp2-w12v3"
ENTRY=sm89-hy4-flash/hy41-tp2-w12.sh
bash "$ENTRY" check "$W"
bash "$ENTRY" serve "$W"
```

## 仅升级双卡引擎

适用于已有 Hy4.1 TP2 MXFP4 核心、保持配方不变且需要重编运行时的部署。先正常停止服务和自动重启程序。只拉取仓库或执行 `serve` 不会编译。W12-v3 的 `setup`、`build` 和 `up` 会调用 Cargo 做增量构建，成功后将产物装入工作区，即使原来的 `bin/flare` 已存在。要保留回退能力，请先完成下方备份。确认原密钥对可用后，在仓库根目录执行以下命令，保留核心、配置、密钥和放置表。以下示例使用 W12-v3。其他配方请先把 `W` 和 `ENTRY` 换成[首次部署](#首次部署)中对应的组合。

```bash
set -eu
git pull --ff-only
export CUDA_VISIBLE_DEVICES=0,1
export RUSTUP_TOOLCHAIN=1.94.1
W="$HOME/hy41-tp2-w12v3"
ENTRY=sm89-hy4-flash/hy41-tp2-w12.sh
bash "$ENTRY" check "$W"
backup=$(mktemp -d "$W/engine-backup.XXXXXXXX")
echo "$backup"
mv "$W/runtime" "$backup/runtime"
mv "$W/bin/flare" "$backup/flare"
bash "$ENTRY" setup "$W"
bash "$ENTRY" check "$W"
bash "$ENTRY" serve "$W"
```

在第二个终端执行[双卡验收](#验收与故障定位)，再正常停止并重启一次。需要回退时，停服后将新生成的运行时和二进制移到独立目录，将备份的 `runtime`、`flare` 分别放回 `$W/runtime`、`$W/bin/flare`，重新执行 `check`。

[返回配方选择](../../README.md#选择部署指南)
