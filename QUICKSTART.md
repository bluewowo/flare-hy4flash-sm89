# 从 BF16 权重部署 Hy4.1-Flash TP4

[返回首页](README.md) · [Hy4.1 双卡 MXFP4 · W12-v3 八路](sm89-hy4-flash/docs/HY41_TP2.md) · [实现和测试](sm89-hy4-flash/docs/HY41_TP4.md) · [Hy4 四卡](QUICKSTART.hy4.md) · [Hy4 双卡](sm89-hy4-flash/docs/PART1_TP2_MXFP4.md)

## 选择版本

本页命令使用 **4096 分块优化版**，四卡实测共享 610,560 token。两档都是 8 路文本、1 路视觉，分块在导出时固定。不同机器按 `/v1/models` 实际返回的容量分配请求预算。

| 配方 | 全程使用的入口 | 独立工作区示例 |
| --- | --- | --- |
| 4096 优化版 | [hy41-tp4-tuned.sh](sm89-hy4-flash/hy41-tp4-tuned.sh) | `$HOME/hy41-tp4-tuned` |
| 8192 原版 | [hy41.sh](sm89-hy4-flash/hy41.sh) | `$HOME/hy41-tp4` |

已有 8192 工作区可继续用原入口。切换版本时可以复用官方 BF16 目录，请在新工作区重新构建，勿改写 `tensor-parallel` 标记。两个入口的子命令相同，包括更新引擎时的 `setup`。4096 版自动应用满批调度补丁，并在导出后进行图变换和 BF16 逐位校验。若工具链产生未识别的归约内核，构建会停止。保留日志和原始核心，按[适配条件](sm89-hy4-flash/docs/HY41_TP4.md#4096-优化版)排查。

## 准备主机

在 Linux x86-64 上使用四张 SM89 RTX 4090 48 GB。每张 GPU 报告的物理显存至少 47 GiB。导出前清空计算进程，确保每卡空闲至少 46 GiB，12 个有向 CUDA P2P 连接全部可用。24 GB 版不适用。导出时禁止其他任务抢占这些卡。

| 资源 | 预算 |
| --- | --- |
| 本地存储 | BF16 原版约 410.29 GiB，转换检查点约 219.08 GiB，核心约 225.8 GiB。全部放在本地建议预留 1.2 TiB，已有独立只读权重盘时本地建议预留 700 GiB。工作区放在支持硬链接的本地文件系统。 |
| 主机内存 | 建议至少 256 GiB，编译和导出要留余量。测试主机约 2 TiB，未验证最低内存。Engram 表约 60.85 GiB，前缀缓存预算 64G，图像和嵌入放置另占约 4.73 GiB。 |
| 网络 | 需要访问 GitHub 及子模块、PyPI、PyTorch CUDA wheel 源、Rust 依赖源、ModelScope。已有 BF16 完整目录可跳过模型下载。 |

本次测试使用 Ubuntu 24.04、NVIDIA 驱动 595.71.05、CUDA Toolkit 13.0、Python 3.12 和 Rust 1.94.1。请先安装驱动、完整 CUDA Toolkit 和 rustup。下面的命令用于在 Ubuntu 24.04 上安装其余构建工具。

```bash
sudo apt-get update
sudo apt-get install -y git build-essential cmake ninja-build nasm pkg-config curl ca-certificates \
  libssl-dev liburing-dev libzstd-dev protobuf-compiler python3.12-dev python3.12-venv
rustup toolchain install 1.94.1
export RUSTUP_TOOLCHAIN=1.94.1
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
```

用实际安装目录替换 `CUDA_HOME`。后续命令在同一普通用户下执行。先确认工具可用、文件描述符硬上限至少为 65536，并检查 GPU、内存和磁盘余量。

```bash
nvcc --version
rustc --version
python3.12 --version
protoc --version
ulimit -Hn
ulimit -l
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
nvidia-smi topo -m
free -h
df -h "$HOME"
```

请确认 PCI 设备标识。导出补丁识别的 RTX 4090 设备 ID 为 `0x2684`（`nvidia-smi --query-gpu=pci.device_id --format=csv` 显示 `0x268410DE`）。拓扑图只描述物理连接，导出前还需通过 CUDA 双向 P2P 检查。主机实测允许充足的锁页内存。若出现锁页失败，请联系管理员核对账户与服务的 memlock 限制。

## 从零启动

全程使用同一普通用户。保留 Git 元数据，运行时源码从 `git archive HEAD` 展开。请单独创建工作区，避免与 Hy4 TP2、TP4 或另一台主机的产物混用。仓库、模型和工作区互不嵌套，工作区路径不要包含空格和冒号。

```bash
git clone https://github.com/bluewowo/flare-hy4flash-sm89.git
cd flare-hy4flash-sm89
git rev-parse HEAD
export CUDA_VISIBLE_DEVICES=0,1,2,3
W="$HOME/hy41-tp4-tuned"
bash sm89-hy4-flash/hy41-tp4-tuned.sh up "$W"
```

首次运行脚本创建权限为 0700 的工作目录和相邻的 `$HOME/hy41-tp4-tuned.bf16` 下载目录。脚本按固定修订获取 [Tencent-Hunyuan/Hy4.1-flash](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash)，复用大小一致的文件。已有完整目录时用以下命令替换上面的最后一条。这样不会往源目录下载文件。

```bash
bash sm89-hy4-flash/hy41-tp4-tuned.sh up "$W" /models/Hy4.1-flash
```

`up` 自动完成构建和前台服务。只生成核心时将 `up` 换成 `build`。首次构建时间取决于网络、CPU、磁盘和编译缓存。编译前向时可能数十分钟不刷新日志。检查进程 CPU 时间、缓存目录增长、显存和磁盘后再判断是否卡住。

## 分步执行

以下命令与一键入口使用同一流程。先执行上面的 clone、cd 和环境设置，再按需选择。准备完毕后可以让源目录离线。

```bash
set -euo pipefail
H=sm89-hy4-flash/hy41-tp4-tuned.sh
W="$HOME/hy41-tp4-tuned"
S="$W.bf16"
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash "$H" setup "$W"
bash "$H" gpu "$W"
# 已有完整快照时设置 S 为该路径，跳过 download
bash "$H" download "$W" "$S"
bash "$H" source "$W" "$S"
bash "$H" prepare "$W" "$S"
bash "$H" offline "$W"
bash "$H" build "$W" "$S"
bash "$H" check "$W"
bash "$H" audit "$W"
bash "$H" serve "$W"
```

| 步骤 | 成功标志 |
| --- | --- |
| setup | 独立 Python 3.12 虚拟环境，Flare、原生导出器、四个配方模块和发布者检查通过。使用固定的依赖提交与补丁。 |
| gpu | 识别四张卡，检查 SM89、显存和互访。CUDA 逻辑卡 0 至 3 按所选的物理卡顺序映射。 |
| source | 152 项文件、132 个权重分片、440,545,610,156 字节。核对大小和索引引用，不对全部权重做密码学哈希。 |
| prepare | CPU 转换 41 层专家和四张 Engram 表，生成 `k128/ready.json`，索引指向 91 个权重分片、127,842 个张量。 |
| offline | 检查 liburing、检查点分片及形状。CPU 验证第 36 层四个 rank 的 512 个专家切片和 DFly2.1 校正逻辑。 |
| build | 四卡编译、捕获、优化后重新签名。入口为 `cores/optimized/model.safetensors`，保留整个配套目录。 |
| check 与 audit | 校验本地公钥、六份签名、四卡、八路、验证宽度 1 至 5、放置文件。audit 另列出实际预填充内核。 |
| serve | 启动本机 Flare。`/v1/models` 应报告 `Hy4-Flash`、`max_concurrency=8` 和 `prefill_chunk_size=4096`。原版为 8192。 |

## 验收服务

调度、工具、图片和检索需要单独验证。在另一个终端进入仓库根目录，保持同样的端口设置。先用[聊天示例](README.md#发送第一条请求)确认基本输出。压测时停止其他客户端。

```bash
W="$HOME/hy41-tp4-tuned"
H=sm89-hy4-flash/hy41-tp4-tuned.sh
curl -fsS http://127.0.0.1:8075/v1/models
bash "$H" bench "$W"
bash "$H" mixed "$W"
bash "$H" long "$W"
```

`bench` 要看到 `C=8 active_peak=8`、红蓝图片、工具参数和长文检索通过。`mixed` 在 8 个槽位上动态补入 48 个 High 请求。`long` 按实际共享容量估算接近上限的单条输入。给输出留足空间，不能将共享容量乘以 8。三种测试都只请求本机。

## 本地签名与排障

第一次 setup 在工作区内生成独立的 Ed25519 开发密钥。导出器签署核心、部署和四个 rank。图优化程序更新可执行数据、清单及相关摘要，并由同一发布者重新签名。启动前从本机发布者公钥计算指纹，CLI 仅对该工作区的本地开发发布者传入对应授权。`--bypass-performance-check` 用于自定义 SM89 性能资格检查，脚本仍会验签。

- **需要备份**　`development-signing-key.pem` 只供本机准备与重签。离线安全保存，权限 0600。`development-publisher.json` 为配套公钥。`trust.toml` 是本机信任状态。不要把工作目录打包上传，不需要其他用户的任何密钥。
- **缺一半密钥或指纹不匹配**　停止构建，恢复原配对，或用新的空工作区重新生成。不要替换清单指纹或开启全局信任。仅运行已签名核心时，`serve`、`check` 和 `audit` 不读取私钥。`up`、`build` 和 `setup` 需要原配对。
- **下载中断**　重跑同一命令，完整文件跳过，临时分片重下。已有错误大小的文件请先检查源修订，单独移走损坏项。仅有权重分片而缺分词器、模板、配置或 assets 时也会被拒绝。
- **转换中断**　保留相同源和工作目录，重跑 prepare。脚本对照 `k128/origin.json`，检查已完成的分层文件。出现路径、版本或形状不符时，换独立空目录，不要伪造完成标记。
- **编译或导出中断**　先确认没有残留进程占卡。保留同一工作区重跑 build。若已发布多个原始核心、磁盘不足或编译产物来源不明，先备份，再用干净工作区构建。不要删除正在服务的核心或共享硬链接。
- **补丁冲突**　确认使用完整 Git clone、相同提交和空工作区。不要把其他 Flare 发行包、FlashInfer wheel 或旧模型检查点混进此目录。
- **启动失败**　检查 `bin/flare.placement.json` 与本地核心能否通过 check。若 P2P、显存或锁页资源不足，先解决硬件和系统限制。模型 ID 相同也可能连到了另一套 Hy4 服务，请核对命令行中的核心路径。

## 重启服务

先停止提交请求，确认 `/metrics` 的 `flare_active_requests` 和 `flare_pending_requests` 都为 0。在服务终端按 Ctrl+C，等待进程退出。启动时保持原路径和卡序，直接复用已验签的核心。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash sm89-hy4-flash/hy41-tp4-tuned.sh serve "$HOME/hy41-tp4-tuned"
```

默认只监听回环地址。需要局域网访问时可在受控网络上设置 `FLARE_HOST` 和 `FLARE_PORT`，例如将监听地址改成本机内网地址。若希望从同机运行测试，请保留回环地址可达。跨机器或不可信网络访问时应在服务前配置认证与访问控制。

## 仅升级运行时

以下命令用于 Hy4.1 四卡 FP8。双卡 MXFP4 请使用[双卡引擎升级步骤](sm89-hy4-flash/docs/HY41_TP2.md#仅升级双卡引擎)。

多卡 Engram 的 CPU 工作线程填好一帧后，逐卡发布就绪序号。各 CUDA 流等待本卡上下文分配的标记，共用表数据，直到各卡都完成才重用该帧。此修复参考 [daifeiya 的退出崩溃分析](https://github.com/daifeiya/hy4-flare-shutdown-segv)。它针对退出期间的跨上下文等待。运行中发生的 Xid、硬件故障或其他段错误需要单独排查。

用本仓库同一配方构建过核心且只需更新引擎时，先等请求结束，正常停止服务和自动重启进程。已有工作区会复用 `runtime` 和 `bin/flare`。仅执行 `git pull` 再 `serve` 会继续使用原二进制。在仓库根目录执行以下命令，保留工作区中的密钥、核心、配置和 `bin/flare.placement.json`。

```bash
set -eu
git pull --ff-only
W="$HOME/hy41-tp4-tuned"
ENTRY=sm89-hy4-flash/hy41-tp4-tuned.sh
bash "$ENTRY" check "$W"
backup=$(mktemp -d "$W/engine-backup.XXXXXXXX")
echo "$backup"
mv "$W/runtime" "$backup/runtime"
mv "$W/bin/flare" "$backup/flare"
bash "$ENTRY" setup "$W"
bash "$ENTRY" check "$W"
bash "$ENTRY" serve "$W"
```

第二个终端执行对应的 `bench`。发完请求后正常退出，确认进程正常结束、显存释放，再启动一次。不要用强制杀进程代替退出测试。回退时先停服，把新生成的 `runtime` 和 `bin/flare` 移到独立目录，将备份中的两项移回原路径，然后重新执行 `check`。如果配方、张量并行度或源权重改变，请使用全新工作区。
