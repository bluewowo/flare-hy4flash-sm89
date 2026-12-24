# 在四张 RTX 4090 上启动 Hy4-Flash FP8

本指南从腾讯 FP8 原始权重构建一个 **TP4、八路文本并发** 的 Flare 服务。已有本仓库生成的工作目录可直接跳到[重启服务](#重启服务)。使用上游预制核心或 Orbit 集群的读者请看 [Flare serving quickstart](QUICKSTART.upstream.md)。

## 准备主机

需要单台 Linux x86-64 主机，四张 **48 GB 版** RTX 4090，每张启动前至少空闲 46 GiB。四卡必须能相互直接访问显存。脚本在导出前检查 12 个有向 CUDA P2P 连接。普通 24 GB 版不满足显存要求。

建议准备 256 GiB 以上主机内存及 1 TiB 可用 SSD。容量估算包含约 267 GiB 原始权重、215 GiB 转换检查点、222 GiB 核心，以及编译缓存和导出期间的临时分片。工作目录内的文件系统须支持硬链接。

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
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
nvidia-smi topo -m
free -h
df -h "$HOME"
```

## 选择权重来源

先克隆代码并选择四张卡。保留 `.git`，构建脚本会从当前提交提取运行时源码。工作目录应放在仓库外，首次运行时让脚本创建。若预先建好该目录，请确认其所有者为当前用户且权限为 0700。

```bash
git clone https://github.com/bluewowo/flare-hy4flash-sm89.git
cd flare-hy4flash-sm89
export CUDA_VISIBLE_DEVICES=0,1,2,3
```

下列两种启动方式任选一种。首次构建都需要联网获取 GitHub、Cargo、PyPI 和 PyTorch 的依赖。

**自动下载**　脚本下载[腾讯 Hy4-flash-FP8 固定修订](https://huggingface.co/tencent/Hy4-flash-FP8/tree/c658d020bd502f2d388328caf73dbda42668de54)。按模型许可要求准备下载权限。

```bash
bash sm89-hy4-flash/tp4.sh up "$HOME/hy4-tp4"
```

**本地权重**　将最后一个参数替换为含 `model.safetensors.index.json`、148 个权重分片、配置、分词器和聊天模板的官方 FP8 目录。本仓库的四卡实测使用这种方式。

```bash
bash sm89-hy4-flash/tp4.sh up "$HOME/hy4-tp4" /models/Hy4-flash-FP8
```

## 判断构建进度

`up` 在前台运行。脚本安装独立 Python 环境，按[固定提交与补丁清单](sm89-hy4-flash/docs/PART2_TP4_FP8.md#自动完成的构建与补丁)构建本机引擎。它会自动完成以下工作，无需手工执行中间脚本。

| 日志或文件 | 如何判断 |
| --- | --- |
| `Checked 2199 indexed tensors in 148 files` | 原始索引与分片中的张量名一致 |
| `Checked 127991 indexed tensors in 49 files` | 普通张量、41 层路由专家、四张 Engram 表已转换 |
| `Construct graph catalog` | 每卡应有 50 个规格，包含八路的三种验证宽度 |
| `Compile model forwards` | 四卡实测约 21 分钟。这时 GPU 利用率可能很低，可看下方的缓存更新时间 |
| `Verified six signatures` | 已验证核心、部署及四个 rank 的签名。原始核心和优化核心都要验证 |
| `Start server` | 等待本机模型接口可用，再发请求 |

编译较久时，在第二个终端查看最近写入的文件。

```bash
find "$HOME/hy4-tp4/kernel-cache" -type f -printf '%T+ %p\n' | sort -r | head
```

若中断，先排除报错，再用原参数和工作目录重试。转换器会检查已有分片。若 `raw-core.txt` 已记录通过验签的原始核心，后处理可以从这里继续。**不要删除私钥、编辑签名或复制他人的映射文件。** 更换权重或补丁版本时请使用新的工作目录。详见[本机签名和信任](sm89-hy4-flash/docs/PART2_TP4_FP8.md#本机签名和信任)。

## 验收服务

保持服务终端运行。在同一主机另开终端，进入克隆的仓库目录。

```bash
curl -fsS http://127.0.0.1:8075/v1/models
bash sm89-hy4-flash/tp4.sh check "$HOME/hy4-tp4"
```

模型列表应包含 `id=Hy4-Flash`、`flare.max_concurrency=8`、`flare.prefill_chunk_size=8192`。读取本机的 `max_model_len` 并为输出预留空间，所有活跃请求共享 GPU KV 池。接下来可[发送第一条聊天请求](README.md#发送第一条请求)。

在服务空闲时执行以下任一验收命令。长文版包含短测，并追加五档检索。

```bash
bash sm89-hy4-flash/tp4.sh bench "$HOME/hy4-tp4"
```

```bash
TP4_BENCH_LONG=1 bash sm89-hy4-flash/tp4.sh bench "$HOME/hy4-tp4"
```

核对 `C=8 active_peak=8`、`Vision passed red`、`Vision passed blue` 和 `Tool schema passed`。长文版还应报告 `Long retrieval passed`。吞吐与延迟的计算方式见[性能实测](README.md#性能实测)。

## 重启服务

在服务终端按 Ctrl+C 停止。再次运行时使用创建核心的用户、同一工作目录和相同 GPU 顺序。`serve` 加载已有核心，省去权重转换和导出。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash sm89-hy4-flash/tp4.sh serve "$HOME/hy4-tp4"
```

默认只监听本机回环地址。需要局域网访问时，先通过防火墙或鉴权网关限制访问来源。停止现有实例后，可按需设置绑定地址和端口。以下示例监听所有 IPv4 接口。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 FLARE_HOST=0.0.0.0 FLARE_PORT=8075 \
  bash sm89-hy4-flash/tp4.sh serve "$HOME/hy4-tp4"
```

客户端使用服务器局域网地址和 `/v1` 路径。修改端口后，验收终端也要设置对应的 `FLARE_PORT`。日常使用无需共享工作目录或传递签名私钥。
