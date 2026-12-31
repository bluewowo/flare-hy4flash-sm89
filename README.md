# Hy4.1-Flash · 2 / 4 × RTX 4090 48 GB · Hyperflare

用两张或四张 48 GB 版 RTX 4090 部署 **Hy4.1-Flash**。双卡用 MXFP4 路由专家，四卡用 FP8。两种部署方式均可从腾讯官方 BF16 权重开始，一条命令完成下载、转换、SM89 编译、本地签名和启动。

## 选择部署指南

**Hy4.1-Flash** · [腾讯 Hy4.1 BF16 权重](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash)

- **[Hy4.1 双卡指南 · TP2 MXFP4](sm89-hy4-flash/docs/HY41_TP2.md)** — 2 × 48 GB，推荐 **W12-v3 八路**，另有 D 版、C 版、Short 八路和四路。
- **[Hy4.1 四卡指南 · TP4 FP8](QUICKSTART.md)** — 4 × 48 GB，8 路文本并发，推荐 4096 分块。

**Hy4-Flash** · [腾讯 Hy4 FP8 权重](https://huggingface.co/tencent/Hy4-flash-FP8)

- [Hy4 双卡指南 · TP2 MXFP4](sm89-hy4-flash/docs/PART1_TP2_MXFP4.md) — 2 × 48 GB，4 路文本并发。
- [Hy4 四卡指南 · TP4 FP8](QUICKSTART.hy4.md) — 4 × 48 GB，8 路文本并发。

所有配方的 API 模型名均为 `Hy4-Flash`，默认监听 `127.0.0.1:8075`。各自使用独立工作目录、签名密钥、核心和引擎。Hy4.1 各配方可以共用一份官方 BF16 快照。多卡引擎为每个 rank 单独分配 Engram 就绪标记，修复多卡退出时的跨 CUDA 上下文等待问题。已有 Hy4.1 核心时，按卡数选择[双卡引擎升级](sm89-hy4-flash/docs/HY41_TP2.md#仅升级双卡引擎)或[四卡引擎升级](QUICKSTART.md#仅升级运行时)。

## Hy4.1 双卡快速启动

**双卡生产配方 W12-v3** 使用官方 BF16 源权重、MXFP4 路由专家和 4096 token 满块图。DFly2.1 固定两枚草稿。八路共享 380,416 token，图像编码并发为 1。服务名沿用 `Hy4-Flash`，默认只监听 `127.0.0.1:8075`。

| 调整 | 作用 |
| --- | --- |
| 4096 与 128 两张预填充图 | 长材料走大图，小尾段保留短图。精简图目录，为共享 KV 留空间 |
| 专家矩阵与稀疏索引 | 重排 FC1、FC2 线程块，双卡分摊索引计算，重排独立计算依赖 |
| BF16 投影 | 每张满块图恢复 12 处注意力 q_b 和 41 处共享专家 down 的 BF16 矩阵计算 |
| v3 运行时 | 保护长材料和工具回填缓存，保留原生参数标签解析与格式提示 |

双卡参考机一次 **255,964 token** 冷输入，缓存命中为零，到首段 25.20 秒，折算 **10,156 token/s**。这条记录只测长文通路。输出预算有限，不能作为精度或生成速度指标。下方四卡数据使用另一套核心。

先按[双卡指南](sm89-hy4-flash/docs/HY41_TP2.md)安装依赖、验证双向 P2P，并准备独立工作区。两张标准 24 GB 显卡不适用。

```bash
git clone https://github.com/bluewowo/flare-hy4flash-sm89.git
cd flare-hy4flash-sm89
export CUDA_VISIBLE_DEVICES=0,1
export RUSTUP_TOOLCHAIN=1.94.1
W="$HOME/hy41-tp2-w12v3"
ENTRY=sm89-hy4-flash/hy41-tp2-w12.sh
bash "$ENTRY" up "$W"
```

- **核对入口与补丁**　运行 `bash sm89-hy4-flash/hy41-tp2-w12.sh --help` 查看双卡配方和分块。下载权重前可以[单独校验 W12 运行时源码](sm89-hy4-flash/docs/HY41_TP2.md#运行时源码预检)，无需 GPU。
- **已有完整 BF16 目录**　把最后一行换成 `bash "$ENTRY" up "$W" /models/Hy4.1-flash`。默认从 ModelScope 获取固定快照。导出前仍需转换为 MXFP4。
- **重启与验收**　用同一工作区执行 `bash "$ENTRY" check "$W"` 和 `bash "$ENTRY" serve "$W"`。另开终端按[验收步骤](sm89-hy4-flash/docs/HY41_TP2.md#验收与故障定位)复测。
- **已有 D 版**　保留[原入口](sm89-hy4-flash/hy41-tp2-d.sh)和工作区。W12-v3 需要重新导出 4096 图，不能只换二进制。两版可以共用完整 BF16 源目录。
- **签名与代码**　[部署脚本](sm89-hy4-flash/hy41/deploy.py)在本机创建开发发布者并重签。[图重建](sm89-hy4-flash/hy41/fp4/w12/build.py)和[运行时补丁](sm89-hy4-flash/patches/runtime-0711.patch)均提供源码。仓库不分发权重、编译产物、开发私钥、信任记录或 DUO。

## Hy4.1 四卡快速启动

推荐 [4096 分块优化版](sm89-hy4-flash/hy41-tp4-tuned.sh)。四卡实测共享窗口 **610,560 token**，比 8192 分块多 108,800。两档都支持八路文本和一路图像编码。每次预填充处理的 token 数决定分块大小，八个请求共享同一个 KV 池。

如需沿用 [8192 版](sm89-hy4-flash/hy41.sh)，将下文四卡命令中的 `hy41-tp4-tuned.sh` 改为 `hy41.sh`，工作目录改为 `$HOME/hy41-tp4`。两个版本各自导出，不能直接切换同一工作目录。

需要 Linux x86-64、完整 CUDA Toolkit、Python 3.12、Rust、四卡双向 CUDA P2P 和支持硬链接的本地 SSD。**普通 24 GB 显卡不适用。** 全部放在本机时建议预留 1.2 TiB 存储和至少 256 GiB 主机内存。先完成[四卡主机准备](QUICKSTART.md#准备主机)。[四卡配方与验收](sm89-hy4-flash/docs/HY41_TP4.md)列出了各阶段的检查项。

```bash
git clone https://github.com/bluewowo/flare-hy4flash-sm89.git
cd flare-hy4flash-sm89
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash sm89-hy4-flash/hy41-tp4-tuned.sh up "$HOME/hy41-tp4-tuned"
```

已有完整的官方 BF16 快照时，用以下命令替换最后一行。每个用户自动生成自己的发布者和签名密钥，无需下载作者的私钥、预制核心或 GitHub 令牌。

```bash
bash sm89-hy4-flash/hy41-tp4-tuned.sh up "$HOME/hy41-tp4-tuned" /models/Hy4.1-flash
```

首次运行包含约 410 GiB 下载、CPU 转换和四卡编译。请保留 `.git`，将工作目录放在仓库外。重启只需执行 `bash sm89-hy4-flash/hy41-tp4-tuned.sh serve "$HOME/hy41-tp4-tuned"`。首次构建和重启保持相同的显卡顺序。

## Hy4.1 四卡性能实测

### 4096 优化版

4 × RTX 4090 48 GB，固定两枚 DFly2.1 草稿。冷输入 600,458 token，首字 55.693 秒，折合 10,781.5 tok/s。长文检索与随后的短问均通过。以下为不同问题、每路生成 512 token 的整批吞吐，含首字等待。

| 同时在跑的请求数 | 1 | 2 | 4 | 6 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 合计 tok/s | 180.1 | 289.7 | 418.5 | 531.1 | 579.9、618.3 |

八路测了两次，其余各一次。吞吐受负载、草稿接受率和硬件影响。[实现、适用范围与验证方法](sm89-hy4-flash/docs/HY41_TP4.md#4096-优化版)

### 8192 原版

以下为一台四卡 48 GB RTX 4090 主机的 Hy4.1 实测。采用 **8192 分块、DFly2.1 固定两枚草稿、八路文本并发、一路图像编码**。使用 FP8 E4M3 路由专家与 K128 FP32 尺度。主机内存承载 Engram 和前缀缓存，活跃 KV 留在显存中。

| 冷输入 | 首 token 等待 | 有效预填充 |
| ---: | ---: | ---: |
| 33,305 | 2.525 秒 | 13,189 tok/s |
| 66,555 | 5.041 秒 | 13,203 tok/s |
| 133,058 | 10.080 秒 | **13,200 tok/s** |
| 220,456 | 17.383 秒 | 12,683 tok/s |
| 493,808 | 43.454 秒 | 11,364 tok/s |

| 生成负载 | 合计吞吐 | 首 token 等待中位数 |
| --- | ---: | ---: |
| 单路 | 173.9 tok/s | 48.9 ms |
| 四路 | 419.0 tok/s | 69.8 ms |
| 八路 | **601.9 tok/s** | 54.4 ms |

预填充按未命中输入数除以首 token 等待时间计算，每个长度一次。生成使用不同问题，`no_think`、温度 0、每路 512 token，计入首 token 等待。八路数值是合计吞吐。实测可用 **501,760 token 共享 KV**，输入和输出都占用空间。不同卡的可用显存、互联和负载会影响结果。[测量方法和边界](sm89-hy4-flash/docs/HY41_TP4.md#性能与边界)

## 发送第一条请求

在同一台机器另开终端。默认仅监听 `127.0.0.1:8075`。

```bash
curl -fsS http://127.0.0.1:8075/v1/models
curl -fsS http://127.0.0.1:8075/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Hy4-Flash","messages":[{"role":"user","content":"只回复整数，47+36等于多少？"}],"chat_template_kwargs":{"reasoning_effort":"no_think"},"temperature":0,"max_tokens":48}'
```

应返回 `83`。四卡用户在仓库根目录运行以下验收命令，确认 `C=8 active_peak=8`、红蓝单图、工具参数和长文检索通过。在空闲服务上运行，避免干扰已有会话。

```bash
bash sm89-hy4-flash/hy41-tp4-tuned.sh check "$HOME/hy41-tp4-tuned"
bash sm89-hy4-flash/hy41-tp4-tuned.sh bench "$HOME/hy41-tp4-tuned"
```

工具调用时，如果模型把函数参数写进普通正文，可启用 [Hy4.1 工具格式提示](sm89-hy4-flash/docs/HY41_TP4.md#工具格式提示)。按请求启用，无需重建核心。

## Hy4-Flash 双卡及四卡

Hy4 的两种配方均从 [腾讯官方 Hy4 FP8](https://huggingface.co/tencent/Hy4-flash-FP8) 获取原始权重。分别选择一个入口执行。它们默认占用同一端口，不能直接同时启动。

```bash
# Hy4 TP2，双卡 MXFP4
CUDA_VISIBLE_DEVICES=0,1 bash sm89-hy4-flash/tp2.sh up "$HOME/hy4-tp2"
```

```bash
# Hy4 TP4，四卡 FP8
CUDA_VISIBLE_DEVICES=0,1,2,3 bash sm89-hy4-flash/tp4.sh up "$HOME/hy4-tp4"
```

[Hy4 四卡配方](sm89-hy4-flash/docs/PART2_TP4_FP8.md) · [Hy4 双卡配方](sm89-hy4-flash/docs/PART1_TP2_MXFP4.md) · [Hy4 实测与调用示例](README.hy4.md) · [SM89 算子](sm89-hy4-flash/docs/SM89_ARCHITECTURE_AND_TUNING.md)

本仓库基于 [Hyperflare](README.upstream.md) 独立适配 SM89，提供源码和构建脚本。权重由用户按对应模型许可获取。[LICENSE](LICENSE) · [第三方声明](THIRD_PARTY_NOTICES.md)
