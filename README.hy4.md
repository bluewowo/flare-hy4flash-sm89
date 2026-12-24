# Hy4-Flash on Hyperflare · 四卡 FP8 与双卡 MXFP4

从腾讯官方 FP8 权重开始，一条命令完成转换、SM89 内核编译、导出、签名和启动。两套配方都支持图片输入、工具调用和流式输出。

| 选择 | 显卡 | 路由专家 | 并发上限 | 部署入口 |
| --- | --- | --- | --- | --- |
| TP4 | 4 × RTX 4090 48 GB | MXFP8 | 文本 8 路，视觉编码 1 路 | [四卡部署](QUICKSTART.hy4.md) · [完整配方](sm89-hy4-flash/docs/PART2_TP4_FP8.md) |
| TP2 | 2 × RTX 4090 48 GB | MXFP4 | 文本 4 路，视觉编码 1 路 | [双卡部署与完整配方](sm89-hy4-flash/docs/PART1_TP2_MXFP4.md) |

**两套配方都在本机生成自己的签名密钥。** 可以共用原始权重目录，请分别创建私有工作目录。无需作者私钥、预制核心或 GitHub 访问令牌。

## TP4 八路实测

[快速部署](QUICKSTART.hy4.md) · [完整配方与补丁](sm89-hy4-flash/docs/PART2_TP4_FP8.md) · [性能实测](#性能实测) · [签名与排障](sm89-hy4-flash/docs/PART2_TP4_FP8.md#本机签名和信任) · [腾讯原始权重](https://huggingface.co/tencent/Hy4-flash-FP8/tree/c658d020bd502f2d388328caf73dbda42668de54)

| 单机实测 | 结果 | 测量条件 |
| --- | ---: | --- |
| 单路输出 | **197.1–200.9 tok/s** | 单请求生成 512 token，含首 token 等待 |
| 八路合计输出 | **620.8–639.7 tok/s** | 同时活跃 8 路，每路生成 512 token |
| 长文预填充 | **13,231 tok/s** | 单路输入 133,054 token，首 token 等待 10.06 秒 |
| GPU 共享 KV 池 | **636,160 token** | 全部请求共享，实际容量随可用显存变化 |

> **先确认显卡规格。** 这套配方需要每张卡有 48 GB 显存，四卡之间支持双向 CUDA P2P。普通 24 GB 版 RTX 4090 无法运行此配置。八并发指文本生成，视觉编码每次处理一路。

## 从原始权重启动 TP4

准备 Linux x86-64、NVIDIA 驱动、完整 CUDA Toolkit、Python 3.12 和 Rust。建议预留至少 256 GiB 主机内存和 1 TiB 可用 SSD 空间。首次部署请先看 [Ubuntu 环境准备和硬件检查](QUICKSTART.hy4.md#准备主机)。

```bash
git clone https://github.com/bluewowo/flare-hy4flash-sm89.git
cd flare-hy4flash-sm89
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash sm89-hy4-flash/tp4.sh up "$HOME/hy4-tp4"
```

已有完整的腾讯 FP8 原始目录时，用下面这条命令替换最后一行，省去重复下载。

```bash
bash sm89-hy4-flash/tp4.sh up "$HOME/hy4-tp4" /models/Hy4-flash-FP8
```

`$HOME/hy4-tp4` 存放本机密钥、编译缓存、转换检查点和运行核心。首次启动让脚本在仓库外创建该目录。构建会占用四张卡，编译前向计算时可能数十分钟没有新日志。[如何查看进度和恢复构建](QUICKSTART.hy4.md#判断构建进度)

## 两张卡启动 TP2

完成[主机准备](QUICKSTART.hy4.md#准备主机)并进入同一仓库根目录。只运行下面的双卡命令即可。已有权重时在末尾追加原始目录路径。切换服务前先停止占用同一端口或显卡的实例。

```bash
export CUDA_VISIBLE_DEVICES=0,1
bash sm89-hy4-flash/tp2.sh up "$HOME/hy4-tp2"
```

[双卡手册](sm89-hy4-flash/docs/PART1_TP2_MXFP4.md)列出了分步构建、四路并发测试和重启命令。通用 TP2 入口不需要额外的视觉预取套件。

双卡从原始权重导出后，移走私钥再启动，实测共享 KV 池 **389,888 token**，单路 **152.1 tok/s**，四路合计 **372.7 tok/s**。在空闲服务上另开终端执行以下命令，确认 `C=4 active_peak=4`。

```bash
bash sm89-hy4-flash/tp2.sh check "$HOME/hy4-tp2"
bash sm89-hy4-flash/tp2.sh bench "$HOME/hy4-tp2"
```

## 发送第一条请求

服务默认监听 `127.0.0.1:8075`。在同一台机器另开终端，使用 OpenAI 兼容的 Chat Completions 接口。

```bash
curl -fsS http://127.0.0.1:8075/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Hy4-Flash",
    "messages": [{"role": "user", "content": "只回复整数，47+36等于多少？"}],
    "chat_template_kwargs": {"reasoning_effort": "no_think"},
    "temperature": 0,
    "max_tokens": 48
  }'
```

检查返回的 `choices[0].message.content` 是否包含 `83`。接入客户端时，Base URL 填 `http://127.0.0.1:8075/v1`，模型名填 `Hy4-Flash`。

## 验证八路同时生成

在仓库根目录执行。运行压测前请让服务空闲。

```bash
bash sm89-hy4-flash/tp4.sh check "$HOME/hy4-tp4"
bash sm89-hy4-flash/tp4.sh bench "$HOME/hy4-tp4"
```

`check` 校验本机签名和计算图规格。`bench` 发送不同问题，采样服务端活跃槽位，同时检查 High 算术、红蓝单图和工具调用参数。验收时看 **`C=8 active_peak=8`**，它说明服务端实际同时接纳了八个请求。下面是其中一次运行的输出。

```text
C=8 active_peak=8 total=4096 wall=6.598s aggregate=620.8 tok/s median_TTFT=56.4 ms
```

在服务终端按 Ctrl+C 停止。重启时保持原来的 GPU 顺序，直接加载已签名的核心。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash sm89-hy4-flash/tp4.sh serve "$HOME/hy4-tp4"
```

## 性能实测

以下为 TP4 数据。双卡数据见[TP2 基准](sm89-hy4-flash/docs/PART1_TP2_MXFP4.md#双卡验收实测)。

同一台四卡主机，两轮短文本流式请求。各路使用不同问题，第二轮重复第一轮的提示。设置为 `no_think`、温度 0，每路上限 512 token。合计吞吐按所有请求输出的 token 总数除以整批耗时计算。

| 活跃请求 | 首轮合计 tok/s | 第二轮合计 tok/s | 首轮整批耗时 | 首轮首 token 延迟中位数 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 197.1 | 200.9 | 2.598 秒 | 56.9 ms |
| 4 | 438.6 | 457.8 | 4.669 秒 | 101.8 ms |
| 8 | 620.8 | 639.7 | 6.598 秒 | 56.4 ms |

另一次[四卡重新签名验收](sm89-hy4-flash/docs/PART2_TP4_FP8.md)在不含私钥的目录启动，实测八路合计 613.9 tok/s，活跃峰值为 8。

首轮从四路增加到八路，合计吞吐提高 **41.5%**。每路平均分到的吞吐随并发增加而降低。重视单次响应速度时，可在客户端限制同时发出的请求数。

### 长文检索与预填充

在随机日志中间插入唯一核对码，要求模型仅返回该码。有效预填充速度按输入 token 数除以首 token 等待时间计算。

| 实际输入 token | 缓存命中 token | 首 token 等待 | 有效预填充 tok/s | 检索 |
| ---: | ---: | ---: | ---: | --- |
| 13,354 | 0 | 1.07 秒 | 12,499 | 命中 |
| 33,304 | 0 | 2.51 秒 | 13,289 | 命中 |
| 66,554 | 0 | 4.95 秒 | 13,438 | 命中 |
| 133,054 | 14 | 10.06 秒 | 13,231 | 命中 |
| 220,454 | 14 | 17.15 秒 | 12,855 | 命中 |

```bash
TP4_BENCH_LONG=1 bash sm89-hy4-flash/tp4.sh bench "$HOME/hy4-tp4"
```

完整导出实测使用本地官方 FP8 分片。自动下载入口、第二台独立主机、满窗口和八路同时输入超长材料尚未完成端到端验证。具体吞吐取决于显卡固件、PCIe 拓扑、内核选择、提示内容和草稿接受率。

## 四卡配方做了什么

| 环节 | 具体做法 |
| --- | --- |
| 权重转换 | 将 41 层路由专家从块 FP8 转为每 32 个元素一组的 MXFP8，按重建误差选择尺度。四张 Engram 表放在主机内存。转换存在量化误差。 |
| 预填充 | 使用 8,192 token 分块、SM89 稠密投影和 MoE FP8 内核，并将 DSA 稀疏注意力索引计算改为常驻执行。 |
| 解码 | 四卡张量并行，DFly2 每轮最多提出两枚草稿。为 1、2、4、6、8 路分别导出验证图，单路验证时重叠执行可独立计算的分支。 |
| 显存 | 根据每个分片的实际地址映射词嵌入和视觉权重，视觉计算通过双缓冲预取。默认另设 64G 主机前缀缓存。 |
| 签名 | 每台机器自行生成 Ed25519 密钥，优化前后分别验证核心、部署和四个分片的六份签名。无需作者私钥或预制核心。 |

## 文档与源码

- [从空白主机到首个请求](QUICKSTART.hy4.md) · [完整补丁、固定版本和故障恢复](sm89-hy4-flash/docs/PART2_TP4_FP8.md)
- [四卡入口](sm89-hy4-flash/tp4.sh) · [双卡入口](sm89-hy4-flash/tp2.sh) · [转换与导出](sm89-hy4-flash/scripts/tp4.py) · [计算图优化](sm89-hy4-flash/scripts/optimize_tp4_core.py) · [验收脚本](sm89-hy4-flash/scripts/bench_tp4.py)
- [SM89 算子移植原理](sm89-hy4-flash/docs/SM89_ARCHITECTURE_AND_TUNING.md) · [FP8 预填充优化](sm89-hy4-flash/docs/SM89_UNLOCK_660TF_TUNING.md)
- [双卡 MXFP4 独立配方](sm89-hy4-flash/docs/PART1_TP2_MXFP4.md) · [TP4 四路版本快照](https://github.com/bluewowo/flare-hy4flash-sm89/tree/c5e638c4d0358c8a53dc64ec91181d6bd48ba24f)

本项目基于 [NVIDIA Hyperflare](README.upstream.md) 独立适配 SM89。仓库提供源码和配方，详见 [LICENSE](LICENSE) 和 [第三方声明](THIRD_PARTY_NOTICES.md)。模型权重由使用者按[腾讯模型仓库](https://huggingface.co/tencent/Hy4-flash-FP8)的许可获取。请勿公开本机工作目录、私钥或下载凭证。
