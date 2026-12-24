# Hy4-Flash FP8 · 四张 RTX 4090 48 GB · TP4 八并发

在一台 Linux 主机上，从 [腾讯 Hy4-Flash FP8](https://huggingface.co/tencent/Hy4-flash-FP8/tree/c658d020bd502f2d388328caf73dbda42668de54) 导出带视觉和 DFly2 的 Flare 核心。四张卡共同运行一个模型，最多同时生成八路文本，视觉编码并发为一。八路共享 KV 容量。

**每张卡需要 48 GB 显存，四卡之间需要双向 CUDA P2P。** 普通 24 GB 版 4090 无法运行这套配置。建议准备 256 GiB 以上主机内存和 1 TiB 可用 SSD 空间。先按[主机准备](sm89-hy4-flash/docs/PART2_TP4_FP8.md#主机准备)安装 CUDA、Rust、Python 3.12 和系统构建工具。

## 一次构建并启动

```bash
git clone https://github.com/bluewowo/flare-hy4flash-sm89.git
cd flare-hy4flash-sm89
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash sm89-hy4-flash/tp4.sh up "$HOME/hy4-tp4"
```

有完整的官方 FP8 本地目录时，在命令末尾加上该目录，例如 `bash sm89-hy4-flash/tp4.sh up "$HOME/hy4-tp4" /models/Hy4-flash-FP8`。工作目录放在仓库外，首次使用时让脚本创建。请遵守模型许可证，按需配置自己的 Hugging Face 下载权限。

脚本构建运行时和导出器，应用固定版本补丁，转换权重，捕获四卡八路计算图，再按本机内存布局优化、重新签名、校验并启动服务。无需另行下载补丁、导入他人的核心或向作者索要私钥。密钥只保存在自己的工作目录。

## 验收和重启

在第二个终端进入同一个仓库。服务默认监听 `127.0.0.1:8075`。

```bash
curl -fsS http://127.0.0.1:8075/v1/models
bash sm89-hy4-flash/tp4.sh check "$HOME/hy4-tp4"
bash sm89-hy4-flash/tp4.sh bench "$HOME/hy4-tp4"
```

验收脚本发送不同题目的并发请求，从服务端指标确认 `C=8 active_peak=8`，并检查算术和两张单色图。请在空闲服务上运行。前台按 Ctrl+C 停止。重启用 `bash sm89-hy4-flash/tp4.sh serve "$HOME/hy4-tp4"`，保持相同的四张卡和顺序。局域网使用前先设置访问控制，再显式指定 `FLARE_HOST` 和 `FLARE_PORT`。

## 四卡实测

四张 48 GB RTX 4090 单机服务，两次短文本测试使用不同题目同时生成，每路上限 512 token。下表为包含首 token 等待的聚合吞吐，第二次复用了相同的短提示。

| 并发 | 首次运行 | 重复运行 | 观察到的同时活跃请求 |
| --- | ---: | ---: | ---: |
| 1 | 197.1 tok/s | 200.9 tok/s | 1 |
| 4 | 438.6 tok/s | 457.8 tok/s | 4 |
| 8 | 620.8 tok/s | 639.7 tok/s | 8 |

本机 GPU 共享 KV 池为 **636,160 token**。单路 13.3 万 token 输入首 token 约 10.06 秒，约 13,231 tok/s，含 14 token 前缀命中。实际吞吐受 P2P 拓扑、显卡固件、自动选核、提示和草稿接受率影响。详见[实测条件和限制](sm89-hy4-flash/docs/PART2_TP4_FP8.md#实测条件和限制)。

## 复现资料

- [完整部署、补丁清单、实测口径、签名和排障](sm89-hy4-flash/docs/PART2_TP4_FP8.md)
- [SM89 的算子移植](sm89-hy4-flash/docs/SM89_ARCHITECTURE_AND_TUNING.md)和[预填充优化](sm89-hy4-flash/docs/SM89_UNLOCK_660TF_TUNING.md)
- [历史双卡 MXFP4 资料](sm89-hy4-flash/docs/PART1_TP2_MXFP4.md)及[四并发版本快照](https://github.com/bluewowo/flare-hy4flash-sm89/tree/c5e638c)
- [上游 Hyperflare 说明](README.upstream.md)

本项目是独立的 SM89 适配。仓库分发代码和配方，模型权重及签名由部署者自行准备。
