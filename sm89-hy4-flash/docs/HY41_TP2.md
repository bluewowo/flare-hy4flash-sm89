# Hy4.1-Flash 双卡 MXFP4 部署

[首页](../../README.md) · [四卡 FP8](../../QUICKSTART.md) · [Hy4 双卡](PART1_TP2_MXFP4.md) · [本地签名与排障](../../QUICKSTART.md#本地签名与排障)

两张 RTX 4090 48 GB，四路文本并发，一路视觉编码。预填充上限每块 4096 token，DFly2.1 每轮提议两枚草稿，由主模型验证。默认模型名 `Hy4-Flash`，接口地址 `http://127.0.0.1:8075/v1`。这里部署腾讯基础权重，不含外加方向向量、显卡资源切换程序或其他服务配置。

## 主机和权重

在 Linux x86-64 上按[主机准备](../../QUICKSTART.md#准备主机)安装 CUDA Toolkit、Rust、Python 3.12 和构建工具。双卡只检查两张卡和两个方向的 CUDA P2P。每卡总显存至少 47 GiB、导出时空闲至少 46 GiB。24 GB 版不适用。先检查 `nvidia-smi topo -m`，再用下面的 `gpu` 命令实测可访问性。脚本不会安装驱动或停止其他进程。

- [官方 BF16 快照](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash) 固定为 `8e12b6e426a4f7218dedde0b1669415dffda4445`，含 132 个权重分片，下载总量约 410.29 GiB。按文件字节数和索引检查，不能检出同长度的数据损坏。
- MXFP4 检查点约 150 GiB，另需导出核心、编译缓存和临时文件。建议全本地预留 1 TiB，源权重另放时本地预留 500 GiB。工作目录要支持硬链接，保留原始核心和优化核心，勿单独改写共享文件。
- 主机内存建议至少 256 GiB，最低容量未验证。Engram 表约 61 GiB，前缀缓存预算 64G，另有图像、词嵌入、草稿和构建开销。活跃 KV 在显存，64G 前缀缓存用于复用已有输入。
- 仅共享不可变的 Hy4.1 BF16 源目录。不要使用 Hy4 FP8、Hy4.1 INT4、GGUF、TP4 K128 检查点或其他人的签名文件。

## 首次部署

用同一普通用户执行，保留 Git 元数据。工作区、仓库和权重目录互不嵌套，工作区路径不要包含空格和冒号。物理卡可自行选择，保持相同可见顺序，脚本内部使用逻辑卡 0、1。

```bash
git clone https://github.com/bluewowo/flare-hy4flash-sm89.git
cd flare-hy4flash-sm89
export CUDA_HOME=/usr/local/cuda
export RUSTUP_TOOLCHAIN=1.94.1
export CUDA_VISIBLE_DEVICES=0,1
W="$HOME/hy41-tp2"
ENTRY=sm89-hy4-flash/hy41-tp2.sh
bash "$ENTRY" up "$W"
```

默认源目录是 `$W.bf16`。已有完整快照时将最后一行改为 `bash "$ENTRY" up "$W" /models/Hy4.1-flash`。传入显式路径时只读该目录。无需提前导出 TP4，也无需安装其他推理框架。

按步骤检查时，以下命令可替代 `up`。已有模型可跳过 `download`，将 `SRC` 改为已有目录。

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

`setup` 创建私有工作区，下载固定版本依赖，编译引擎和导出器，在本机生成开发签名密钥及配套公钥。私钥不用上传或向任何人索取。备份密钥对及信任状态。缺少原私钥时无法用同一身份重签，请恢复原密钥对或重新导出。已完成导出的工作区用 `serve` 重启。仅更新引擎见[运行时升级](../../QUICKSTART.md#仅升级运行时)。

## 转换与执行路径

1. [转换器](../hy41/convert.py) 在 CPU 上从 BF16 读取第 1 至 41 层的路由专家，每层 512 个。拆分 gate 和 up，连同 down 直接编码为 [MXFP4](../hy41/fp4/experts.py)。每 32 个元素共用 E8M0 尺度，两个 E2M1 值打包进一个字节。检查点中其余 46 个分片原样复制，4 张 Engram 表按 32 元素分组转 FP8。中断后使用同一源路径重跑，逐层检查已完成的文件。
2. `offline` 核对 91 个分片、2,136 个张量和 369 个抽样余弦值，每项须大于 0.98。用真实 DFly2.1 辅助参数和受控输入检查校正逻辑。MXFP4 有量化误差，抽样不能证明任务准确率与 BF16 一致。
3. [导出脚本](../hy41/fp4/export.sh) 固定 TP2、4 路、4096 分块、两枚草稿及 CSF 专家尺度压缩。路由专家走 SM89 MXFP4，稠密预填充按形状使用混合 FP8。导出完成先校验核心、部署及两个 rank 的签名，再做图优化。
4. [图优化](../hy41/fp4/optimize.py) 对比 DSA 索引内核输出，重叠视觉 DMA、共享专家和路由计算。把草稿的部分权重放进预填充临时区，大图写入后标记失效，验证前按需恢复。单路三行验证图对 42 层共 126 个 BF16 注意力矩阵做可逆重排，其他图使用前还原。构建阶段检查每个 warp 的例外值数量，布局不匹配时停止。
5. [双卡运行时](../patches/helios-hy41-tp2.patch) 保留 128、256、1024、4096 四种预填充图。短文本优先小图，独占长文本优先填满大图。已有合法候选能覆盖全部待验证请求时，优先用一次批处理完成。长文本后缀保留可选缓存切点。双卡和四卡都在各自 CUDA 上下文分配 Engram 就绪标记。
6. 修改图后同步更新部署清单、rank 与文件定位信息，使用本机密钥重新签名。启动前核对签名、图、放置表和本机公钥。保留 `--memory-limit=-1110M` 显存余量。不要把这个放置表用于原始导出或另一版核心。

## 验收与故障定位

在仓库根目录打开第二个终端，使用相同端口。只在服务空闲时运行基准。

```bash
curl -fsS http://127.0.0.1:8075/v1/models
bash sm89-hy4-flash/hy41-tp2.sh bench "$HOME/hy41-tp2"
```

核对 `max_concurrency=4`、`prefill_chunk_size=4096` 和实际 `max_model_len`。检查 `C=4 active_peak=4`、算术、红蓝单图、工具参数与长文检索。正常停止可在前台按 Ctrl+C，确认显存释放后再启动。局域网部署使用 `FLARE_HOST` 指定可信内网地址，用 `FLARE_PORT` 改端口，并由受控网关限制访问。

| 两张 48 GB RTX 4090 参考数据 | 实测 |
| --- | ---: |
| 共享窗口 | 389,888 token |
| 32,818 / 131,122 token 冷预填充 | 9,818 / 9,981 token/s |
| 单路混合题解码 | 139.44 token/s |
| 四路混合题合计 | 278.4 token/s |

参考数据来自基础权重的双卡部署。单路为四道不同问题各 512 token，排除首段等待，四路为每路 384 token，按整组墙钟计时。温度 0.3，种子 550，关闭思考。此处的测量口径与 `bench` 功能验收不同。窗口由所有请求的输入与输出共享，显存、互联和提示都会影响结果。

- `Wrong recipe` 表示工作区属于其他配方。请换空目录，保留原目录。
- 缺失分片或文件大小不符时，检查源路径和修订。已有错误文件不会被自动覆盖。
- `check` 只做离线检查。布局或签名不匹配时不要改摘要或跳过检查，先核对引擎和核心所属工作区。
- 工具调用提示按请求选择，参见[工具格式提示](HY41_TP4.md#工具格式提示)。它不会修改模型权重。
