# Qwen4-35B-A3B 本地推理服务

本目录把 `models/` 里的 Qwen4-35B-A3B `UD-IQ3_XXS` 两片 GGUF 跑成一个只监听本机、需要 API key 的 OpenAI 兼容接口。

## 接口

- Base URL：`http://127.0.0.1:8080/v1`
- 模型名：`qwen4-35b-a3b`
- 鉴权：`Authorization: Bearer <key>`
- Key 文件：`config/api_keys.txt`（权限 600，内容不进入日志或命令行参数）
- Key 格式：恰好 64 个十六进制字符，文件末尾没有换行；不要加 `Bearer ` 前缀、引号或 `sk-` 前缀
- 查看 key：`./scripts/qwen4ctl key`
- 未带 key 或 key 错误时，`/v1/models` 返回 HTTP 401；带正确 key 返回 200。
- 服务只绑定 `127.0.0.1`，没有 Web UI，也没有对其他网卡开放。

给 harness 的配置通常是：

```yaml
base_url: http://127.0.0.1:8080/v1
model: qwen4-35b-a3b
api_key: <运行 ./scripts/qwen4ctl key 得到的值>
stream: true
max_concurrency: 1
timeout_seconds: 7200
```

harness 需要支持 OpenAI Chat Completions 的 `tools` 字段。服务是单槽位，多个请求会排队；不要把 harness 的并发设成大于 1，长提示的首个请求要给足超时时间。

## 从仓库重新搭建

Git 仓库只保存脚本和配置模板，**不包含** `models/`、`runtime/`、`config/qwen4.env`、`config/api_keys.txt` 和 `test/`。从 GitHub 克隆后需要先准备这些本机文件。systemd 单元假设仓库位于 `~/Qwen4-35B-A3B-deployment`；如果放在其他目录，需要同步修改 `systemd/qwen4.service` 里的路径。

1. 克隆仓库并创建目录：

   ```bash
   git clone https://github.com/LazyCharles07/qwen4-35b-a3b-deployment.git \
     ~/Qwen4-35B-A3B-deployment
   cd ~/Qwen4-35B-A3B-deployment
   mkdir -p models runtime/llama/cuda runtime/downloads
   ```

2. 从 [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) 下载以下文件到 `models/`：

   - `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf`
   - `Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf`
   - `mmproj-BF16.gguf`

3. 准备运行时。从 [llama.cpp b13327](https://github.com/ggml-org/llama.cpp/releases/tag/b13327) 下载 Ubuntu CUDA 13.5 x64 的两个包并解压：

   ```bash
   # 文件放在 runtime/downloads/
   tar -xzf runtime/downloads/llama-b13327-bin-ubuntu-cuda-13.5-x64.tar.gz \
     -C runtime/llama --strip-components=1
   tar -xzf runtime/downloads/cudart-llama-b13327-bin-ubuntu-cuda-13.5-x64.tar.gz \
     -C runtime/llama/cuda --strip-components=1
   ```

   WebP 图片解码依赖 `ffmpeg` 和 `ffprobe`：

   ```bash
   conda create -y -p runtime/ffmpeg -c conda-forge --override-channels ffmpeg
   ```

4. 准备本机配置和密钥：

   ```bash
   cp config/qwen4.env.example config/qwen4.env
   chmod 600 config/qwen4.env
   # 编辑 config/qwen4.env，把 MODEL_MAIN、MODEL_SHARD、MMPROJ、API_KEY_FILE 改成当前机器的路径
   umask 077
   openssl rand -hex 32 | tr -d '\n' > config/api_keys.txt
   ```

5. 启动并检查：`./scripts/qwen4ctl start`，然后 `./scripts/qwen4ctl test`。

## 启动与检查

```bash
cd ~/Qwen4-35B-A3B-deployment

./scripts/qwen4ctl start       # 启动并等到 /health 就绪
./scripts/qwen4ctl test        # 测鉴权、对话、流式、工具调用和多轮工具结果
./scripts/qwen4ctl status      # 服务状态、进程内存、显存和健康检查
./scripts/qwen4ctl logs        # 跟踪日志
./scripts/qwen4ctl stop        # 停止并释放模型内存
```

服务是用户级 systemd 单元，**不会随登录自动启动**；需要时用 `qwen4ctl start`，不用时 `stop`。这样可以避免模型在浏览器或其他程序占内存时被启动。

手工调用示例：

```bash
KEY="$(./scripts/qwen4ctl key)"

curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Reply with exactly one word: pong"}],
    "max_tokens": 32
  }'
```

## 当前部署

| 项目 | 配置 |
|---|---|
| 模型 | `Qwen4-35B-A3B-UD-IQ3_XXS-00001/00002-of-00002.gguf` |
| 运行时 | llama.cpp build 13327，预编译 Ubuntu CUDA 13.5 包 |
| 显存 | RTX 5060 Laptop 8 GB，显示由核显负责 |
| CPU / 内存 | Ryzen 9 9955HX，16 核 32 线程 / 15.3 GiB 内存 |
| 上下文 / 输出 | 共享 102400 tokens（100K，上下文和输出合计），ZCode 最大输出上限 102400；单槽位，q8_0 K/V，Flash Attention 开启 |
| 专家分配 | `--n-cpu-moe 32`（共 41 层，前 32 层专家在内存，9 层在 GPU） |
| 加载方式 | `mmap` + `lazy-mode on`，engram 表从 NVMe 按需读取 |
| 线程 | 14 个 CPU 线程 |
| 视觉 | 已启用：`models/mmproj-BF16.gguf`，投影器在 CPU 上运行；WebP 由项目内 ffmpeg 解码 |
| 思考模式 | 开启，强度 high；适配 ZCode 默认发送的 `reasoning_effort=high` |

Qwen4-35B-A3B 的 engram 表不常驻；主权重约 17.2 GB，其中专家大约 14.6 GB。当前 16 GB 内存无法把全部专家放进内存，所以必须把一部分专家放到 GPU。`config/qwen4.env` 里的 `N_CPU_MOE=32` 是在 100K 上下文下实测后选的值：31 层在 100K 下显存余量不足 0.5 GB，32 层可留出约 0.7–0.8 GB；再大则会增加内存/换页压力。不要套用“全部专家放 CPU”或再加一份较大的 `--moe-cache-mib`，那会超出本机内存。

## 实测结果

在桌面、`ZCode` 和浏览器仍占用内存的情况下测得：

- 启动约 10 秒；100K 上下文和 14 线程均已按配置加载。
- 显存：加载后约 6.9 GB；处理图片后约 7.0 GB（总 8 GB），余量约 0.7–0.8 GB。
- 进程 RSS：加载后约 9.9 GB，长提示处理后约 11.4 GB（包含 mmap 文件页，其中一部分可回收）。
- 1,931 token 提示的预填充：约 4.5 秒，约 433 tok/s。
- 解码：约 29–31 tok/s。
- 工具调用：`get_weather({"city":"Paris"})` 约 5 秒返回；带工具结果的多轮续答可用。
- 流式输出可用；未鉴权请求返回 401。
- 加载后系统 swap 有上升，原因是本机桌面和其他应用仍在运行；`qwen4ctl start` 会在可用内存偏低时给出警告。

## 内存不足时

`UD-IQ3_XXS` 在 16 GB 内存的机器上余量很小。启动前尽量关闭浏览器、视频、其他 Electron 应用和不需要的 IDE；最好用终端型 harness。只开终端时内存最宽裕。

启动前检查：

```bash
./scripts/qwen4ctl preflight
```

如果启动或生成失败：

1. 先关闭占内存的程序，再 `./scripts/qwen4ctl restart`。
2. 显存不足时，把 `config/qwen4.env` 的 `N_CPU_MOE` 加 1 或 2（多留一层专家在内存），重启。
3. 内存/换页严重时，不要继续加 `N_CPU_MOE`；先把 `CTX_SIZE` 降到 32768 或 16384，或关闭占用内存的程序。若仍不行，回退到 `UD-IQ2_XXS` 并重新调参。
4. 不要通过增加 swap 来硬撑：专家页被换出后每个 token 都会读盘，decode 会明显变慢。

反过来，如果确认内存充足、显存还有余量，可以每次把 `N_CPU_MOE` 减 1，观察显存是否还能稳定容纳；当前 `32` 已只留出约 0.7–0.8 GB 显存余量，不建议再减。

## 图片请求被拒绝

llama.cpp 内置解码器不支持 WebP，ZCode 的截图/附件常以 WebP 发送，因此需要 `ffmpeg` 和 `ffprobe` 在服务的 `PATH` 中。项目已把一份独立 ffmpeg 装在 `runtime/ffmpeg/`，`scripts/serve.sh` 会自动把它加入 PATH。

如果图片请求返回 HTTP 400 `Failed to load image or audio file`，先检查：

```bash
./runtime/ffmpeg/bin/ffprobe -version
./scripts/qwen4ctl logs
```

日志里出现 `failed to launch ffprobe` 或 `failed to decode webp buffer`，说明 ffmpeg 没被服务找到，确认 `runtime/ffmpeg/bin/` 完整后重启服务。PNG/JPEG 不依赖 ffmpeg。

## 行为说明与限制

- 默认开启思考模式（`REASONING=on`、`REASONING_EFFORT=high`），因为 ZCode 会发送 `reasoning_effort=high`；服务端若设为 `off`，会与之冲突并返回 500。思考模式会增加输出 token、延迟和上下文占用。
- Qwen4 模板支持四档 `reasoning_effort`：`off`、`low`、`high`、`xhigh`。ZCode 的 `Qwen4 local` 模型已声明这四档，默认 `high`；`off` 用于快速回答，`xhigh` 更慢、更耗输出 token。改档位后 ZCode 会按请求发送，无需重启模型服务。
- 上下文上限是 100K，不是模型的 1M 原生上限；上下文和输出共用这 100K，例如输入已占 40K 时就只剩约 60K 输出。超出后不会自动截断，harness 应自行压缩历史。100K 已经让 8 GB 显存非常紧张，不建议继续增加。
- 视觉已启用，但投影器放在 CPU 上，以适应 8 GB 显存；单张图测试可用，更多图片或同时开长上下文时需要重新确认内存。ZCode 也需要完全重启后才能显示图片输入。
- 没有启用 MTP 投机解码。当前瓶颈主要是内存和长提示预填充；启用前需要重新确认内存。
- 模型是 3-bit 动态量化（Unsloth 评测约为 BF16 准确率的 94.8%），工具调用已做基本验证，但不能保证每个复杂 agent 任务都与全精度一致。

## 文件

| 路径 | 用途 |
|---|---|
| `config/qwen4.env` | 当前生效配置；改参数后 `qwen4ctl restart` |
| `config/qwen4.env.example` | 配置模板 |
| `config/api_keys.txt` | 本地 API key，权限 600；不要提交或外传 |
| `scripts/serve.sh` | 组装参数并启动 llama-server |
| `scripts/preflight.sh` | 启动前检查模型、key、端口、内存、显存和磁盘 |
| `scripts/qwen4ctl` | 启停、状态、日志、测试、查看 URL/key |
| `scripts/verify_api.py` | 鉴权、模型列表、对话、流式、工具调用验收 |
| `systemd/qwen4.service` | 用户级 systemd 服务单元 |
| `runtime/llama/` | llama.cpp 预编译程序和 CUDA 运行库 |
| `runtime/ffmpeg/` | ffmpeg/ffprobe，供 llama.cpp 解码 WebP 图片 |
| `models/` | Qwen4-35B-A3B IQ3_XXS 两个 GGUF 分片 |

轮换 API key：

```bash
umask 077
openssl rand -hex 32 | tr -d '\n' > config/api_keys.txt
./scripts/qwen4ctl restart
```

更新 harness 中的 key，再运行 `./scripts/qwen4ctl test`。
