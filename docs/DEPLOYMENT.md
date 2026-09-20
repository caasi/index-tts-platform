# 部署与协议

## 安装范围

本包包含推理源码和管理工具，不携带 Python 环境、模型、参考音频、编译工具链或系统共享库。发行验证覆盖 CPU 回归与源码结构，尚未验证空白 GPU 主机的完整安装。下面是明确依赖与入口的部署步骤，不是已验收的一键安装承诺。

建议使用 Linux 和分离环境。历史 1.5/2 环境为 Python 3.12、vLLM 0.16.0、PyTorch 2.9.1 + CUDA 12.8；2.5 为 Python 3.12、vLLM 0.28.0、PyTorch 2.13.0 + CUDA 13.0。驱动需兼容所选 PyTorch 构建。原生 2.5 项目的 `pyproject.toml` 面向另一套依赖，不能直接装进上述两个环境覆盖版本。

## 1.5 / 2 环境

在发行版根目录执行，先准备 Python 3.12、FFmpeg 共享库和适配的 CUDA 开发环境：

```bash
python3.12 -m venv envs/index-tts12
envs/index-tts12/bin/python -m pip install --upgrade pip
envs/index-tts12/bin/python -m pip install \
  -r sources/index-tts-vllm/requirements.txt \
  -c sources/index-tts-vllm/overrides.txt
envs/index-tts12/bin/python -m pip install \
  fastapi uvicorn soundfile pytest pytest-asyncio httpx
```

推理源码通过启动器的 `PYTHONPATH` 加载，无需把它安装成 Python 包。`torchcodec`、`torchaudio`、FFmpeg 之间需要兼容；只有 FFmpeg 可执行文件不一定满足 TorchCodec 的共享库要求。缺失的模型专用依赖按随包源码和上游说明安装，使用 `doctor` 检查导入；这里不把部分版本约束称为完整锁文件。

模型分别准备到 `models/1.5`、`models/2`，或在本地配置中指定已有目录。获取方式参见 [IndexTTS-vLLM 上游](https://github.com/Ksuriuri/index-tts-vllm)，使用对应版本的模型包，并保留其许可。目录应包含配置、分词器及各子模型权重；`doctor` 检查基础文件，真实加载仍需 `start`/`smoke`。

## 2.5 环境

先在独立环境中安装与本地驱动兼容的 vLLM 0.28.0，再安装本包的 vLLM-Omni，确保本地改造真正被使用：

```bash
python3.12 -m venv envs/index-tts25
envs/index-tts25/bin/python -m pip install --upgrade pip
envs/index-tts25/bin/python -m pip install 'vllm==0.28.0'
envs/index-tts25/bin/python -m pip install \
  -e './sources/index-tts-2.5-vllm-omni[indextts2]'
envs/index-tts25/bin/python -m pip install pytest pytest-asyncio
```

本包无历史 Git 元数据，Omni 使用带本地标识的版本回退 `0.28.0+indextts.platform`。依赖清单随源码保留；不要用重新安装 PyPI 的 Omni 覆盖本地实现。

准备 [IndexTeam/IndexTTS-2.5](https://huggingface.co/IndexTeam/IndexTTS-2.5) 模型包到 `models/2.5`。加载器支持模型包内嵌套 `checkpoints/` 布局。源码辅助模块来自随包 `sources/index-tts-2.5-native`，启动器会把它加入搜索路径；不要求把整个原生项目和其依赖安装到 Omni 环境。

默认部署 YAML：`sources/index-tts-2.5-vllm-omni/vllm_omni/deploy/indextts2_5_streaming_index2_aligned.yaml`。其他流式策略见[算法说明](ALGORITHMS.md)。

## 源码外部辅助资源

原生源码中有两个二进制模型辅助文件被排除：`wav2vec2bert_stats.pt` 和 `bst.t7`。不是所有服务路径都会读取它们；需要相关路径时从固定上游准备，脚本按随包长度与 SHA256 校验，不执行下载内容：

```bash
python3 scripts/assets.py check
# 显式联网获取固定上游文件：
python3 scripts/assets.py fetch
# 或从自己下载的官方源码目录复制并校验：
python3 scripts/assets.py copy --from-tree /path/to/downloaded-upstream
```

下载后的目录是运行工作区，不再是纯源码发布树；重新打包前需要移走下载文件，发布审计会拒绝二进制资源。

## 本地配置

```bash
cp config.example.json config.local.json
export INDEX_TTS_CONFIG=config.local.json
```

编辑 `versions.<version>` 中的 `python`、`model` 和 `reference`。相对路径一律相对于本发行版根目录，不随执行命令的当前目录变化；也支持绝对路径和包含空格的路径。可选 `cuda_home` 指向本机 CUDA 工具链，`ffmpeg_lib` 指向 FFmpeg 共享库目录。

三个版本的参考音频都由部署者提供。没有默认声音、内网地址或隐式下载。启动器开启离线模型模式，首次模型下载和缓存准备应在启动前完成。

```bash
python3 ttsctl.py list
python3 ttsctl.py doctor 2
python3 ttsctl.py start 2
python3 ttsctl.py smoke 2
python3 ttsctl.py stop 2
```

`doctor` 校验路径、基础模型文件、依赖版本、CUDA 可用性、worker 导入和参考音频读取。`start` 拒绝已用端口或不足显存，只管理自己记录的进程。每版本生命周期使用独占锁；更换配置时需先停止旧实例，再启动。命令不会自动停止其他模型。

## 请求示例

下面的标准库客户端显式携带用户提供的参考音频，输出文件属于本地运行产物：

```python
import base64
import json
from pathlib import Path
import urllib.request

body = {
    'input': '你好，这是一个流式语音合成示例。',
    'stream': True,
    'stream_format': 'audio',
    'response_format': 'pcm',
    'speed': 1.0,
    'ref_audio': 'data:audio/wav;base64,' + base64.b64encode(
        Path('references/reference.wav').read_bytes()).decode(),
}
request = urllib.request.Request(
    'http://127.0.0.1:18201/v1/audio/speech',
    data=json.dumps(body).encode(),
    headers={'Content-Type': 'application/json'},
)
with urllib.request.urlopen(request, timeout=180) as response, open('output.pcm', 'wb') as out:
    while chunk := response.read(4096):
        out.write(chunk)
```

平台端口分别为 18151、18201、18251。PCM 为单声道、16bit、小端；1.5 是 24kHz，其余 22.05kHz。1.5/2 只接受 `speed=1.0`。整段返回用 `stream=false,response_format=wav`；2.5 默认仍是内部增量生成后聚合。

## 回归测试

管理层测试不需要任何模型或第三方包：

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```

模型路径测试需要相应推理环境，主要使用模拟模型或小张量。运行命令和已验证范围见 [VALIDATION.md](VALIDATION.md)。使用可写的 `NUMBA_CACHE_DIR`；TorchCodec 音频测试还需 FFmpeg 共享库。不要把“CPU 测试通过”当作模型权重加载或 GPU 出音通过。
