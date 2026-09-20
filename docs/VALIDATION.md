# 源码发行版验证

日期：2026-09-20。检查对象为重新整理后的源码目录，使用现有主机的 Python 推理环境；没有加载模型权重、启动推理服务或中断其他服务。这不是空白主机安装验收。

## 已执行

| 范围 | 结果 |
| --- | --- |
| 平台、前端、发布工具、资源校验、无 Git 打包版本 | 37 项 CPU 测试通过 |
| IndexTTS2 流式原语、GPT 流、增量解码、条件缓存、音频写入 | 52 项通过 |
| IndexTTS2 模拟 HTTP / WebSocket API | 18 项通过 |
| IndexTTS2.5 S2Mel、流式窗口、语义分段配置、阶段载荷 | 106 项通过 |
| IndexTTS2.5 配置、模拟语音接口、块传输、基准工具 | 399 项通过 |
| vLLM-Omni 无历史源码包版本 | `setup.py --version` 返回有效本地版本 |

上述五组共 **612 项测试通过**。模拟模型、张量级测试与接口测试不证明 GPU 音质、性能或完整依赖安装可用。

测试需要可写的 Numba 缓存目录，以及可访问的 FFmpeg 命令和共享库。模拟接口测试禁用 GPU 与模型联网下载；未因测试环境问题修改推理算法。部分上游依赖存在弃用提示，CPU-only 路径可能提示 NVML 不可用。

## 复现命令

管理层，发行版根目录：

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```

1.5/2 环境已安装后，进入 `sources/index-tts-vllm`，激活对应环境。确保 `ffmpeg` 位于 PATH，其共享库可找到，并设置可写的 `NUMBA_CACHE_DIR`：

```bash
python -m pytest -q \
  test/test_streaming.py test/test_gpt_streaming.py \
  test/test_infer_streaming.py test/test_speaker_cache.py \
  test/test_audio_utils.py test/test_api_streaming.py
```

2.5 环境，进入 `sources/index-tts-2.5-vllm-omni`：

```bash
python -m pytest -q \
  tests/model_executor/models/indextts2/test_s2mel_v2_5.py \
  tests/model_executor/models/indextts2/test_streaming.py \
  tests/model_executor/models/indextts2/test_quality_segment_recipe.py \
  tests/model_executor/stage_input_processors/test_indextts2.py
python -m pytest -q \
  tests/model_executor/models/indextts2/test_configuration_and_pipeline.py \
  tests/entrypoints/openai_api/test_serving_speech.py \
  tests/distributed/omni_connectors/test_chunk_transfer_adapter.py \
  tests/e2e/online_serving/test_indextts2_streaming_benchmark.py
```

## 未执行

- 空白操作系统或全新虚拟环境的全部依赖安装。
- 用户模型、辅助文件和参考音频的实际下载；下载器验证了本地校验和失败拒绝逻辑。
- 发布版 1.5 通用前端的 GPU 合成与听感验证。
- 2/2.5 的 GPU 合成、长稳、并发性能及新一轮质量消融。
- 未收录的其他 Omni 模型或应用功能的测试。

发布归档的文件摘要在包内 `SHA256SUMS`，源码审计、Python 语法检查与归档结果见交付的发布检查记录。
