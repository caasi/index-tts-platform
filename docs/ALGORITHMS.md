# 算法与代码地图

## 1.5：句段流式

`sentence_frontend.py` 提供通用标点切分和显式发音标记处理；`sentence_stream.py` 对每句调用 GPT 与 BigVGAN，完成一段后直接交付 PCM，不注入固定尾静音。

这种方式的首包等待取决于首句长度，并不是声学 Token 级增量生成。vLLM GPT 加速能力来自上游；本发行版提供通用适配和统一测量入口。

预处理不包含组织、产品、人物或行业专用词表。`first_sentence_limit` 仅为旧配置兼容参数，不代表每五个字切一次。原 tokenizer 的分句方法保留，不声称旧部署前端逐项等价。

## 2：从前缀重解码到缓存增量

主要实现：

- `sources/index-tts-vllm/indextts/streaming.py`：分块门槛、Mel 窗口计划、缓存、PCM 暂扣与交叉淡化。
- `sources/index-tts-vllm/indextts/infer_vllm_v2.py`：`stream_infer`、`_decode_stream_prefix`、`_vocode_incremental`。
- 同目录 `test/test_streaming.py`、`test/test_infer_streaming.py`、`test/test_speaker_cache.py`：相应回归测试。

基础流式路径累计 GPT 声学 Token，每新增一批 Token 解码当前前缀，只交付新增的稳定音频，暂扣尾部等待更多上下文；最后一次解码交付尾音。PCM 边界采用等功率混合，这是边界处理策略，不保证任意波形都不会发生能量或音色变化。

优化路径保留完整说话人参考，把历史生成 Mel 的尾部拼入 CFM 条件；每轮新生成边界重做区和新增区。默认上下文 128 帧、重做 16 帧，BigVGAN 使用 16 帧左边界上下文，PCM 暂扣 8 帧。已有 Mel 和波形前缀从缓存复用。

只在首轮使用 10 步扩散，后续轮次使用 25 步；参考音频特征使用有容量限制的缓存。配置中的 20 Token 是触发门槛，实际解码可能吸收更多已到达 Token。

这些改动减少长前缀的重复扩散和声码工作。GPT forward、条件编码、完整参考上下文和缓存复制仍然有成本，不能据此宣称整条管线严格线性或内存恒定。

## 2.5：请求隔离的有界窗口适配

主要实现位于 `sources/index-tts-2.5-vllm-omni/`：

- `vllm_omni/model_executor/models/indextts2/indextts2_s2mel_decoder.py`：窗口计划、条件打包、Mel 重建、窗口声码、状态提交、PCM 切片。
- `vllm_omni/model_executor/stage_input_processors/indextts2.py`：阶段间流式载荷。
- `vllm_omni/entrypoints/openai/serving_speech.py`：语音流、语义分段、结束与取消处理。
- `vllm_omni/deploy/indextts2_5_streaming_index2_aligned.yaml`：平台默认参数。

每个请求独立保存解码状态，并核验时长因子、随机种子和参考长度等元信息。新请求的首块与持续请求可能进入同一调度批次，因此按 10/25 步再分组，避免把整个批次误用一个扩散步数；结束或取消后清理状态。

基础 CFM 分组与 vLLM-Omni 调度来自上游。本地扩展包括有界窗口状态及其流式对接、首块步数隔离和 PCM 策略适配；不把整个批处理框架归为新增贡献。

保留配置：

| 配置 | 用途 |
| --- | --- |
| `indextts2_5_streaming_index2_aligned.yaml` | 默认增量参数，与 2 的策略对照 |
| `indextts2_5_streaming.yaml` | 累计前缀流式路径 |
| `indextts2_5_streaming_fast.yaml` / `fast_concurrent.yaml` | 历史快速路径及并发配置 |
| `indextts2_5_quality_segment.yaml` | 按语义分段完整解码的另一种取舍 |

不同配置改变分块、精度、调度或解码策略；比较时必须同时记录配置与源码指纹。

## 建议的消融

同模型、同输入、同参考、同声学 Token 序列，分别比较全前缀解码与缓存增量，再单独比较首块 25/10 步。显式记录 Token 序列或哈希；相同音频长度或相同请求序号本身不能证明 Token 完全相同。

报告首 PCM 延迟、全部生成时间、RTF、块到达间隔、预缓冲需求、GPU 内存和失败数；质量方面保留人工试听并增加频域、内容和音色评测。不要把仅聚合流式块的 `stream=false` 当成原生一次性解码基线。
