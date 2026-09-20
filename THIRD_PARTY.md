# 来源、贡献与许可范围

该发行版保留固定源码快照与本地推理改造。算法能力与版权分别属于相应作者；文件出现在本目录，不代表由本项目原创，也不改变其许可。

| 目录 | 来源 | 快照与许可 |
| --- | --- | --- |
| `sources/index-tts-vllm` | [Ksuriuri/index-tts-vllm](https://github.com/Ksuriuri/index-tts-vllm)，基于 IndexTTS | 本地改造历史截止 `80f9a29766f86598b55c2c7c9bc664dba675c2d1`；保留 `LICENSE`、`INDEX_MODEL_LICENSE`、`DISCLAIMER`。该提交是 fork 快照，不宣称可从原始上游取得同一提交。 |
| `sources/index-tts-2.5-vllm-omni` | [vllm-project/vllm-omni](https://github.com/vllm-project/vllm-omni) | 基底 `a65e89cbd47fe7c9f39dba558200c0bc16a758f3` 加完整本地流式改造；保留 Apache-2.0 文件和源文件版权声明。 |
| `sources/index-tts-2.5-native` | [index-tts/index-tts](https://github.com/index-tts/index-tts) | `a371df7d0746a0ae7fdf075798b6b04e34a0132e`；保留 bilibili Model Use License Agreement 英文、中文原文和免责声明。该协议涉及源码及模型，不能仅理解为权重许可。 |

基础模型、声学结构、训练方法和模型权重不是本项目成果。1.5/2 的 vLLM GPT 实现来自已有 fork；2.5 的基础解码器、CFM 分组与调度来自 vLLM-Omni。

本地扩展集中于 2 的 Token 流式输出、缓存条件与增量解码、窗口声码、首块步数；以及 2.5 的流式载荷、语义分段、有界窗口状态、请求结束清理、首块步数分组与音频边界策略。源码快照包含这些完整改动，而非只包含最后一轮参数对齐。

1.5 的发布版前端是通用适配实现，调用随包模型 tokenizer；没有分发旧部署前端摘录、业务规则或对其私有文件哈希的测试。历史前端对齐记录不构成该发行版的行为保证。

## 修改与来源清单

- `provenance/upstreams.json`：公开上游地址与快照提交。
- `provenance/source-files.json`：所选文件在原工作树和发行版中的 SHA256；原工作树哈希可能包含已经存在的本地优化，不能用作“未修改上游”的证明。
- `provenance/local-changes.json`：相对各快照提交的推理改动及发行版调整。
- 各源码目录的 `DISTRIBUTION.md`：本目录范围与修改说明。

旧 Git 历史、迁移脚本、环境、部署日志、参考声音、模型权重与原始音频均未分发。必要的模型辅助文件列在 `provenance/external-assets.json`，用户从官方来源准备后校验。

## 许可

根 `LICENSE` 适用于新管理与发布工具；源目录及派生文件继续适用自身条款和原版权声明。IndexTTS 的模型协议也随包保留。第三方子模块中的许可证头部没有移除。依赖软件通过各环境安装，适用其发布版本的许可证。

模型、参考音频和输出样本的使用与再分发权需要分别确认；本项目不提供音色素材授权，不声称整个集合均为同一种许可。

Any modifications made to the original model in this Derivative Work are not endorsed, warranted, or guaranteed by the original right-holder of the original model, and the original right-holder disclaims all liability related to this Derivative Work.
