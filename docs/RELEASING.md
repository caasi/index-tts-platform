# 源码发布与复核

发布树仅包含文本源码、配置模板、许可证、文档与公开来源清单。公开仓库以独立历史发布，不包含原工作目录的 Git 历史。不要把原工作区整个复制或添加到公开仓库。

## 检查与打包

审计工具拒绝包含 `.git` 的目录。在 Git 克隆目录中，先提交拟发布的改动，再导出当前提交；在导出目录执行以下检查。这样审计与归档面向同一份确定的源码。

```bash
release_dir=$(mktemp -d)
git archive HEAD | tar -x -C "$release_dir"
cd "$release_dir"
```

直接下载的源码归档无需导出。以下命令在不含 `.git` 的源码目录执行：

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
python3 scripts/release.py audit
python3 scripts/release.py build --output ../dist/index-tts-platform-source.tar.gz
python3 scripts/release.py verify --output ../dist/index-tts-platform-source.tar.gz
```

`build` 先审计全部选定文件；发现环境文件、运行产物、二进制、符号链接、Git 历史、内网地址或常见凭据模式时拒绝打包。Python 缓存目录和字节码不会进入压缩包。根运行目录内任何文件都会阻止发布，需先整理出干净的源码副本。

归档固定文件顺序、时间戳和属主，不记录本机用户名；同内容得到相同的归档。包内 `SHA256SUMS` 校验每个文件，包外 `.sha256` 校验压缩包本身。`verify` 检查归档成员路径、类型、重复成员和文件摘要。

## 项目特定内容

通用扫描无法识别全部业务名称。把组织名称、域名、产品名、人名和机器标识放在**发布树之外**的 UTF-8 文件，一行一个关键字，再运行：

```bash
python3 scripts/release.py audit --denylist /path/to/private-denylist.txt
python3 scripts/release.py build \
  --denylist /path/to/private-denylist.txt \
  --output ../dist/index-tts-platform-source.tar.gz
```

报告只输出命中的文件、行号与规则，不打印命中行正文。匹配统一 Unicode 兼容字符、大小写和不可见格式字符。关键词列表本身不应进入源码、报告或压缩包。

机器扫描是补充检查，不能证明不存在所有秘密。发布前仍应检查新增文案、依赖 URL、许可证、第三方署名和示例来源。不能通过删除必要的版权声明达到内容清理的目的。

## 对运行产物的处理

`models/`、`envs/`、`runtime/`、`logs/`、`state/`、`results/` 与本地配置被 Git 忽略。模型、录音、参考音色、生成音频、凭据以及环境内下载的辅助文件不属于源码发行物。基准输出可能包含输入文本和绝对路径，不能未经复核直接提交。
