# FunASR STT Server

自部署的 OpenAI 兼容语音识别服务，纯 CPU 运行。默认使用 **Qwen3-ASR-1.7B**，并支持两阶段热词检索，用于改善人名、网络新词、专业术语等未登录词的识别。

## 模型

| 模型名 | 说明 |
|---|---|
| `qwen3-asr`（默认） | Qwen3-ASR-1.7B，效果最好；支持 `context` 热词注入 |
| `qwen3-asr-0.6b` | Qwen3-ASR-0.6B，延迟更低，效果略低 |
| `sensevoice` | SenseVoiceSmall，轻量；不支持原生热词，可用 `postprocess_hotwords` 兜底 |
| `paraformer` | `paraformer-zh`（SeACo-Paraformer），原生 `hotword` 偏置 |
| `paraformer-en` | 英文 Paraformer |
| `fun-asr-nano` | Fun-ASR-Nano，支持 `hotwords` 列表 |

## 快速开始

```bash
docker compose up -d
```

首次启动会下载模型到 `funasr-cache` 卷，耗时取决于网络。健康检查：

```bash
curl http://localhost:8000/health
```

## API

### 基础转写

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@audio.wav" \
  -F "model=qwen3-asr"
```

### 带热词（推荐）

`hotwords` 支持逗号/换行分隔，或 JSON 数组字符串。服务会先用 `sensevoice` 识别一遍，检索 Top-3 热词，再注入 Qwen3-ASR 的 `context` 重解码，并通过守卫校验。

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@audio.wav" \
  -F "model=qwen3-asr" \
  -F "hotwords=张三,李四,新网络热词,专业术语"
```

可选参数：

- `two_pass`：默认 `true`；设为 `false` 时不做第一遍检索，非单字的显式请求 `hotwords` 保留（按规范化结果去重），全局热词文件经轻量静态过滤后直接拼进 `context`。该模式无法按首遍文本做滑窗校验，需要完整安全过滤请使用默认两阶段模式。
- `first_pass_model`：默认 `sensevoice`，可改为 `paraformer` 等。
- `context`：直接传给 Qwen3-ASR 的上下文提示，会与检索到的热词合并。
- `language`：语言提示，如 `zh`、`en`、`yue`。
- `response_format`：`json` 或 `verbose_json`。

### 其他模型的热词

```bash
# SeACo-Paraformer 原生热词
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@audio.wav" -F "model=paraformer" -F "hotwords=张三,李四"

# Fun-ASR-Nano 热词列表
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@audio.wav" -F "model=fun-asr-nano" -F "hotwords=张三,李四"
```

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `FUNASR_MODEL` | `qwen3-asr` | 启动时加载的默认模型 |
| `FUNASR_DEVICE` | `cpu` | 推理设备 |
| `FUNASR_PORT` | `8000` | 服务端口 |
| `FUNASR_QWEN_DTYPE` | `fp32` | Qwen3-ASR 精度：`fp32` / `bf16` |
| `FUNASR_NCPU` | `0` | CPU 线程数；`0` 表示自动取 `min(cpu_count, 16)` |
| `FUNASR_HOTWORD_FILE` | 空 | 全局热词表路径（每行一个词，或逗号分隔） |
| `FUNASR_HOTWORD_TOP_K` | `3` | 每句检索的热词数量 |
| `FUNASR_HOTWORD_MIN_SCORE` | `0.9` | 等长滑窗拼音对齐的最低相似度；代码强制安全下限 `0.9`，仅支持调高 |
| `FUNASR_HOTWORD_COMMON_WORD_FREQ` | `1` | 词频不低于该值的词视为常用词，不主动注入；必须为正整数 |
| `FUNASR_HOTWORD_EXTRA_COMMON_PHRASES` | 空 | jieba 词典未收录、但需按常用短语拦截的纯文本词条，逗号/换行分隔（内置：真逗、光追、元神） |
| `FUNASR_HOTWORD_DRY_RUN` | `0` | 两阶段 Qwen 模式下设为 `1` 时只记录命中候选、不实际注入，用于观察误报 |

## 说明

- 热词检索采用等长滑窗拼音对齐，并过滤已识别正确的词、其它热词、常用词（基于 jieba 词频）以及“常用词 + 着/了/吗/呗/啦”等尾助词拼接；同时要求窗口至少有一个字与热词字面相同（零重合时仅允许含低频字的全同音专名纠正），并对词典未收录的常用短语做补充拦截。
- `FUNASR_HOTWORD_DRY_RUN` 只作用于两阶段 Qwen 流程；`two_pass=false` 或非 Qwen 模型没有候选检索阶段，会在注入前对全局热词文件做轻量静态过滤（单字、补充常用短语、极高频通用词；显式请求热词保留），但无法像两阶段模式一样按首遍文本做滑窗校验。
- 热词表建议控制在几千条以内，只保留专有名词、人名、产品名等不常见或专用词汇；不建议直接灌入完整输入法词库。
- 两阶段模式会增加一次轻量模型推理；如果延迟紧张，可改用 `qwen3-asr-0.6b` 或 `two_pass=false`。
- 首次启动会下载 Qwen3-ASR 模型，健康检查 `start-period` 已放宽到 600s。

## 构建

推送到 `master` 分支后，GitHub Actions 会自动构建并推送镜像：

```
ghcr.io/keivry/funasr-stt:latest
```
