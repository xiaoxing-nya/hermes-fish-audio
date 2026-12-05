# Fish Audio Voice Plugin (`fish-audio`)

为 Hermes Agent 接入 [Fish Audio](https://fish.audio) 原生语音能力（**TTS 语音合成 + STT 语音识别**）：

- **TTS**：`POST https://api.fish.audio/v1/tts`（`tts.provider: fish`）
- **STT**：`POST https://api.fish.audio/v1/asr`（`stt.provider: fish`）
- **音色列表**：`GET https://api.fish.audio/model?self=true`（`list_voices()`）

## 用途与维护说明

- **核心文件**：
  - `plugin.yaml`：Manifest v2 声明、`FISH_API_KEY` 凭据声明、`tts.fish` / `stt.fish` / `auxiliary.fish_audio_tags` 配置键声明。
  - `__init__.py`：插件入口 `register(ctx)`，注册 `fish_audio_tags` 辅助任务、`FishTTSProvider` 与 `FishTranscriptionProvider`。
  - `providers.py`：核心实现（HTTP 连接池复用、`release()` 释放、16 MiB 响应上限保护、原生 Ogg/Opus 直出、24 kHz 16-bit PCM 流式对齐、ASR 说话人/情绪标记清洗）。
  - `tagger.py`：基于 `ctx.llm` 的 fail-closed 自动 `[bracket]` 语气标签拼接器（模型仅返回片段编号和英文标签 JSON，程序直接拼接到原片段，保证原文空白/数字/标点零篡改；含总等待截止时间，超时或异常自动回退原文；已有控制标签时自动跳过）。
  - `tests/test_fish_audio.py`：本地 mock server 单元测试 + 隔离 `HERMES_HOME` 端到端集成测试。
- **维护注意**：
  - 仅依赖 Hermes Public Plugin API（`agent.tts_provider`、`agent.transcription_provider`、`agent.secret_scope`、`hermes_cli.config`、`ctx.llm`）与 `httpx`。
  - 自动语气标签默认启用（`tts.fish.auto_audio_tags: true`），**仅作用于整段合成（`synthesize`，含 Telegram 普通语音回复与 `/voice tts`）**；实时 PCM 流式（`stream`）为保首包延迟原样直出。
  - 可通过 `tts.fish.tag_persona` 自定义角色语气，并通过 `auxiliary.fish_audio_tags`（含 `provider`、`model`、`timeout`）统一配置专用轻量模型和超时（默认 8 秒）。

## 安装与配置

1. 安装插件：
   ```bash
   hermes plugins install https://github.com/xiaoxing-nya/hermes-fish-audio
   ```
2. 在 `~/.hermes/.env` 写入 `FISH_API_KEY=...`
3. 启用插件并设置 TTS（勿手改 `config.yaml`）：
   ```bash
   hermes plugins enable fish-audio
   hermes config set tts.provider fish
   hermes config set tts.fish.model s3-pro-free        # 或 s3-pro / s2.1-pro / drama-3
   hermes config set tts.fish.reference_id <voice_id>
   hermes config set tts.fish.latency balanced
   # 自动语气标签（默认开启）
   hermes config set tts.fish.auto_audio_tags true
   hermes config set tts.fish.tag_persona "你的说话人语气/人设提示"
   hermes config set auxiliary.fish_audio_tags.provider cpa
   hermes config set auxiliary.fish_audio_tags.model deepseek-v4.1-flash
   ```
4. （可选）切换 STT 到 Fish Audio（默认会自动剥除 `<|speaker:0|>` 与 `[情绪]` 标记）：
   ```bash
   hermes config set stt.provider fish
   hermes config set stt.fish.model transcribe-2-pro
   hermes config set stt.fish.language auto            # auto 表示自动检测语种
   ```

## 验证命令

```bash
hermes plugins validate ~/.hermes/plugins/fish-audio
hermes plugins doctor ~/.hermes/plugins/fish-audio
python3 -m unittest discover -s ~/.hermes/plugins/fish-audio/tests -v
```
