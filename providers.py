"""Fish Audio TTS & STT provider implementations for Hermes Agent.

Registers ``fish`` via ``ctx.register_tts_provider()`` and
``ctx.register_transcription_provider()`` using only Hermes public plugin
surfaces and ``httpx``.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional

import httpx

from agent.secret_scope import get_secret, is_multiplex_active
from agent.transcription_provider import TranscriptionProvider
from agent.tts_provider import DEFAULT_OUTPUT_FORMAT, TTSProvider
from hermes_cli.config import get_env_value, load_config_readonly

try:
    from .tagger import AUXILIARY_TASK, DEFAULT_TAG_TIMEOUT_SECONDS, rewrite_with_audio_tags
except ImportError:  # standalone test import fallback
    from tagger import AUXILIARY_TASK, DEFAULT_TAG_TIMEOUT_SECONDS, rewrite_with_audio_tags

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "https://api.fish.audio"
_DEFAULT_TTS_MODEL = "s3-pro"
_DEFAULT_STT_MODEL = "transcribe-2-pro"
_DEFAULT_LATENCY = "balanced"
_DEFAULT_TIMEOUT = 60.0
_STREAM_PCM_SAMPLE_RATE = 24000
_MAX_TTS_RESPONSE_BYTES = 16 * 1024 * 1024  # 16 MiB safety cap (matches core cloud TTS)
_VOICE_CACHE_TTL_SECONDS = 60.0
_RESERVED_PLUGIN_SETTING_ROOTS = frozenset({"model", "plugins", "security", "settings"})

_SUPPORTED_TTS_FORMATS = frozenset({"mp3", "wav", "pcm", "opus"})
_VALID_LATENCIES = frozenset({"normal", "balanced", "low"})
_NON_AUDIO_CONTENT_TYPES = frozenset(
    {
        "application/json",
        "application/problem+json",
        "text/html",
        "text/plain",
        "application/xml",
        "text/xml",
    }
)
_VALID_SAMPLE_RATES_BY_FORMAT: dict[str, frozenset[int]] = {
    "mp3": frozenset({32000, 44100}),
    "opus": frozenset({48000}),
    "wav": frozenset({8000, 16000, 24000, 32000, 44100}),
    "pcm": frozenset({8000, 16000, 24000, 32000, 44100}),
}

_FISH_TTS_MODELS: list[dict[str, Any]] = [
    {"id": "s3-pro", "display": "Fish Audio S3 Pro (recommended)"},
    {"id": "s3-pro-free", "display": "Fish Audio S3 Pro Free (fair-use tier)"},
    {"id": "s2.1-pro", "display": "Fish Audio S2.1 Pro (multi-speaker)"},
    {"id": "s2.1-pro-free", "display": "Fish Audio S2.1 Pro Free"},
    {"id": "s2-pro", "display": "Fish Audio S2 Pro"},
    {"id": "s1", "display": "Fish Audio S1 (legacy, retiring 2026-12-31)"},
    {"id": "drama-3", "display": "Fish Audio Drama 3 (expressive dialogue)"},
]

_FISH_STT_MODELS: list[dict[str, Any]] = [
    {"id": "transcribe-2-pro", "display": "Fish Audio Transcribe 2 Pro (recommended)"},
    {"id": "transcribe-1-pro", "display": "Fish Audio Transcribe 1 Pro"},
    {"id": "transcribe-1", "display": "Fish Audio Transcribe 1"},
]

_MIME_BY_SUFFIX: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/opus",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}


def _extract_error_detail(status_code: int, body: bytes) -> str:
    text = body.decode("utf-8", errors="replace").strip()
    if text:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                msg = parsed.get("message") or parsed.get("detail") or parsed.get("error")
                reason = parsed.get("reason")
                if msg and reason:
                    return f"HTTP {status_code}: {msg} ({reason})"
                if msg:
                    return f"HTTP {status_code}: {msg}"
        except Exception:
            pass
        return f"HTTP {status_code}: {text[:300]}"
    return f"HTTP {status_code} from Fish Audio API"


def _even_pcm_chunks(chunks: Iterator[bytes]) -> Iterator[bytes]:
    """Buffer odd trailing bytes so downstream int16 PCM sinks never split samples."""
    carry = b""
    for chunk in chunks:
        if not chunk:
            continue
        buf = carry + chunk
        usable = len(buf) & ~1
        if usable:
            yield buf[:usable]
        carry = buf[usable:]
    if carry:
        raise RuntimeError("Fish Audio PCM stream ended with truncated sample (odd byte count)")


def _validate_tts_response(resp: httpx.Response) -> None:
    """Reject non-2xx responses (including 3xx redirects) and non-audio proxy error pages."""
    if not (200 <= resp.status_code < 300):
        raise RuntimeError(_extract_error_detail(resp.status_code, resp.read()))
    content_type = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if content_type in _NON_AUDIO_CONTENT_TYPES:
        detail = _extract_error_detail(resp.status_code, resp.read())
        raise RuntimeError(f"Fish Audio returned non-audio response ({content_type}): {detail}")


def _as_optional_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_optional_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_bool_str(value: Any, default: bool = False) -> str:
    return "true" if _as_bool(value, default=default) else "false"


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"true", "1", "yes", "on"}:
            return True
        if norm in {"false", "0", "no", "off"}:
            return False
    return default


class _FishSharedMixin:
    """Config, secret, and pooled HTTP client helpers shared by Fish TTS & STT."""

    _section_root: str = "tts"

    def __init__(self, ctx: Any = None) -> None:
        self._ctx = ctx
        self._client_lock = threading.Lock()
        self._http_client: Optional[httpx.Client] = None
        self._http_timeout: Optional[float] = None

    def _config_sections(self) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            cfg = load_config_readonly() or {}
        except Exception:
            cfg = {}
        root_cfg = cfg.get(self._section_root)
        if not isinstance(root_cfg, dict):
            return {}, {}
        fish_cfg = root_cfg.get("fish")
        return root_cfg, fish_cfg if isinstance(fish_cfg, dict) else {}

    def _plugin_setting(self, key: str, default: Any = None) -> Any:
        if self._ctx is None or not key:
            return default
        if key.split(".", 1)[0].lower() in _RESERVED_PLUGIN_SETTING_ROOTS:
            return default
        try:
            return self._ctx.get_config(key, default)
        except Exception:
            return default

    def _resolve_api_key(self) -> str:
        _root_cfg, fish_cfg = self._config_sections()
        explicit = fish_cfg.get("api_key") or self._plugin_setting("api_key")
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()

        try:
            scoped = get_secret("FISH_API_KEY", "")
            if isinstance(scoped, str) and scoped.strip():
                return scoped.strip()
        except Exception:
            pass

        try:
            multiplex = is_multiplex_active()
        except Exception:
            multiplex = False
        if multiplex:
            return ""

        try:
            dotenv_val = get_env_value("FISH_API_KEY")
            if isinstance(dotenv_val, str) and dotenv_val.strip():
                return dotenv_val.strip()
        except Exception:
            pass
        return (os.getenv("FISH_API_KEY") or "").strip()

    def _resolve_option(
        self,
        explicit: Any,
        key: str,
        *,
        fallback_root_key: Optional[str] = None,
        default: Any = None,
    ) -> Any:
        if explicit is not None and explicit != "":
            return explicit
        root_cfg, fish_cfg = self._config_sections()
        val = fish_cfg.get(key)
        if val is not None and val != "":
            return val
        if fallback_root_key:
            root_val = root_cfg.get(fallback_root_key)
            if root_val is not None and root_val != "":
                return root_val
        setting_val = self._plugin_setting(key)
        if setting_val is not None and setting_val != "":
            return setting_val
        return default

    def _resolve_base_url(self) -> str:
        env_url = (os.getenv("FISH_BASE_URL") or "").strip()
        raw = env_url or str(self._resolve_option(None, "base_url", default=_DEFAULT_BASE_URL))
        return raw.strip().rstrip("/") or _DEFAULT_BASE_URL

    def _resolve_timeout(self) -> float:
        raw = self._resolve_option(None, "timeout", default=_DEFAULT_TIMEOUT)
        val = _as_optional_float(raw)
        return val if val is not None and val > 0 else _DEFAULT_TIMEOUT

    def _get_client(self) -> httpx.Client:
        timeout = self._resolve_timeout()
        with self._client_lock:
            if self._http_client is not None and not self._http_client.is_closed:
                if self._http_timeout == timeout:
                    return self._http_client
                try:
                    self._http_client.close()
                except Exception:
                    pass
            self._http_client = httpx.Client(timeout=timeout, follow_redirects=False)
            self._http_timeout = timeout
            return self._http_client

    def _close_client(self) -> None:
        with self._client_lock:
            client = self._http_client
            self._http_client = None
            self._http_timeout = None
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


class FishTTSProvider(_FishSharedMixin, TTSProvider):
    """TTSProvider backed by Fish Audio's ``POST /v1/tts`` REST endpoint."""

    _section_root = "tts"
    streams_pcm: bool = True
    stream_sample_rate: Optional[int] = _STREAM_PCM_SAMPLE_RATE

    def __init__(self, ctx: Any = None) -> None:
        super().__init__(ctx)
        self._voices_lock = threading.Lock()
        self._voices_cache: list[dict[str, Any]] = []
        self._voices_cache_at: float = 0.0
        self._voices_cache_key: str = ""

    @property
    def name(self) -> str:
        return "fish"

    @property
    def display_name(self) -> str:
        return "Fish Audio TTS"

    @property
    def voice_compatible(self) -> bool:
        return True

    def is_available(self) -> bool:
        return bool(self._resolve_api_key())

    def list_models(self) -> list[dict[str, Any]]:
        return [dict(item) for item in _FISH_TTS_MODELS]

    def default_model(self) -> Optional[str]:
        return _DEFAULT_TTS_MODEL

    def default_voice(self) -> Optional[str]:
        configured = self._resolve_option(None, "reference_id", fallback_root_key="voice", default=None)
        if isinstance(configured, str) and configured.strip():
            return configured.strip()
        if isinstance(configured, list):
            for item in configured:
                if isinstance(item, str) and item.strip():
                    return item.strip()
        return super().default_voice()

    def list_voices(self) -> list[dict[str, Any]]:
        """Return the account's own Fish Audio voice models (cached 60s, best-effort)."""
        api_key = self._resolve_api_key()
        if not api_key:
            return []
        base_url = self._resolve_base_url()
        cache_key = f"{base_url}:{api_key[:8]}:{len(api_key)}"
        now = time.monotonic()
        with self._voices_lock:
            if (
                self._voices_cache_key == cache_key
                and (now - self._voices_cache_at) < _VOICE_CACHE_TTL_SECONDS
            ):
                return [dict(v) for v in self._voices_cache]

        voices: list[dict[str, Any]] = []
        try:
            resp = self._get_client().get(
                f"{base_url}/model",
                params={"self": "true", "page_size": 20},
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=min(3.0, self._resolve_timeout()),
            )
            if resp.status_code == 200:
                items = (resp.json() or {}).get("items") or []
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    vid = str(item.get("_id") or "").strip()
                    if not vid:
                        continue
                    langs = item.get("languages") or []
                    voices.append(
                        {
                            "id": vid,
                            "display": str(item.get("title") or vid),
                            "language": str(langs[0]) if langs else "",
                        }
                    )
        except Exception as exc:
            logger.debug("Fish Audio list_voices failed (non-fatal): %s", exc)
            return []

        with self._voices_lock:
            self._voices_cache = [dict(v) for v in voices]
            self._voices_cache_at = time.monotonic()
            self._voices_cache_key = cache_key
        return voices

    def get_setup_schema(self) -> dict[str, Any]:
        return {
            "name": self.display_name,
            "badge": "API · S3 Pro",
            "tag": "Expressive voices & voice cloning (fish.audio)",
            "env_vars": [
                {
                    "key": "FISH_API_KEY",
                    "prompt": "Fish Audio API key",
                    "url": "https://fish.audio/app/api-keys",
                }
            ],
        }

    def warm(self) -> None:
        self._get_client()

    def release(self) -> None:
        self._close_client()

    def _build_request(
        self,
        text: str,
        *,
        voice: Optional[str] = None,
        model: Optional[str] = None,
        speed: Optional[float] = None,
        fmt: str = DEFAULT_OUTPUT_FORMAT,
        sample_rate: Optional[int] = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        api_key = self._resolve_api_key()
        if not api_key:
            raise ValueError(
                "FISH_API_KEY not configured. Set FISH_API_KEY in ~/.hermes/.env "
                "or tts.fish.api_key in config.yaml."
            )

        resolved_model = (
            str(
                self._resolve_option(model, "model", fallback_root_key="model", default="")
                or self._plugin_setting("tts_model", _DEFAULT_TTS_MODEL)
            ).strip()
            or _DEFAULT_TTS_MODEL
        )

        resolved_ref = self._resolve_option(
            voice, "reference_id", fallback_root_key="voice", default=None
        )
        if isinstance(resolved_ref, str):
            resolved_ref = resolved_ref.strip() or None
        elif isinstance(resolved_ref, list):
            cleaned = [str(item).strip() for item in resolved_ref if str(item).strip()]
            resolved_ref = cleaned or None

        resolved_latency = (
            str(self._resolve_option(None, "latency", default=_DEFAULT_LATENCY)).strip().lower()
        )
        if resolved_latency not in _VALID_LATENCIES:
            resolved_latency = _DEFAULT_LATENCY
        if resolved_model == "s3-pro-free" and resolved_latency == "low":
            logger.debug("Fish Audio s3-pro-free does not support latency='low'; using 'balanced'")
            resolved_latency = "balanced"

        normalize_val = self._resolve_option(None, "normalize", default=True)
        payload: dict[str, Any] = {
            "text": text,
            "format": fmt,
            "latency": resolved_latency,
            "normalize": _as_bool(normalize_val, default=True),
        }
        if resolved_ref is not None:
            payload["reference_id"] = resolved_ref

        sr = sample_rate if sample_rate is not None else _as_optional_int(self._resolve_option(None, "sample_rate"))
        if sr is not None and sr > 0:
            allowed_rates = _VALID_SAMPLE_RATES_BY_FORMAT.get(fmt)
            if allowed_rates is None or sr in allowed_rates:
                payload["sample_rate"] = sr
            else:
                logger.debug(
                    "Fish Audio format=%s does not support sample_rate=%s; letting API use format default",
                    fmt,
                    sr,
                )

        # Optional Fish Audio sampling & codec parameters (sent only when configured and compatible).
        for float_key in ("temperature", "top_p", "repetition_penalty"):
            fval = _as_optional_float(self._resolve_option(None, float_key))
            if fval is not None:
                payload[float_key] = fval
        for int_key in ("chunk_length", "min_chunk_length"):
            ival = _as_optional_int(self._resolve_option(None, int_key))
            if ival is not None:
                payload[int_key] = ival
        if fmt == "mp3":
            mp3_bitrate = _as_optional_int(self._resolve_option(None, "mp3_bitrate"))
            if mp3_bitrate is not None:
                payload["mp3_bitrate"] = mp3_bitrate
        elif fmt == "opus":
            opus_bitrate = _as_optional_int(self._resolve_option(None, "opus_bitrate"))
            if opus_bitrate is not None:
                payload["opus_bitrate"] = opus_bitrate

        prosody: dict[str, Any] = {}
        resolved_speed = _as_optional_float(
            self._resolve_option(speed, "speed", fallback_root_key="speed", default=None)
        )
        if resolved_speed is not None:
            prosody["speed"] = max(0.5, min(2.0, resolved_speed))
        volume_db = _as_optional_float(self._resolve_option(None, "volume"))
        if volume_db is not None:
            prosody["volume"] = volume_db
        norm_loud = self._resolve_option(None, "normalize_loudness")
        if isinstance(norm_loud, bool):
            prosody["normalize_loudness"] = norm_loud
        elif isinstance(norm_loud, str) and norm_loud.strip().lower() in {"true", "1", "yes", "on", "false", "0", "no", "off"}:
            prosody["normalize_loudness"] = _as_bool(norm_loud, default=False)
        if prosody:
            payload["prosody"] = prosody

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "model": resolved_model,
        }
        url = f"{self._resolve_base_url()}/v1/tts"
        return url, headers, payload

    def _normalize_target_format(self, fmt: str, output_path: str) -> tuple[str, str, bool]:
        """Return ``(api_format, target_path, check_ogg)`` matching extension & API contract."""
        req = (fmt or "").strip().lower()
        ext = Path(output_path).suffix.lower().lstrip(".")
        if req == "ogg" or ext == "ogg" or req == "opus":
            target = str(Path(output_path).with_suffix(".ogg")) if ext != "ogg" else output_path
            return "opus", target, True
        if req in _SUPPORTED_TTS_FORMATS:
            target = str(Path(output_path).with_suffix(f".{req}")) if ext != req else output_path
            return req, target, False
        fallback = str(self._resolve_option(None, "format", default=DEFAULT_OUTPUT_FORMAT)).strip().lower()
        if fallback == "ogg":
            return "opus", str(Path(output_path).with_suffix(".ogg")), True
        if fallback not in _SUPPORTED_TTS_FORMATS:
            fallback = DEFAULT_OUTPUT_FORMAT
        return fallback, str(Path(output_path).with_suffix(f".{fallback}")), fallback == "opus"

    def _post_tts(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> bytes:
        client = self._get_client()
        chunks: list[bytes] = []
        total = 0
        with client.stream("POST", url, headers=headers, json=payload) as resp:
            _validate_tts_response(resp)
            for chunk in resp.iter_bytes():
                if not chunk:
                    continue
                total += len(chunk)
                if total > _MAX_TTS_RESPONSE_BYTES:
                    raise RuntimeError(
                        f"Fish Audio response exceeded {_MAX_TTS_RESPONSE_BYTES} byte safety cap"
                    )
                chunks.append(chunk)
        audio = b"".join(chunks)
        if not audio:
            raise RuntimeError("Fish Audio returned an empty audio response")
        return audio

    def _maybe_enrich_audio_tags(self, text: str, *, model: Optional[str] = None) -> str:
        enabled = _as_bool(self._resolve_option(None, "auto_audio_tags", default=True), default=True)
        if not enabled or self._ctx is None:
            return text
        llm = getattr(self._ctx, "llm", None)
        if llm is None:
            return text
        resolved_model = (
            str(
                self._resolve_option(model, "model", fallback_root_key="model", default="")
                or self._plugin_setting("tts_model", _DEFAULT_TTS_MODEL)
            ).strip()
            or _DEFAULT_TTS_MODEL
        )
        persona = str(self._resolve_option(None, "tag_persona", default="") or "")
        max_tags = _as_optional_int(self._resolve_option(None, "max_auto_audio_tags", default=None))
        _root_cfg, fish_cfg = self._config_sections()
        explicit_timeout = _as_optional_float(fish_cfg.get("tag_timeout"))
        if explicit_timeout is not None and explicit_timeout <= 0:
            explicit_timeout = None

        wall_budget = explicit_timeout
        if wall_budget is None:
            try:
                cfg = load_config_readonly() or {}
                aux_section = cfg.get("auxiliary")
                task_cfg = aux_section.get(AUXILIARY_TASK) if isinstance(aux_section, dict) else None
                if isinstance(task_cfg, dict):
                    wall_budget = _as_optional_float(task_cfg.get("timeout"))
            except Exception:
                wall_budget = None
        if wall_budget is None or wall_budget <= 0:
            wall_budget = DEFAULT_TAG_TIMEOUT_SECONDS

        return rewrite_with_audio_tags(
            text,
            llm=llm,
            model=resolved_model,
            persona=persona,
            max_tags=max_tags,
            timeout=explicit_timeout,
            wall_timeout=max(1.0, wall_budget) + 0.5,
        )

    def synthesize(
        self,
        text: str,
        output_path: str,
        *,
        voice: Optional[str] = None,
        model: Optional[str] = None,
        speed: Optional[float] = None,
        format: str = DEFAULT_OUTPUT_FORMAT,
        **extra: Any,
    ) -> str:
        del extra
        enriched_text = self._maybe_enrich_audio_tags(text, model=model)
        api_fmt, final_path, check_ogg = self._normalize_target_format(format, output_path)
        url, headers, payload = self._build_request(
            enriched_text, voice=voice, model=model, speed=speed, fmt=api_fmt
        )
        audio_bytes = self._post_tts(url, headers, payload)

        # Fish Audio /v1/tts emits native Ogg/Opus when format='opus'. If a proxy or custom
        # endpoint returned non-Ogg bytes, rebuild a clean MP3 request (dropping Opus-only params
        # and incompatible sample_rate) while reusing already-enriched text.
        if check_ogg and not audio_bytes.startswith(b"OggS"):
            url, headers, payload = self._build_request(
                enriched_text, voice=voice, model=model, speed=speed, fmt="mp3"
            )
            audio_bytes = self._post_tts(url, headers, payload)
            final_path = str(Path(final_path).with_suffix(".mp3"))

        out = Path(final_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(audio_bytes)
        return str(out)

    def stream(
        self,
        text: str,
        *,
        voice: Optional[str] = None,
        model: Optional[str] = None,
        format: str = "opus",
        **extra: Any,
    ) -> Iterator[bytes]:
        speed = extra.get("speed")
        req_fmt = (format or "opus").strip().lower()
        api_fmt = "opus" if req_fmt in {"ogg", "opus"} else (req_fmt if req_fmt in _SUPPORTED_TTS_FORMATS else "mp3")
        sample_rate = _STREAM_PCM_SAMPLE_RATE if api_fmt == "pcm" else None
        url, headers, payload = self._build_request(
            text,
            voice=voice,
            model=model,
            speed=speed,
            fmt=api_fmt,
            sample_rate=sample_rate,
        )
        client = self._get_client()

        def _raw_iter() -> Iterator[bytes]:
            emitted = False
            with client.stream("POST", url, headers=headers, json=payload) as resp:
                _validate_tts_response(resp)
                for chunk in resp.iter_bytes():
                    if chunk:
                        emitted = True
                        yield chunk
            if not emitted:
                raise RuntimeError("Fish Audio returned an empty audio stream")

        return _even_pcm_chunks(_raw_iter()) if api_fmt == "pcm" else _raw_iter()


class FishTranscriptionProvider(_FishSharedMixin, TranscriptionProvider):
    """TranscriptionProvider backed by Fish Audio's ``POST /v1/asr`` endpoint."""

    _section_root = "stt"

    @property
    def name(self) -> str:
        return "fish"

    @property
    def display_name(self) -> str:
        return "Fish Audio ASR"

    def is_available(self) -> bool:
        return bool(self._resolve_api_key())

    def list_models(self) -> list[dict[str, Any]]:
        return [dict(item) for item in _FISH_STT_MODELS]

    def default_model(self) -> Optional[str]:
        return _DEFAULT_STT_MODEL

    def get_setup_schema(self) -> dict[str, Any]:
        return {
            "name": self.display_name,
            "badge": "API · Transcribe 2 Pro",
            "tag": "Multilingual ASR (fish.audio)",
            "env_vars": [
                {
                    "key": "FISH_API_KEY",
                    "prompt": "Fish Audio API key",
                    "url": "https://fish.audio/app/api-keys",
                }
            ],
        }

    def transcribe(
        self,
        file_path: str,
        *,
        model: Optional[str] = None,
        language: Optional[str] = None,
        **extra: Any,
    ) -> dict[str, Any]:
        del extra  # /v1/asr has no freeform vocabulary prompt field
        try:
            api_key = self._resolve_api_key()
            if not api_key:
                return {
                    "success": False,
                    "transcript": "",
                    "provider": self.name,
                    "error": "FISH_API_KEY not configured. Set FISH_API_KEY in ~/.hermes/.env.",
                }

            audio_path = Path(file_path).expanduser()
            if not audio_path.is_file():
                return {
                    "success": False,
                    "transcript": "",
                    "provider": self.name,
                    "error": f"Audio file not found: {file_path}",
                }

            resolved_model = (
                str(
                    self._resolve_option(model, "model", default="")
                    or self._plugin_setting("stt_model", _DEFAULT_STT_MODEL)
                ).strip().lower()
                or _DEFAULT_STT_MODEL
            )

            # stt.fish.language takes precedence over global stt.language; "auto" disables hint.
            _root_cfg, fish_cfg = self._config_sections()
            fish_lang = fish_cfg.get("language")
            raw_lang = fish_lang if isinstance(fish_lang, str) and fish_lang.strip() else language
            resolved_lang = str(raw_lang or "").strip().lower()
            if resolved_lang == "auto":
                resolved_lang = ""

            form_data: dict[str, str] = {
                "ignore_timestamps": _as_bool_str(fish_cfg.get("ignore_timestamps"), default=True),
            }
            if resolved_lang:
                form_data["language"] = resolved_lang
            if resolved_model in {"transcribe-2-pro", "transcribe-1-pro"}:
                # Default diarize/tag_audio_events off so chat messages don't get `<|speaker:0|> [情绪]` prefixes.
                form_data["diarize"] = _as_bool_str(fish_cfg.get("diarize"), default=False)
                form_data["tag_audio_events"] = _as_bool_str(fish_cfg.get("tag_audio_events"), default=False)

            mime = _MIME_BY_SUFFIX.get(audio_path.suffix.lower(), "application/octet-stream")
            url = f"{self._resolve_base_url()}/v1/asr"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "model": resolved_model,
            }

            with audio_path.open("rb") as fh:
                resp = self._get_client().post(
                    url,
                    headers=headers,
                    data=form_data,
                    files={"audio": (audio_path.name, fh, mime)},
                )
            if not (200 <= resp.status_code < 300):
                return {
                    "success": False,
                    "transcript": "",
                    "provider": self.name,
                    "error": _extract_error_detail(resp.status_code, resp.content),
                }

            payload = resp.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
                return {
                    "success": False,
                    "transcript": "",
                    "provider": self.name,
                    "error": "Invalid Fish Audio ASR response: expected JSON object with string 'text'",
                }
            return {
                "success": True,
                "transcript": payload["text"].strip(),
                "provider": self.name,
            }
        except Exception as exc:
            logger.warning("Fish Audio STT failed: %s", exc)
            return {
                "success": False,
                "transcript": "",
                "provider": self.name,
                "error": str(exc),
            }
