"""End-to-end tests for the fish-audio Hermes TTS & STT plugin using a real local HTTP server."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

PLUGIN_DIR = Path(__file__).resolve().parents[1]


def _load_plugin_module():
    spec = importlib.util.spec_from_file_location(
        "fish_audio_plugin_test",
        str(PLUGIN_DIR / "__init__.py"),
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    providers_mod = sys.modules.get("fish_audio_plugin_test.providers") or sys.modules.get("providers")
    assert providers_mod is not None
    return mod, providers_mod


class _FakeLlm:
    def __init__(self, handler=None):
        self.calls: list[dict] = []
        self._handler = handler

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        if self._handler is not None:
            text = self._handler(kwargs)
        else:
            text = '[{"i": 0, "tag": "[playful]"}]'
        return type("Resp", (), {"text": text})()


class _FakeContext:
    def __init__(self, settings: dict | None = None, llm: Any = None):
        self.settings = settings or {}
        self.tts_providers = []
        self.stt_providers = []
        self.aux_tasks = []
        self.llm = llm

    def get_config(self, key: str, default=None):
        return self.settings.get(key, default)

    def register_auxiliary_task(self, key: str, **kwargs):
        self.aux_tasks.append((key, kwargs))

    def register_tts_provider(self, provider):
        self.tts_providers.append(provider)

    def register_transcription_provider(self, provider):
        self.stt_providers.append(provider)


class _FishMockHandler(BaseHTTPRequestHandler):
    requests_seen: list[dict] = []
    mode: str = "ok"
    real_mp3_bytes: bytes = b"ID3\x03\x00FAKE_MP3_BYTES"

    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.headers.get("Authorization") != "Bearer test-fish-key":
            self.send_response(401)
            self.end_headers()
            return
        if self.path.startswith("/model"):
            payload = json.dumps(
                {
                    "total": 1,
                    "items": [
                        {"_id": "own-voice-1", "title": "My Custom Voice", "languages": ["zh"]},
                    ],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)

        if self.headers.get("Authorization") != "Bearer test-fish-key":
            err = json.dumps({"status": 401, "message": "Invalid API key"}).encode("utf-8")
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return

        if self.path == "/v1/asr":
            raw_text = raw.decode("utf-8", errors="replace")
            type(self).requests_seen.append(
                {
                    "path": self.path,
                    "model": self.headers.get("model"),
                    "raw_multipart": raw_text,
                }
            )
            if type(self).mode == "error_402":
                err = json.dumps({"status": 402, "message": "Insufficient credit"}).encode("utf-8")
                self.send_response(402)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            if type(self).mode == "redirect_302":
                body = b"redirected"
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:1/login")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if type(self).mode == "asr_missing_text":
                resp_json = json.dumps({"status": "ok"}).encode("utf-8")
            elif type(self).mode == "asr_list_text":
                resp_json = json.dumps({"text": ["junk"]}).encode("utf-8")
            elif type(self).mode == "asr_empty_text":
                resp_json = json.dumps({"text": "   "}).encode("utf-8")
            else:
                resp_json = json.dumps({"text": "你好主人", "duration": 1.2, "segments": []}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_json)))
            self.end_headers()
            self.wfile.write(resp_json)
            return

        if self.path != "/v1/tts":
            self.send_response(404)
            self.end_headers()
            return

        body = json.loads(raw.decode("utf-8")) if raw else {}
        type(self).requests_seen.append(
            {
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "model": self.headers.get("model"),
                "body": body,
            }
        )

        if type(self).mode == "error_402":
            err = json.dumps({"status": 402, "message": "Insufficient credit", "reason": "no_balance"}).encode("utf-8")
            self.send_response(402)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return
        if type(self).mode == "redirect_302":
            body = b"<html>redirect</html>"
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:1/login")
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if type(self).mode == "tts_json_200":
            err = json.dumps({"message": "proxy error wrapped in 200"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return

        fmt = body.get("format", "mp3")
        if fmt == "mp3" and (
            "opus_bitrate" in body
            or (body.get("sample_rate") is not None and body.get("sample_rate") not in (32000, 44100))
        ):
            err = json.dumps({"status": 400, "message": "Unsupported MP3 codec parameters"}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return

        if fmt == "pcm":
            if type(self).mode == "pcm_empty":
                chunks = []
            elif type(self).mode == "pcm_odd":
                chunks = [b"\x01\x02\x03"]
            else:
                chunks = [b"\x01\x02\x03", b"\x04\x05\x06"]
            payload = b"".join(chunks)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            for part in chunks:
                self.wfile.write(part)
                self.wfile.flush()
            return

        if fmt == "opus" and type(self).mode == "non_ogg_opus":
            payload = b"RAW_OPUS_FRAMES"
        elif fmt == "opus":
            payload = b"OggS\x00\x02FAKE_OGG_OPUS"
        elif fmt == "wav":
            payload = b"RIFF\x24\x00\x00\x00WAVEfmt "
        else:
            payload = type(self).real_mp3_bytes

        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class FishAudioPluginTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod, cls.providers_mod = _load_plugin_module()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _FishMockHandler)
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _FishMockHandler.requests_seen.clear()
        _FishMockHandler.mode = "ok"

    def test_register_tts_and_stt_metadata(self):
        ctx = _FakeContext()
        self.mod.register(ctx)
        self.assertEqual(len(ctx.tts_providers), 1)
        self.assertEqual(len(ctx.stt_providers), 1)

        tts = ctx.tts_providers[0]
        self.assertEqual(tts.name, "fish")
        self.assertTrue(tts.voice_compatible)
        self.assertTrue(tts.streams_pcm)
        self.assertEqual(tts.stream_sample_rate, 24000)
        self.assertEqual(tts.default_model(), "s3-pro")
        self.assertEqual(tts.get_setup_schema()["env_vars"][0]["key"], "FISH_API_KEY")

        stt = ctx.stt_providers[0]
        self.assertEqual(stt.name, "fish")
        self.assertEqual(stt.default_model(), "transcribe-2-pro")
        tts.release()
        stt._close_client()

    def test_list_voices_and_default_voice(self):
        cfg = {"tts": {"fish": {"base_url": self.base_url}}}
        tts = self.mod.FishTTSProvider(_FakeContext())
        with patch.object(self.providers_mod, "load_config_readonly", return_value=cfg), \
             patch.object(self.providers_mod, "get_secret", return_value="test-fish-key"):
            voices = tts.list_voices()
            self.assertEqual(voices[0]["id"], "own-voice-1")
            self.assertEqual(tts.default_voice(), "own-voice-1")

        cfg_pinned = {"tts": {"fish": {"base_url": self.base_url, "reference_id": "pinned-voice"}}}
        with patch.object(self.providers_mod, "load_config_readonly", return_value=cfg_pinned), \
             patch.object(self.providers_mod, "get_secret", return_value="test-fish-key"):
            self.assertEqual(tts.default_voice(), "pinned-voice")
        tts.release()

    def test_is_available_without_and_with_key(self):
        tts = self.mod.FishTTSProvider(_FakeContext())
        with patch.object(self.providers_mod, "load_config_readonly", return_value={}), \
             patch.object(self.providers_mod, "get_secret", return_value=""), \
             patch.object(self.providers_mod, "get_env_value", return_value=None), \
             patch.dict(os.environ, {}, clear=True):
            self.assertFalse(tts.is_available())

        with patch.object(self.providers_mod, "load_config_readonly", return_value={}), \
             patch.object(self.providers_mod, "get_secret", return_value="test-fish-key"):
            self.assertTrue(tts.is_available())
        tts.release()

    def test_synthesize_mp3_and_advanced_params(self):
        cfg = {
            "tts": {
                "provider": "fish",
                "fish": {
                    "base_url": self.base_url,
                    "model": "s3-pro-free",
                    "reference_id": "00000000000000000000000000000001",
                    "latency": "low",
                    "normalize": "false",
                    "temperature": 0.6,
                    "volume": 2.0,
                    "mp3_bitrate": 192,
                    "opus_bitrate": 48,
                },
            }
        }
        tts = self.mod.FishTTSProvider(_FakeContext())
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(self.providers_mod, "load_config_readonly", return_value=cfg), \
             patch.object(self.providers_mod, "get_secret", return_value="test-fish-key"):
            out_path = str(Path(tmpdir) / "out.mp3")
            written = tts.synthesize("你好世界", out_path, speed=1.25, format="mp3")
            self.assertEqual(written, out_path)
            self.assertTrue(Path(written).read_bytes().startswith(b"ID3"))
        tts.release()

        req = _FishMockHandler.requests_seen[-1]
        self.assertEqual(req["model"], "s3-pro-free")
        self.assertEqual(req["body"]["reference_id"], "00000000000000000000000000000001")
        self.assertEqual(req["body"]["latency"], "balanced")
        self.assertFalse(req["body"]["normalize"])
        self.assertEqual(req["body"]["temperature"], 0.6)
        self.assertEqual(req["body"]["mp3_bitrate"], 192)
        self.assertNotIn("opus_bitrate", req["body"])
        self.assertEqual(req["body"]["prosody"], {"speed": 1.25, "volume": 2.0})

    def test_synthesize_ogg_native_and_fallback(self):
        fake_llm = _FakeLlm(lambda _kw: '[{"i": 0, "tag": "[gentle]"}]')
        cfg = {
            "tts": {
                "fish": {
                    "base_url": self.base_url,
                    "sample_rate": 48000,
                    "opus_bitrate": 48,
                    "mp3_bitrate": 128,
                }
            }
        }
        tts = self.mod.FishTTSProvider(_FakeContext(llm=fake_llm))
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(self.providers_mod, "load_config_readonly", return_value=cfg), \
             patch.object(self.providers_mod, "get_secret", return_value="test-fish-key"):
            out_ogg = str(Path(tmpdir) / "native.ogg")
            written = tts.synthesize("test", out_ogg, format="opus")
            self.assertEqual(written, out_ogg)
            self.assertTrue(Path(written).read_bytes().startswith(b"OggS"))
            self.assertEqual(_FishMockHandler.requests_seen[-1]["body"]["sample_rate"], 48000)
            self.assertEqual(_FishMockHandler.requests_seen[-1]["body"]["opus_bitrate"], 48)
            self.assertNotIn("mp3_bitrate", _FishMockHandler.requests_seen[-1]["body"])

            _FishMockHandler.mode = "non_ogg_opus"
            calls_before = len(fake_llm.calls)
            out_fb = str(Path(tmpdir) / "fallback.ogg")
            written_fb = tts.synthesize("test", out_fb, format="ogg")
            self.assertTrue(written_fb.endswith(".mp3"))
            self.assertTrue(Path(written_fb).read_bytes().startswith(b"ID3"))
            # Fallback rebuilt a clean MP3 request without re-invoking the tagger LLM.
            self.assertEqual(len(fake_llm.calls), calls_before + 1)
            mp3_req = _FishMockHandler.requests_seen[-1]["body"]
            self.assertEqual(mp3_req["format"], "mp3")
            self.assertEqual(mp3_req["text"], "[gentle] test")
            self.assertEqual(mp3_req["mp3_bitrate"], 128)
            self.assertNotIn("opus_bitrate", mp3_req)
            self.assertNotIn("sample_rate", mp3_req)
        tts.release()

    def test_synthesize_api_error_surfaces_message(self):
        _FishMockHandler.mode = "error_402"
        cfg = {"tts": {"fish": {"base_url": self.base_url}}}
        tts = self.mod.FishTTSProvider(_FakeContext())
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(self.providers_mod, "load_config_readonly", return_value=cfg), \
             patch.object(self.providers_mod, "get_secret", return_value="test-fish-key"):
            with self.assertRaises(RuntimeError) as ctx:
                tts.synthesize("hello", str(Path(tmpdir) / "err.mp3"))
            self.assertIn("402", str(ctx.exception))
            self.assertIn("Insufficient credit", str(ctx.exception))
        tts.release()

    def test_stream_pcm_maintains_even_sample_alignment(self):
        cfg = {"tts": {"fish": {"base_url": self.base_url}}}
        tts = self.mod.FishTTSProvider(_FakeContext())
        with patch.object(self.providers_mod, "load_config_readonly", return_value=cfg), \
             patch.object(self.providers_mod, "get_secret", return_value="test-fish-key"):
            chunks = list(tts.stream("流式测试", format="pcm", speed=1.1))
        tts.release()
        combined = b"".join(chunks)
        self.assertEqual(combined, b"\x01\x02\x03\x04\x05\x06")
        self.assertTrue(all(len(c) % 2 == 0 for c in chunks))
        req = _FishMockHandler.requests_seen[-1]
        self.assertEqual(req["body"]["format"], "pcm")
        self.assertEqual(req["body"]["sample_rate"], 24000)

    def test_stt_transcribe_success_and_error_envelope(self):
        cfg = {"stt": {"provider": "fish", "fish": {"base_url": self.base_url, "language": "auto"}}}
        stt = self.mod.FishTranscriptionProvider(_FakeContext())
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(self.providers_mod, "load_config_readonly", return_value=cfg), \
             patch.object(self.providers_mod, "get_secret", return_value="test-fish-key"):
            audio_file = Path(tmpdir) / "voice.ogg"
            audio_file.write_bytes(b"OggS\x00\x02FAKE")
            res = stt.transcribe(str(audio_file), language="en")
            self.assertEqual(res, {"success": True, "transcript": "你好主人", "provider": "fish"})
            req = _FishMockHandler.requests_seen[-1]
            self.assertEqual(req["model"], "transcribe-2-pro")
            self.assertIn('name="diarize"\r\n\r\nfalse', req["raw_multipart"])
            self.assertIn('name="tag_audio_events"\r\n\r\nfalse', req["raw_multipart"])
            self.assertNotIn('name="language"', req["raw_multipart"])

            _FishMockHandler.mode = "error_402"
            err = stt.transcribe(str(audio_file))
            self.assertFalse(err["success"])
            self.assertEqual(err["provider"], "fish")
            self.assertIn("402", err["error"])
        stt._close_client()

    def test_tts_and_stt_reject_redirects_non_audio_and_malformed_responses(self):
        cfg_tts = {"tts": {"fish": {"base_url": self.base_url, "auto_audio_tags": False}}}
        tts = self.mod.FishTTSProvider(_FakeContext())
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(self.providers_mod, "load_config_readonly", return_value=cfg_tts), \
             patch.object(self.providers_mod, "get_secret", return_value="test-fish-key"):
            out_path = str(Path(tmpdir) / "bad.mp3")

            _FishMockHandler.mode = "redirect_302"
            with self.assertRaises(RuntimeError) as ctx:
                tts.synthesize("hi", out_path)
            self.assertIn("302", str(ctx.exception))
            self.assertFalse(Path(out_path).exists())
            with self.assertRaises(RuntimeError):
                list(tts.stream("hi", format="pcm"))

            _FishMockHandler.mode = "tts_json_200"
            with self.assertRaises(RuntimeError) as ctx:
                tts.synthesize("hi", out_path)
            self.assertIn("non-audio", str(ctx.exception))
            with self.assertRaises(RuntimeError) as ctx:
                list(tts.stream("hi", format="pcm"))
            self.assertIn("non-audio", str(ctx.exception))

            _FishMockHandler.mode = "pcm_empty"
            with self.assertRaises(RuntimeError) as ctx:
                list(tts.stream("hi", format="pcm"))
            self.assertIn("empty", str(ctx.exception).lower())

            _FishMockHandler.mode = "pcm_odd"
            with self.assertRaises(RuntimeError) as ctx:
                list(tts.stream("hi", format="pcm"))
            self.assertIn("truncated", str(ctx.exception).lower())
        tts.release()

        cfg_stt = {"stt": {"provider": "fish", "fish": {"base_url": self.base_url}}}
        stt = self.mod.FishTranscriptionProvider(_FakeContext())
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(self.providers_mod, "load_config_readonly", return_value=cfg_stt), \
             patch.object(self.providers_mod, "get_secret", return_value="test-fish-key"):
            audio_file = Path(tmpdir) / "voice.ogg"
            audio_file.write_bytes(b"OggS\x00\x02FAKE")

            for bad_mode in ("redirect_302", "asr_missing_text", "asr_list_text"):
                _FishMockHandler.mode = bad_mode
                res = stt.transcribe(str(audio_file))
                self.assertFalse(res["success"], f"mode={bad_mode} should fail: {res}")
                self.assertEqual(res["transcript"], "")

            _FishMockHandler.mode = "asr_empty_text"
            res_empty = stt.transcribe(str(audio_file))
            self.assertEqual(res_empty, {"success": True, "transcript": "", "provider": "fish"})
        stt._close_client()

    def test_auto_audio_tags_enrich_and_fail_closed(self):
        # 1. Structured cue plan splices onto exact original slices without touching spaces/numbers/symbols
        fake_llm = _FakeLlm(
            lambda _kw: '```json\n[{"i": 0, "tag": "[playful]"}, {"i": 1, "tag": "[curious]"}]\n```'
        )
        cfg = {
            "tts": {
                "provider": "fish",
                "fish": {
                    "base_url": self.base_url,
                    "auto_audio_tags": True,
                    "tag_persona": "傲娇猫娘",
                },
            },
            "auxiliary": {"fish_audio_tags": {"timeout": 2}},
        }
        tts = self.mod.FishTTSProvider(_FakeContext(llm=fake_llm))
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(self.providers_mod, "load_config_readonly", return_value=cfg), \
             patch.object(self.providers_mod, "get_secret", return_value="test-fish-key"):
            out_path = str(Path(tmpdir) / "tagged.mp3")
            text_with_spaces = "金额是 1 000 元，版本 < 3。编码是 A B，now here!"
            tts.synthesize(text_with_spaces, out_path)
            self.assertEqual(len(fake_llm.calls), 1)
            self.assertEqual(fake_llm.calls[0]["task"], "fish_audio_tags")
            # Does not override auxiliary.fish_audio_tags.timeout when tts.fish.tag_timeout is unset
            self.assertIsNone(fake_llm.calls[0]["timeout"])
            self.assertIn("傲娇猫娘", fake_llm.calls[0]["messages"][0]["content"])
            self.assertEqual(
                _FishMockHandler.requests_seen[-1]["body"]["text"],
                "[playful] 金额是 1 000 元，版本 < 3。[curious] 编码是 A B，now here!",
            )

            # Multi-line text preserves blank/newline slices while keeping contiguous indices
            tts.synthesize("now here.\nrestart!", out_path)
            self.assertEqual(
                _FishMockHandler.requests_seen[-1]["body"]["text"],
                "[playful] now here.\n[curious] restart!",
            )

            # 2. Pre-tagged input ([bracket] or <|speaker:0|>) skips auxiliary LLM call completely
            calls_before = len(fake_llm.calls)
            tts.synthesize("[whispering] 秘密话", out_path)
            tts.synthesize("<|speaker:0|> 多说话人", out_path)
            self.assertEqual(len(fake_llm.calls), calls_before)
            self.assertEqual(_FishMockHandler.requests_seen[-1]["body"]["text"], "<|speaker:0|> 多说话人")

            # 3. Invalid cues ([!!!], [123], non-ASCII, out-of-range, duplicate, non-JSON) fail closed
            for bad_reply in (
                '[{"i": 0, "tag": "[!!!]"}]',
                '[{"i": 0, "tag": "[123]"}]',
                '[{"i": 0, "tag": "[莫名]"}]',
                '[{"i": 99, "tag": "[calm]"}]',
                '[{"i": 0, "tag": "[calm]"}, {"i": 0, "tag": "[happy]"}]',
                "re[happy]start",
            ):
                tts._ctx.llm = _FakeLlm(lambda _kw, r=bad_reply: r)
                tts.synthesize("编码是 A B。", out_path)
                self.assertEqual(_FishMockHandler.requests_seen[-1]["body"]["text"], "编码是 A B。")

            # 4. Empty cue array [] is a valid no-op (leaves dry/technical text untouched)
            tts._ctx.llm = _FakeLlm(lambda _kw: "[]")
            tts.synthesize("Exit code 1.", out_path)
            self.assertEqual(_FishMockHandler.requests_seen[-1]["body"]["text"], "Exit code 1.")

            # 5. LLM exception falls back cleanly without breaking synthesis
            def _boom(_kw):
                raise TimeoutError("aux timeout")

            tts._ctx.llm = _FakeLlm(_boom)
            tts.synthesize("超时回退测试", out_path)
            self.assertEqual(_FishMockHandler.requests_seen[-1]["body"]["text"], "超时回退测试")

            # 6. Wall-clock deadline aborts hung/retrying LLM quickly and falls back to raw text
            from tagger import rewrite_with_audio_tags

            def _hang(_kw):
                time.sleep(1.5)
                return '[{"i": 0, "tag": "[happy]"}]'

            started = time.monotonic()
            fell_back = rewrite_with_audio_tags("卡住测试。", llm=_FakeLlm(_hang), wall_timeout=0.15)
            elapsed = time.monotonic() - started
            self.assertEqual(fell_back, "卡住测试。")
            self.assertLess(elapsed, 0.8)

            # 7. s1 model skips [bracket] tagging (s1 uses parentheses)
            cfg_s1 = {"tts": {"fish": {"base_url": self.base_url, "model": "s1", "auto_audio_tags": True}}}
            with patch.object(self.providers_mod, "load_config_readonly", return_value=cfg_s1):
                tts.synthesize("老模型测试", out_path)
                self.assertEqual(_FishMockHandler.requests_seen[-1]["body"]["text"], "老模型测试")

            # 8. auto_audio_tags: false disables rewriting
            cfg_off = {"tts": {"fish": {"base_url": self.base_url, "auto_audio_tags": False}}}
            with patch.object(self.providers_mod, "load_config_readonly", return_value=cfg_off):
                tts.synthesize("关闭测试", out_path)
                self.assertEqual(_FishMockHandler.requests_seen[-1]["body"]["text"], "关闭测试")
        tts.release()

    def test_hermes_runtime_e2e_isolated_home(self):
        """Verify PluginManager discovery, tts_tool & transcription routing, streaming, and config_keys."""
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("ffmpeg required for full voice-bubble E2E test")

        mp3_proc = subprocess.run(
            [ffmpeg, "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", "0.1", "-f", "mp3", "-"],
            capture_output=True,
            check=True,
        )
        _FishMockHandler.real_mp3_bytes = mp3_proc.stdout
        try:
            with tempfile.TemporaryDirectory(prefix="fish-e2e-") as tmpdir:
                home = Path(tmpdir) / "hermes_home"
                plugins_dir = home / "plugins"
                plugins_dir.mkdir(parents=True)
                os.symlink(str(PLUGIN_DIR), str(plugins_dir / "fish-audio"))
                (home / ".env").write_text("FISH_API_KEY=test-fish-key\n", encoding="utf-8")
                (home / "config.yaml").write_text(
                    "plugins:\n"
                    "  enabled:\n"
                    "    - fish-audio\n"
                    "tts:\n"
                    "  provider: fish\n"
                    "  fish:\n"
                    f"    base_url: {self.base_url}\n"
                    "    model: s3-pro-free\n"
                    "    reference_id: 00000000000000000000000000000001\n"
                    "stt:\n"
                    "  enabled: true\n"
                    "  provider: fish\n"
                    "  fish:\n"
                    f"    base_url: {self.base_url}\n"
                    "    language: auto\n",
                    encoding="utf-8",
                )
                repo_root = str(Path(__import__("tools.tts_tool").__file__).resolve().parents[1])
                env = os.environ.copy()
                env.pop("FISH_API_KEY", None)
                env.pop("FISH_BASE_URL", None)
                env["HERMES_HOME"] = str(home)
                env["HERMES_SESSION_PLATFORM"] = "telegram"
                env["PYTHONPATH"] = os.pathsep.join(p for p in (repo_root, env.get("PYTHONPATH", "")) if p)

                probe_code = """
import json
from types import SimpleNamespace
from unittest.mock import patch
from tools.tts_tool import check_tts_requirements, text_to_speech_tool
from speech.synthesis.streaming import resolve_streaming_provider
from speech.transcription.transcriber import transcribe_audio
from hermes_cli.config import load_config

aux_calls = []
def _mock_call_llm(**kw):
    aux_calls.append(kw)
    if kw.get("route_info") is not None:
        kw["route_info"].update(provider="mock", model="mock-fast")
    msg = SimpleNamespace(content='[{"i": 0, "tag": "[playful]"}]')
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)

assert check_tts_requirements() is True
with patch("agent.auxiliary_client.call_llm", side_effect=_mock_call_llm):
    res = json.loads(text_to_speech_tool("测试 Fish Audio 插件"))
    assert res["success"] is True, res
    assert res["provider"] == "fish", res
    assert res["voice_compatible"] is True, res
    assert res["media_tag"].startswith("[[audio_as_voice]]\\nMEDIA:"), res
    assert res["file_path"].endswith(".ogg"), res
    assert len(aux_calls) == 1, aux_calls
    assert aux_calls[0]["task"] == "fish_audio_tags", aux_calls[0]
    assert aux_calls[0]["timeout"] is None, aux_calls[0]

    stt_res = transcribe_audio(res["file_path"])
    assert stt_res["success"] is True, stt_res
    assert stt_res["provider"] == "fish", stt_res
    assert stt_res["transcript"] == "你好主人", stt_res

    streamer = resolve_streaming_provider(load_config()["tts"])
    assert streamer is not None
    pcm = b"".join(streamer.stream("流式"))
    assert pcm == b"\\x01\\x02\\x03\\x04\\x05\\x06", pcm
    assert len(aux_calls) == 1, "PCM stream must not invoke auxiliary tagger"
print("E2E_OK")
"""
                proc = subprocess.run(
                    [sys.executable, "-c", probe_code],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
                self.assertIn("E2E_OK", proc.stdout)
                tts_reqs = [r for r in _FishMockHandler.requests_seen if r["path"] == "/v1/tts"]
                self.assertEqual(tts_reqs[0]["body"]["text"], "[playful] 测试 Fish Audio 插件")
                self.assertEqual(tts_reqs[-1]["body"]["text"], "流式")

                for key, val in (
                    ("tts.fish.latency", "normal"),
                    ("stt.fish.language", "zh"),
                    ("auxiliary.fish_audio_tags.model", "deepseek-v4.1-flash"),
                ):
                    cfg_proc = subprocess.run(
                        ["hermes", "config", "set", key, val],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(cfg_proc.returncode, 0, f"stdout={cfg_proc.stdout}\nstderr={cfg_proc.stderr}")
        finally:
            _FishMockHandler.real_mp3_bytes = b"ID3\x03\x00FAKE_MP3_BYTES"


if __name__ == "__main__":
    unittest.main()
