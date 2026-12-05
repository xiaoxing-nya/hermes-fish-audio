"""Fish Audio TTS & STT plugin entry point for Hermes Agent."""

from __future__ import annotations

try:
    from .providers import FishTranscriptionProvider, FishTTSProvider
    from .tagger import AUXILIARY_TASK, DEFAULT_TAG_TIMEOUT_SECONDS
except ImportError:  # direct module import fallback in standalone tests
    from providers import FishTranscriptionProvider, FishTTSProvider
    from tagger import AUXILIARY_TASK, DEFAULT_TAG_TIMEOUT_SECONDS

__all__ = ["AUXILIARY_TASK", "FishTTSProvider", "FishTranscriptionProvider", "register"]


def register(ctx) -> None:
    """Register Fish Audio TTS, STT, and optional emotion-tag auxiliary task."""
    ctx.register_auxiliary_task(
        key=AUXILIARY_TASK,
        display_name="Fish Audio tags",
        description="Insert Fish Audio [bracket] emotion and delivery cues before TTS synthesis.",
        defaults={"timeout": int(DEFAULT_TAG_TIMEOUT_SECONDS)},
    )
    ctx.register_tts_provider(FishTTSProvider(ctx))
    ctx.register_transcription_provider(FishTranscriptionProvider(ctx))
