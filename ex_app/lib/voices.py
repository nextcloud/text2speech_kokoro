"""
Voice argument resolution for TTS tasks (nextcloud/text2speech_kokoro#71).

`voice` is an optional provider input; tasks dispatched without it (the
Assistant UI hides advanced options by default) used to fail deeper in the
pipeline with no usable error. Absent or empty values resolve to the
default voice; a non-empty value the provider does not know (e.g. a voice
name carried over from a different TTS provider's task) fails fast with a
message that names the invalid value and lists the valid ones.
"""

DEFAULT_VOICE = "af_heart"


def resolve_voice(raw_voice, valid_voices, default: str = DEFAULT_VOICE) -> str:
    if not raw_voice:
        return default
    if raw_voice not in valid_voices:
        raise ValueError(
            f"Unknown voice {raw_voice!r}; expected one of: {', '.join(sorted(valid_voices))}"
        )
    return raw_voice
