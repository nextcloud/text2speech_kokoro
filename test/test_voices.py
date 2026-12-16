"""
Unit tests for ex_app/lib/voices.py (voice argument resolution, issue #71).

Pure module — no kokoro/torch needed.

    pip install pytest
    pytest test/test_voices.py
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ex_app" / "lib"))
from voices import DEFAULT_VOICE, resolve_voice  # noqa: E402

VALID = {"af_heart": "Heart", "am_adam": "Adam", "zf_xiaoyi": "Xiaoyi"}


class TestResolveVoice:
    def test_absent_and_empty_fall_back_to_default(self):
        assert resolve_voice(None, VALID) == DEFAULT_VOICE
        assert resolve_voice("", VALID) == DEFAULT_VOICE

    def test_known_voice_passes_through(self):
        assert resolve_voice("zf_xiaoyi", VALID) == "zf_xiaoyi"

    def test_unknown_voice_names_the_bad_value_and_valid_ones(self):
        with pytest.raises(ValueError, match="alloy") as exc:
            resolve_voice("alloy", VALID)
        assert "af_heart" in str(exc.value)
        assert "zf_xiaoyi" in str(exc.value)

    def test_custom_default(self):
        assert resolve_voice(None, VALID, default="am_adam") == "am_adam"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
