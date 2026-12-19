"""
Unit tests for ex_app/lib/voices.py (voice argument resolution, issue #71;
voice blend expressions, issue #76).

Pure module — no kokoro/torch needed.

    pip install pytest
    pytest test/test_voices.py
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ex_app" / "lib"))
from voices import DEFAULT_VOICE, blend_voice_pack, parse_voice_blend, resolve_voice  # noqa: E402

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


class TestResolveVoiceBlend:
    def test_blend_expression_passes_through(self):
        expr = "af_heart*0.6+af_bella*0.4"
        valid = {**VALID, "af_bella": "Bella"}
        assert resolve_voice(expr, valid) == expr

    def test_unweighted_blend_passes_through(self):
        assert resolve_voice("af_heart+am_adam", VALID) == "af_heart+am_adam"

    def test_unknown_component_names_the_bad_value_and_valid_ones(self):
        with pytest.raises(ValueError, match="alloy") as exc:
            resolve_voice("af_heart+alloy", VALID)
        assert "af_heart" in str(exc.value)
        assert "zf_xiaoyi" in str(exc.value)

    def test_empty_component_is_rejected(self):
        with pytest.raises(ValueError):
            resolve_voice("af_heart+", VALID)
        with pytest.raises(ValueError):
            resolve_voice("+af_heart", VALID)

    def test_non_numeric_and_non_positive_weights_are_rejected(self):
        for expr in ("af_heart*x+am_adam", "af_heart*0+am_adam", "af_heart*-0.5+am_adam", "af_heart*+am_adam"):
            with pytest.raises(ValueError):
                resolve_voice(expr, VALID)


class TestParseVoiceBlend:
    def test_components_and_weights(self):
        assert parse_voice_blend("af_heart*0.6+am_adam*0.4", VALID) == [
            ("af_heart", 0.6),
            ("am_adam", 0.4),
        ]

    def test_missing_weight_is_none(self):
        assert parse_voice_blend("af_heart+am_adam*0.4", VALID) == [
            ("af_heart", None),
            ("am_adam", 0.4),
        ]


class FakePipe:
    def __init__(self, packs):
        self.voices = {}
        self.packs = packs

    def load_single_voice(self, name):
        return self.packs[name]


class TestBlendVoicePack:
    def test_weighted_mean_and_cache(self):
        torch = pytest.importorskip("torch")
        pipe = FakePipe({"af_heart": torch.ones(4), "am_adam": torch.zeros(4)})
        pack = blend_voice_pack(pipe, "af_heart*0.75+am_adam*0.25", VALID)
        assert torch.allclose(pack, torch.full((4,), 0.75))
        assert pipe.voices["af_heart*0.75+am_adam*0.25"] is pack

    def test_unweighted_components_average_equally(self):
        torch = pytest.importorskip("torch")
        pipe = FakePipe({"af_heart": torch.ones(4), "am_adam": torch.full((4,), 3.0)})
        pack = blend_voice_pack(pipe, "af_heart+am_adam", VALID)
        assert torch.allclose(pack, torch.full((4,), 2.0))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
