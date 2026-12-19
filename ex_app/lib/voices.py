"""
Voice argument resolution for TTS tasks (nextcloud/text2speech_kokoro#71).

`voice` is an optional provider input; tasks dispatched without it (the
Assistant UI hides advanced options by default) used to fail deeper in the
pipeline with no usable error. Absent or empty values resolve to the
default voice; a non-empty value the provider does not know (e.g. a voice
name carried over from a different TTS provider's task) fails fast with a
message that names the invalid value and lists the valid ones.

A voice can also be a blend expression (nextcloud/text2speech_kokoro#76):
`+`-separated components, each a known voice name with an optional
`*weight` suffix, e.g. `af_heart*0.6+af_bella*0.4`. Such expressions are
passed through unchanged; `parse_voice_blend` extracts their components
and `blend_voice_pack` composes the corresponding voice pack.
"""

DEFAULT_VOICE = "af_heart"


def resolve_voice(raw_voice, valid_voices, default: str = DEFAULT_VOICE) -> str:
    if not raw_voice:
        return default
    if "+" in raw_voice:
        parse_voice_blend(raw_voice, valid_voices)
        return raw_voice
    if raw_voice not in valid_voices:
        raise ValueError(
            f"Unknown voice {raw_voice!r}; expected one of: {', '.join(sorted(valid_voices))}"
        )
    return raw_voice


def parse_voice_blend(expr: str, valid_voices) -> list:
    """
    Split a `name[*weight]+name[*weight]+…` blend expression into a list of
    `(name, weight)` pairs; weight is None where the suffix is absent.

    Raises ValueError naming the offending component: empty component,
    unknown voice name, or a missing/non-numeric/non-positive weight.
    """
    parts = []
    for component in expr.split("+"):
        name, sep, weight = component.partition("*")
        if name not in valid_voices:
            raise ValueError(
                f"Unknown voice {name!r} in blend {expr!r}; expected one of: {', '.join(sorted(valid_voices))}"
            )
        if sep:
            try:
                w = float(weight)
            except ValueError:
                raise ValueError(f"Invalid weight {weight!r} in blend {expr!r}") from None
            if w <= 0:
                raise ValueError(f"Invalid weight {weight!r} in blend {expr!r}; weights must be positive")
            parts.append((name, w))
        else:
            parts.append((name, None))
    return parts


def blend_voice_pack(pipe, expr: str, valid_voices):
    """
    Compose the voice pack for a blend expression as a weighted mean of the
    component voice packs, resolved through `pipe.load_single_voice` (which
    downloads them lazily). The result is cached in `pipe.voices` under the
    expression, mirroring KPipeline's own caching of plain voices.
    """
    if expr in pipe.voices:
        return pipe.voices[expr]
    parts = parse_voice_blend(expr, valid_voices)
    total = sum(w if w is not None else 1.0 for _, w in parts)
    pack = sum(
        pipe.load_single_voice(name) * ((w if w is not None else 1.0) / total)
        for name, w in parts
    )
    pipe.voices[expr] = pack
    return pack
