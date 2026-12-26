"""Audio Transcribe: a long segment split by max_segment_chars gets its own
timings per chunk.

Every chunk but the last used to keep the segment's start, so the chunks
overlapped and all began at the same moment.
"""
import json

import pytest

from radiance.nodes.pipeline import audio


_LONG = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet "
         "kilo lima mike november oscar papa quebec romeo sierra tango")


def _transcribe(monkeypatch, segments, max_chars, include_timings=True):
    monkeypatch.setattr(audio, "_validate_audio_path", lambda p: str(p))
    monkeypatch.setattr(audio, "HAS_WHISPER", True)
    monkeypatch.setattr(audio, "_transcribe_local_whisper",
                        lambda *a, **k: (" ".join(s["text"] for s in segments), segments))
    _text, seg_json, n, report = audio.RadianceAudioTranscribe().transcribe(
        "x.wav", "whisper_cli", "base", "auto",
        include_timings=include_timings, max_segment_chars=max_chars)
    out = json.loads(seg_json)
    assert n == len(out), report
    return out


def test_split_chunks_tile_the_segment_in_order(monkeypatch):
    out = _transcribe(monkeypatch, [{"start": 10.0, "end": 30.0, "text": _LONG}], 25)
    assert len(out) >= 4
    assert " ".join(c["text"] for c in out) == _LONG
    assert out[0]["start"] == pytest.approx(10.0)
    assert out[-1]["end"] == pytest.approx(30.0)
    for prev, cur in zip(out, out[1:]):
        # Contiguous, strictly advancing: no chunk starts where the segment did.
        assert cur["start"] == pytest.approx(prev["end"])
        assert cur["start"] > prev["start"]
    for c in out:
        assert c["end"] > c["start"]
        assert len(c["text"]) <= 25


def test_chunk_durations_follow_their_share_of_the_characters(monkeypatch):
    seg = {"start": 0.0, "end": 12.0, "text": "aaaa bbbb cccccccc"}
    out = _transcribe(monkeypatch, [seg], 9)
    assert [c["text"] for c in out] == ["aaaa bbbb", "cccccccc"]
    # 8 of 16 letters each: half the segment each.
    assert out[0]["start"] == pytest.approx(0.0) and out[0]["end"] == pytest.approx(6.0)
    assert out[1]["start"] == pytest.approx(6.0) and out[1]["end"] == pytest.approx(12.0)


def test_short_segments_and_untimed_output_are_unchanged(monkeypatch):
    segs = [{"start": 0.0, "end": 1.0, "text": "hi there"},
            {"start": 1.0, "end": 9.0, "text": _LONG}]
    out = _transcribe(monkeypatch, [dict(s) for s in segs], 30)
    assert out[0] == segs[0]
    assert out[1]["start"] == pytest.approx(1.0) and out[-1]["end"] == pytest.approx(9.0)
    untimed = _transcribe(monkeypatch, [dict(s) for s in segs], 30, include_timings=False)
    assert all(set(c) == {"text"} for c in untimed)


def test_audio_is_uploaded_only_when_openai_is_picked(monkeypatch):
    sent = []
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    monkeypatch.setenv("AWS_SECRET", "not-yours")
    monkeypatch.setattr(audio, "HAS_WHISPER", False)
    monkeypatch.setattr(audio, "_validate_audio_path", lambda p: str(p))
    monkeypatch.setattr(audio, "_transcribe_openai_api", lambda f, m, key, lang: sent.append(key) or ("hi", []))
    run = audio.RadianceAudioTranscribe().transcribe
    for backend in ("Auto", "local_whisper", "whisper_cli"):
        assert "not installed" in run("x.wav", backend, "base", "auto")[3]
    assert sent == []
    assert run("x.wav", "openai_api", "base", "auto")[0] == "hi" and sent == ["sk-env"]
    assert "must name an OpenAI key" in run("x.wav", "openai_api", "base", "auto", openai_api_key_env="AWS_SECRET")[3]
    assert sent == ["sk-env"]


def test_a_key_typed_into_the_node_is_not_used_or_repeated(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(audio, "_validate_audio_path", lambda p: str(p))
    report = audio.RadianceAudioTranscribe().transcribe("x.wav", "openai_api", "base", "auto", openai_api_key="sk-typed")[3]
    assert "is not used any more" in report and "sk-typed" not in report and "Set the OPENAI_API_KEY" in report
