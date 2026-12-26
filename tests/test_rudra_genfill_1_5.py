"""RUDRA 1.3.1 to 1.5's additions to the AI fill (radiance.model.rudra_genfill): fallback by region, the settled
blend weight, the flicker and stripe meters, one shot at a time, prompts in one pass and read from their own tokens."""
from __future__ import annotations

import types

import numpy as np
import pytest

pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
if not (getattr(torch, "__file__", None) and hasattr(torch, "from_numpy")):
    pytest.skip("needs real torch", allow_module_level=True)

from radiance.model import rudra_genfill as g  # noqa: E402
from radiance.model import rudra_prompts as rp  # noqa: E402


def _two_lamps(level):
    master = np.full((64, 128, 3), 0.5, np.float32)
    out, alpha = master.copy(), np.zeros((64, 128), np.float32)
    for x, v in ((16, 4.0), (90, level)):
        out[20:40, x:x + 20], alpha[20:40, x:x + 20] = v, 1.0
    return master, out, alpha


def test_only_the_flickering_region_goes_back():
    a, b = _two_lamps(4.0), _two_lamps(9.0)
    labels, n = g.fill_regions(b[2])
    assert n == 2
    bad = g.flickering_regions(a, b, a, labels, n)
    assert len(bad) == 1
    out, alpha = g.revert_regions(b[0], b[1], b[2], labels, bad)
    assert np.array_equal(out[20:40, 90:110], b[0][20:40, 90:110]) and not alpha[:, 90:110].any()
    assert np.array_equal(out[20:40, 16:36], b[1][20:40, 16:36]) and (alpha[20:40, 16:36] == 1).all()
    assert g.flickering_regions(a, b, b, labels, n) == [], "a step is not a flicker"


def test_the_weight_settles_where_the_source_holds_still():
    codes = np.full((8, 8, 3), 255, np.uint8)
    m, fill = np.ones((8, 8, 3), np.float32), np.full((8, 8, 3), 4.0, np.float32)
    s, seen = g.AlphaSettle(0.25), []
    for i in range(12):
        a = np.full((8, 8), 0.4 if i % 2 else 0.6, np.float32)
        out, alpha = s.apply(codes, m, m + a[..., None] * (fill - m), a)
        assert np.allclose(out, m + alpha[..., None] * (fill - m), atol=1e-5), "only the weight moves"
        seen.append(float(alpha.mean()))
    assert np.abs(np.diff(seen[4:])).max() < 0.06
    moved = codes.copy()
    moved[...] = 100
    _, alpha = s.apply(moved, m, fill, np.full((8, 8), 0.9, np.float32))
    assert np.allclose(alpha, 0.9), "a pixel that moves is written as made"


def test_flicker_and_stripes_are_measured():
    codes = np.full((64, 96, 3), 255, np.uint8)
    calm, pumping = g.FlickerMeter(), g.FlickerMeter()
    for i in range(6):
        calm.add(codes, np.full((64, 96, 3), 4.0, np.float32))
        pumping.add(codes, np.full((64, 96, 3), 4.0 * 2 ** (0.2 * (i % 2)), np.float32))
    assert calm.report()["fill_flicker_pass"] is True
    r = pumping.report()
    assert r["fill_flicker_pass"] is False and r["fill_flicker_p95_ev"] == pytest.approx(0.2, abs=0.01)
    rows = np.exp2(0.15 * np.sin(np.arange(200) * 2 * np.pi / 10))[:, None, None]
    striped = (4.0 * np.ones((200, 200, 3)) * rows).astype(np.float32)
    on = np.ones((200, 200), np.float32)
    assert g.stripe_level(striped, on) > g.STRIPE_LIMIT_STOPS
    assert g.stripe_level(striped.transpose(1, 0, 2), on) == 0.0, "columns are not stripes"
    assert any("OVER" in x for x in g.quality_lines({"frames": 6, **r}))


def test_a_cut_starts_a_new_fill(monkeypatch):
    rng = np.random.default_rng(3)
    a, b = (np.kron(rng.integers(0, 255, (6, 8)), np.ones((8, 8)))[..., None].repeat(3, 2).astype(np.uint8) for _ in "ab")
    assert g.shots_of([a, a, b, b, b]) == [(0, 2), (2, 5)]
    assert g.shots_of([a, np.clip(a * 0.7, 0, 255).astype(np.uint8)]) == [(0, 2)], "a fade is not a cut"
    calls = []

    def fake(masters, *args):
        calls.append(len(masters))
        frames = [{"frame": i} for i in range(len(masters))]
        st = {"frames": len(masters), "windows": 1, "generated_pixels": 10, "fill_flicker_p95_ev": 0.05 * len(calls),
              "fill_flicker_pass": len(calls) == 1, "fill_stripes_max_stops": None, "fill_stripes_pass": None,
              "settled_pixels": 7 * (len(calls) - 1)}
        return masters, [np.zeros(m.shape[:2]) for m in masters], {"stats": st, "frames": frames}
    monkeypatch.setattr(g, "fill_shot", fake)
    masters = [np.ones((48, 64, 3), np.float32)] * 5
    outs, alphas, rep = g.fill_frames(masters, None, None, g.FillSettings(), g.MaskSettings(), rerender=g.Rerender(),
                                      source_codes=[a, a, b, b, b])
    assert calls == [2, 3] and len(outs) == len(alphas) == 5
    assert [f["frame"] for f in rep["frames"]] == [0, 1, 2, 3, 4]
    st = rep["stats"]
    assert st["settled_pixels"] == 7
    assert st["frames"] == 5 and st["generated_pixels"] == 20 and st["shots"] == [[0, 2], [2, 5]]
    assert st["fill_flicker_p95_ev"] == pytest.approx(0.1) and st["fill_flicker_pass"] is False, "the worst shot's"


class _Encoder:
    """Embeds token t at position i as t + i / 1000, and counts what it was given."""
    def __init__(self):
        self.lengths = []

    def __call__(self, ids, mask):
        self.lengths.append(ids.shape[1])
        e = (ids.float() + torch.arange(ids.shape[1]) / 1000)[..., None].repeat(1, 1, 4)
        return types.SimpleNamespace(last_hidden_state=e)


def _bank(tmp_path, monkeypatch):
    enc = _Encoder()

    def tok(texts, max_length=512, **_):
        ids = torch.zeros(1, max_length, dtype=torch.long)
        n = len(texts[0].split())
        ids[0, :n] = torch.arange(1, n + 1)
        return types.SimpleNamespace(input_ids=ids, attention_mask=(ids > 0).long())
    bank = g.PromptBank("base", tmp_path)
    monkeypatch.setattr(bank, "_load_encoder", lambda: setattr(bank, "_encoder", (tok, enc)))
    return bank, enc


def test_a_prompt_is_read_from_its_own_tokens(tmp_path, monkeypatch):
    bank, enc = _bank(tmp_path, monkeypatch)
    e = bank.get("a bright sky")
    assert enc.lengths == [3] and e.shape == (1, 512, 4)
    assert e[0, :3, 0].tolist() == pytest.approx([1.0, 2.001, 3.002]) and not e[0, 3:].any()
    assert not list(tmp_path.glob("*.part"))


def test_a_cut_short_cache_file_is_made_again(tmp_path, monkeypatch):
    bank, enc = _bank(tmp_path, monkeypatch)
    f = tmp_path / f"{bank.key('a bright sky')}.pt"
    f.write_bytes(b"half a file")
    assert bank.get("a bright sky").shape == (1, 512, 4) and enc.lengths == [3]
    assert torch.load(f, weights_only=True).shape == (1, 512, 4)


@pytest.mark.parametrize("mode, strength, per_step", [("single", 1.0, 1), ("blend", 1.0, 2), ("single", 1.5, 2)])
def test_one_region_prompt_takes_one_pass(mode, strength, per_step):
    m = object.__new__(g.WanFill)
    m.device, m.dtype = torch.device("cpu"), torch.float32
    m.transformer = types.SimpleNamespace(config=types.SimpleNamespace(vace_layers=[0], in_channels=16))
    m.prompts = types.SimpleNamespace(get=lambda text: text)
    steps = types.SimpleNamespace(timesteps=torch.arange(3), set_timesteps=lambda *a, **k: None,
                                  step=lambda eps, t, x, return_dict: (x,))
    m.scheduler, used = steps, []
    m._region_weights = lambda masks, shape: {"highlight": torch.ones(shape), "shadow": torch.zeros(shape)}
    m._predict = lambda x, t, embeds, ctx, scale: used.append(embeds) or torch.zeros_like(x)
    s = g.FillSettings(steps=3, prompt_highlight="sky", prompt_pass=mode, prompt_strength=strength)
    m.denoise(torch.zeros(1, 96, 1, 4, 4), s, {"highlight": None})
    assert len(used) == 3 * per_step
    if per_step == 1:
        assert set(used) == {"sky"}


def test_a_highlight_prompt_never_reaches_a_shadow_fill_without_a_prompt():
    m = object.__new__(g.WanFill)
    m.device, m.dtype = torch.device("cpu"), torch.float32
    m.transformer = types.SimpleNamespace(config=types.SimpleNamespace(vace_layers=[0], in_channels=16))
    m.prompts = types.SimpleNamespace(get=lambda text: text)
    steps = []
    m.scheduler = types.SimpleNamespace(timesteps=torch.arange(1), set_timesteps=lambda *a, **k: None,
                                        step=lambda eps, t, x, return_dict: steps.append(eps) or (x,))

    def halves(masks, shape):
        high, low = torch.zeros(shape), torch.zeros(shape)
        high[..., :2, :], low[..., 2:, :] = 1, 1
        return {"highlight": high, "shadow": low}
    m._region_weights = halves
    m._predict = lambda x, t, embeds, ctx, scale: torch.full_like(x, 1.0 if embeds == "sky" else 0.0)
    m.denoise(torch.zeros(1, 96, 1, 4, 4), g.FillSettings(steps=1, prompt_highlight="sky", prompt_pass="single"), {"x": 1})
    assert (steps[0][..., :2, :] == 1).all(), "the highlights follow their prompt"
    assert (steps[0][..., 2:, :] == 0).all(), "the shadows keep the base prompt"


def test_every_preset_ends_with_the_words_the_lora_was_trained_under():
    for p in rp.PRESETS:
        assert p.text.endswith(rp.HIGHLIGHT_TAIL if p.region == "highlight" else rp.SHADOW_TAIL)
        assert "scene-referred high dynamic range footage" in g.BASE_PROMPT and "scene-referred" in p.text


def test_the_nodes_run_rudras_settings():
    from radiance.nodes.hdr import rudra_aifill, rudra_rerender
    assert rudra_rerender.RadianceSDRToHDRAIFillRerender.INPUT_TYPES()["optional"]["steps"][1]["default"] == 20
    assert tuple(rudra_aifill.FALLBACK_CHOICES) == g.FALLBACKS
