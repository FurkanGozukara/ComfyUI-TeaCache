"""CPU tests for the MiniMax H3 fast motion fix: no model weights, and the GPU is hidden before torch loads.

Run with ComfyUI's venv:  python -I tests/test_minimax_h3_fast_motion.py   (pytest also collects it)
ComfyUI's root comes from COMFYUI_ROOT, or the custom_nodes parent of this repo.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before torch is imported: nothing here may touch a GPU

import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
for candidate in (os.environ.get("COMFYUI_ROOT"), ROOT.parents[1]):
    if candidate and (Path(candidate) / "comfy").is_dir():
        sys.path.insert(0, str(candidate))
        break

import comfy.cli_args  # noqa: E402

comfy.cli_args.args.cpu = True
with mock.patch("torch.cuda.is_available", return_value=False):
    import comfy.model_base
    import comfy.model_sampling
    import comfy.nested_tensor
    import comfy.sampler_helpers
    import comfy.samplers
    import comfy.utils
    from comfy_extras.nodes_minimax_h3 import temporal_shape

    spec = importlib.util.spec_from_file_location("fast_motion_under_test", ROOT / "minimax_h3/fast_motion.py")
    fm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fm)

SR = 32000  # the H3 audio VAE's rate
SPF = SR / 24
# the worked example: 124 frames, hot latents 10, 11 and 14, economy (q 0.85, peak 3, bridge 8)
EXAMPLE_RUNS = [(1, 30), (2, 4), (3, 17), (2, 1), (1, 72)]


def tearDownModule():
    assert not torch.cuda.is_initialized(), "the tests must stay on the CPU"


def expand(runs):
    return [h for h, c in runs for _ in range(c)]


def example_profile():
    profile = torch.ones(37)
    profile[[10, 11, 14]] = 5.0
    return profile


def burst_latent(latent_t=37, burst=(18, 19, 20), seed=0):
    """Smooth drift (zero third difference) plus faint noise, and a burst of large changes on a few latents."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(latent_t, dtype=torch.float32).view(1, 1, -1, 1, 1)
    base = torch.randn(1, 24, 1, 6, 8, generator=g)
    slope = torch.randn(1, 24, 1, 6, 8, generator=g) * 0.05
    v = base + slope * t + 0.01 * torch.randn(1, 24, latent_t, 6, 8, generator=g)
    for k in burst:
        v[:, :, k] += torch.randn(1, 24, 6, 8, generator=g)
    return v


def dominant_hz(x, sr):
    x = x - x.mean()
    spectrum = torch.fft.rfft(x * torch.hann_window(x.shape[-1], dtype=x.dtype)).abs()
    return spectrum.argmax().item() * sr / x.shape[-1]


def sine(freq, samples, rows=2, sr=SR):
    t = torch.arange(samples, dtype=torch.float32) / sr
    return torch.sin(2 * math.pi * freq * t).expand(rows, -1).clone()


class ClockTests(unittest.TestCase):
    def test_token_clock(self):
        self.assertEqual(fm.token_starts(37)[-1], 124)
        self.assertEqual(fm.token_starts(7), [0, 1, 5, 9, 13, 17, 18, 22])
        self.assertEqual(fm.latent_frames(124), 37)
        self.assertEqual(fm.latent_frames(175), 52)

    def test_legal_lengths(self):
        for n, legal in ((1, 39), (22, 39), (39, 39), (40, 56), (124, 124), (163, 175)):
            self.assertEqual(fm.legal_length(n), legal)
        for n in range(1, 400):
            length = fm.legal_length(n)
            self.assertEqual(length % 17, 5)
            self.assertGreaterEqual(length, max(n, 39))
            self.assertLess(length - max(n, 39), 17)
            self.assertEqual(temporal_shape(length)[:2], (length, fm.latent_frames(length)))


class OracleTests(unittest.TestCase):
    def test_worked_example(self):
        holds, hot = fm.hold_plan(example_profile(), 0.85, 3, 8)
        self.assertEqual(hot, [10, 11, 14])
        self.assertEqual(holds[8:17], [1, 2, 3, 3, 3, 3, 3, 2, 1])
        self.assertEqual(sum(h > 1 for h in holds), 7)
        world = fm.frame_holds(holds, 124)
        self.assertEqual(fm.hold_runs(world), EXAMPLE_RUNS)
        used = fm.smear_holds(world)
        self.assertEqual(sum(world), 163)
        self.assertEqual(sum(used), 175)  # the long calm tail is kept: the 12 missing frames freeze the last frame
        self.assertEqual(used[:-1], world[:-1])
        self.assertEqual(used[-1], 13)

    def test_bridge(self):
        holds, _ = fm.hold_plan(example_profile(), 0.85, 3, 2)  # the gap 11 -> 14 is too wide to bridge
        self.assertEqual(holds[9:16], [2, 3, 3, 2, 2, 3, 2])
        holds, _ = fm.hold_plan(example_profile(), 0.85, 3, 0)
        self.assertEqual(holds[9:16], [2, 3, 3, 2, 2, 3, 2])

    def test_ramp_shoulders(self):
        profile = torch.ones(37)
        profile[20] = 9.0
        holds, hot = fm.hold_plan(profile, 0.9, 4, 8)
        self.assertEqual(hot, [20])
        self.assertEqual(holds[16:25], [1, 1, 2, 3, 4, 3, 2, 1, 1])
        for d_max in (2, 3, 5, 8):
            holds, _ = fm.hold_plan(torch.rand(52, generator=torch.Generator().manual_seed(d_max)), 0.8, d_max, 3)
            self.assertEqual(max(holds), d_max)
            self.assertTrue(all(abs(a - b) <= 1 for a, b in zip(holds, holds[1:])), holds)

    def test_finds_the_burst(self):
        for mode in ("jerk", "motion energy", "jerk, camera-compensated"):
            with self.subTest(mode=mode):
                profile = fm.motion_profile(burst_latent(), mode)
                self.assertEqual(profile.shape, (37,))
                for phase in range(5):
                    self.assertAlmostEqual(profile[phase::5].mean().item(), 1.0, places=5)
                holds, hot = fm.hold_plan(profile, 0.9, 3, 8)  # the top ~4 latents
                self.assertTrue(hot and all(15 <= t <= 22 for t in hot), hot)
                slowed = [t for t, h in enumerate(holds) if h > 1]
                self.assertTrue(all(13 <= t <= 24 for t in slowed), slowed)
                world = fm.frame_holds(holds, 124)
                starts = fm.token_starts(37)
                self.assertTrue(all(h == 1 for h in world[:starts[13]] + world[starts[25]:]))

    def test_subject_trajectory(self):
        # an energy blob moving right at constant speed that turns back abruptly at latent 18
        ys, xs = torch.meshgrid(torch.arange(16.0), torch.arange(32.0), indexing="ij")
        path = [4 + 0.6 * t if t <= 18 else 4 + 0.6 * 18 - 0.6 * (t - 18) for t in range(37)]
        v = torch.stack([torch.exp(-((ys - 8) ** 2 + (xs - x) ** 2) / 8) for x in path], dim=0)
        v = v[None, None].expand(1, 4, 37, 16, 32)
        profile = fm.motion_profile(v, "subject trajectory")
        _, hot = fm.hold_plan(profile, 0.95, 3, 8)
        self.assertTrue(hot and all(16 <= t <= 20 for t in hot), hot)

    def test_camera_pan_is_not_fast_motion(self):
        g = torch.Generator().manual_seed(3)
        texture = torch.randn(24, 6, 10, generator=g)
        pan = torch.stack([texture.roll(t, dims=-1) for t in range(37)], dim=1)[None]  # one cell per latent
        self.assertTrue(fm.hold_plan(fm.motion_profile(pan, "jerk"), 0.85, 3, 8)[1])  # a plain profile flags the pan
        profile = fm.motion_profile(pan, "jerk, camera-compensated")
        self.assertEqual(profile.abs().max().item(), 0.0)
        holds, hot = fm.hold_plan(profile, 0.85, 3, 8)
        self.assertEqual((hot, max(holds)), ([], 1))
        for k in (18, 19, 20):
            pan[:, :, k] += 0.5 * torch.randn(24, 6, 10, generator=g)
        _, hot = fm.hold_plan(fm.motion_profile(pan, "jerk, camera-compensated"), 0.85, 3, 8)
        self.assertTrue(hot and all(15 <= t <= 22 for t in hot), hot)

    def test_calm_clip(self):
        still = torch.randn(1, 24, 1, 6, 8).expand(1, 24, 37, 6, 8)
        profile = fm.motion_profile(still)
        holds, hot = fm.hold_plan(profile, 0.85, 3, 8)
        self.assertEqual((hot, set(holds)), ([], {1}))
        used = fm.smear_holds(fm.frame_holds(holds, 124))
        self.assertEqual(used, [1] * 124)  # a plain re-render, nothing stretched
        short = fm.smear_holds([1] * 22)  # below the 39-frame minimum: the last frame is held
        self.assertEqual((sum(short), short[-1]), (39, 18))
        self.assertEqual(fm.motion_profile(torch.randn(1, 24, 2, 4, 4)).tolist(), [0.0, 0.0])


class SmearRecoverTests(unittest.TestCase):
    def test_round_trip_is_exact(self):
        g = torch.Generator().manual_seed(1)
        for frames in (5, 22, 39, 124, 192, 243):
            for trial in range(4):
                holds = torch.randint(1, 5, (frames,), generator=g).tolist()
                if trial == 0:
                    holds = [1] * frames
                with self.subTest(frames=frames, trial=trial):
                    used = fm.smear_holds(holds, expand_to_end=trial % 2 == 0)
                    dilated = sum(used)
                    self.assertEqual(dilated, fm.legal_length(sum(holds)) if trial % 2 else dilated)
                    self.assertEqual((dilated % 17, dilated >= 39), (5, True))
                    self.assertTrue(all(u >= h for u, h in zip(used, holds)))
                    images = torch.rand(frames, 3, 2, 3, generator=g)
                    smeared = images[fm.smear_index(used)]
                    self.assertEqual(smeared.shape[0], dilated)
                    self.assertTrue(torch.equal(smeared[fm.recover_index(used)], images))

    def test_expand_to_end(self):
        holds = [1] * 100 + [2] * 10 + [1] * 14  # a short calm tail after a slowed span
        used = fm.smear_holds(holds)
        self.assertEqual(sum(used), 158)
        self.assertEqual(used, [1] * 100 + [2] * 14 + [3] * 10)
        self.assertEqual(fm.smear_holds(holds, expand_to_end=False)[-1], 8)  # without it the last frame freezes

    def test_hot_last_frame(self):
        used = fm.smear_holds([1] * 120 + [3] * 4)
        self.assertEqual((sum(used), used[-1]), (141, 12))


class AudioTests(unittest.TestCase):
    def test_lengths_are_exact(self):
        g = torch.Generator().manual_seed(2)
        maps = [fm.smear_holds(expand(EXAMPLE_RUNS)), fm.smear_holds([1] * 22),
                fm.smear_holds(torch.randint(1, 5, (124,), generator=g).tolist())]
        for used in maps:
            runs = fm.hold_runs(used)
            world, dilated = len(used), sum(used)
            for extra in (0, 267, -500):  # the VAE decodes a little long; a truncated track must still fit
                with self.subTest(world=world, dilated=dilated, extra=extra):
                    wave = torch.randn(2, round(world * SPF) + extra, generator=g)
                    smeared = fm.stretch_audio(wave, SR, runs)
                    self.assertEqual(smeared.shape, (2, round(dilated * SPF)))
                    back = fm.stretch_audio(torch.randn(2, round(dilated * SPF) + extra, generator=g), SR, runs, inverse=True)
                    self.assertEqual(back.shape, (2, round(world * SPF)))
                    self.assertTrue(torch.isfinite(smeared).all() and torch.isfinite(back).all())

    def test_pitch_is_kept(self):
        used = fm.smear_holds(expand(EXAMPLE_RUNS))
        runs = fm.hold_runs(used)
        wave = sine(440.0, round(124 * SPF))
        smeared = fm.stretch_audio(wave, SR, runs)
        span = smeared[0, round(40 * SPF):round(85 * SPF)]  # inside the 3x run (dilated frames 38-88)
        self.assertAlmostEqual(dominant_hz(span, SR), 440.0, delta=2.0)
        self.assertAlmostEqual(dominant_hz(smeared[1], SR), 440.0, delta=2.0)
        rms = span.pow(2).mean().sqrt().item()
        self.assertAlmostEqual(rms, math.sqrt(0.5), delta=0.12)
        back = fm.stretch_audio(smeared, SR, runs, inverse=True)
        self.assertAlmostEqual(dominant_hz(back[0], SR), 440.0, delta=2.0)
        self.assertAlmostEqual(dominant_hz(back[0, round(36 * SPF):round(48 * SPF)], SR), 440.0, delta=4.0)

    def test_timing_follows_the_holds(self):
        used = fm.smear_holds(expand(EXAMPLE_RUNS))
        runs = fm.hold_runs(used)
        world = round(124 * SPF)
        for first, dilated_first, frames in ((80, 119, 5), (40, 56, 15)):  # after the slowed span; inside the 3x run
            with self.subTest(first=first):
                wave = torch.zeros(1, world)
                a, b = round(first * SPF), round((first + 5) * SPF)
                wave[0, a:b] = sine(1000.0, b - a, rows=1)[0]
                smeared = fm.stretch_audio(wave, SR, runs)[0]
                energy = smeared.pow(2)
                centre = (energy * torch.arange(energy.shape[0])).sum() / energy.sum() / SPF
                self.assertAlmostEqual(centre.item(), dilated_first + frames / 2, delta=1.0)
                back = fm.stretch_audio(smeared[None], SR, runs, inverse=True)[0].pow(2)
                centre = (back * torch.arange(back.shape[0])).sum() / back.sum() / SPF
                self.assertAlmostEqual(centre.item(), first + 2.5, delta=1.0)

    def test_phase_vocoder_matches_torchaudio(self):
        try:
            import torchaudio.functional as taf
        except ImportError:
            self.skipTest("torchaudio is not installed")
        g = torch.Generator().manual_seed(4)
        spec = torch.complex(torch.randn(2, 1025, 40, generator=g), torch.randn(2, 1025, 40, generator=g))
        advance = torch.linspace(0, math.pi * fm.HOP, 1025)[:, None]
        for rate in (0.5, 1 / 3, 0.37, 2.0, 3.0):  # (torchaudio returns its input unchanged at rate 1)
            ours, ref = fm.phase_vocoder(spec, rate, advance), taf.phase_vocoder(spec, rate, advance)
            self.assertEqual(ours.shape, ref.shape)
            self.assertTrue(torch.allclose(ours, ref, atol=1e-5), rate)

    def test_mix(self):
        new = {"waveform": torch.ones(1, 2, 1000), "sample_rate": SR}
        original = {"waveform": torch.zeros(1, 1, 1200), "sample_rate": SR}
        out = fm.mix_audio(new, original, 0.75)
        self.assertEqual(out["waveform"].shape, (1, 2, 1000))
        self.assertTrue(torch.allclose(out["waveform"], torch.full((1, 2, 1000), 0.25)))


class FakeH3:
    """The mask surface of comfy.model_base.MiniMaxH3 without building the model."""
    diffusion_model = types.SimpleNamespace(patch_size=(1, 2, 2))
    _pool_masks_to_token_grid = comfy.model_base.MiniMaxH3._pool_masks_to_token_grid
    _token_grid_masks = comfy.model_base.MiniMaxH3._token_grid_masks
    _denoise_mask_values = comfy.model_base.MiniMaxH3._denoise_mask_values


class LatentTests(unittest.TestCase):
    def test_init_latent_and_noise_mask(self):
        for audio_len in (290, 300):
            video = torch.randn(1, 24, 52, 4, 6)
            init = fm.v2v_latent(video, torch.randn(1, 32, 2, audio_len), 175, 0.5)
            v, a = init["samples"].unbind()
            vm, am = init["noise_mask"].unbind()
            self.assertEqual(temporal_shape(175)[2], 292)
            self.assertEqual((tuple(v.shape), tuple(a.shape)), ((1, 24, 52, 4, 6), (1, 32, 2, 292)))
            self.assertEqual((tuple(vm.shape), tuple(am.shape)), ((1, 1, 52, 4, 6), (1, 1, 2, 292)))
            self.assertTrue(bool((vm == 1).all()) and bool((am == 0.5).all()))
            if audio_len < 292:
                self.assertEqual(a[..., audio_len:].abs().max().item(), 0.0)
            # what CFGGuider.sample does with a nested noise mask, then what the H3 model receives
            shapes = [x.shape for x in init["samples"].unbind()]
            masks = [comfy.sampler_helpers.prepare_mask(m, s, "cpu") for m, s in zip(init["noise_mask"].unbind(), shapes)]
            packed, _ = comfy.utils.pack_latents(masks)
            latent, _ = comfy.utils.pack_latents(init["samples"].unbind())
            self.assertEqual(packed.shape, latent.shape)
            values = FakeH3()._denoise_mask_values(packed, shapes)
            self.assertEqual(set(values), {"audio_denoise_mask"})
            self.assertTrue(bool((values["audio_denoise_mask"] == 0.5).all()))
        with self.assertRaises(ValueError):
            fm.v2v_latent(torch.randn(1, 24, 37, 4, 6), torch.randn(1, 32, 2, 292), 175, 0.5)

    def test_strip_keyframes(self):
        emb = torch.zeros(1, 3, 8)
        cond = [[emb, {"minimax_keyframes": [{"resolved_frame_index": 0}, {"resolved_frame_index": 123}],
                       "minimax_refs": [{"kind": "image"}], "minimax_token_tags": [1, 2]}]]
        out, removed = fm.strip_keyframes(cond)
        self.assertEqual(removed, 2)
        self.assertEqual(set(out[0][1]), {"minimax_refs", "minimax_token_tags"})
        self.assertIs(out[0][1]["minimax_refs"], cond[0][1]["minimax_refs"])
        self.assertIn("minimax_keyframes", cond[0][1])


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        settings = types.SimpleNamespace(sampling_settings={"shift": 12.0, "audio_shift": 3.0})
        sampling = comfy.model_sampling.ModelSamplingAV(settings)
        self.model = types.SimpleNamespace(get_model_object=lambda name: sampling)
        self.sampling = sampling

    def test_tail_of_the_full_schedule(self):
        node = fm.MiniMaxH3InjectSigmas()
        for scheduler in ("simple", "beta", "normal"):
            full = comfy.samplers.calculate_sigmas(self.sampling, scheduler, 8).cpu()
            (sigmas,) = node.run(self.model, scheduler, 8, 0.5)
            self.assertTrue(torch.equal(sigmas, full[-5:]))
        (sigmas,) = node.run(self.model, "beta", 8, 0.5)
        self.assertTrue(torch.allclose(sigmas, torch.tensor([0.9234, 0.8553, 0.7207, 0.4249, 0.0]), atol=1e-3), sigmas)

    def test_rounding(self):
        node = fm.MiniMaxH3InjectSigmas()
        for total, inject, steps in ((8, 0.5, 4), (5, 0.5, 3), (10, 0.35, 4), (8, 0.05, 1), (8, 1.0, 8)):
            self.assertEqual(node.run(self.model, "simple", total, inject)[0].shape[-1], steps + 1)

    def test_merged_duplicate_steps(self):
        short = torch.tensor([1.0, 0.9, 0.7, 0.4, 0.2, 0.0])  # 8 steps asked, 5 left after merging duplicates
        with mock.patch.object(comfy.samplers, "calculate_sigmas", return_value=short):
            self.assertTrue(torch.equal(fm.MiniMaxH3InjectSigmas().run(self.model, "beta", 8, 0.5)[0], short[-5:]))
            self.assertTrue(torch.equal(fm.MiniMaxH3InjectSigmas().run(self.model, "beta", 8, 1.0)[0], short))


class FakeVae:
    """16x spatial, 17k+5 frames <-> 5k+2 latents; records what it encodes."""

    def __init__(self):
        self.encoded = []

    def decode(self, latent):
        frames = fm.token_starts(latent.shape[2])[-1]
        value = latent.mean(dim=(0, 1, 3, 4)).sigmoid()
        per_frame = value[fm.frame_holds(list(range(latent.shape[2])), frames)]
        return per_frame.view(1, -1, 1, 1, 1).expand(1, frames, latent.shape[3] * 16, latent.shape[4] * 16, 3).clone()

    def encode(self, frames):
        self.encoded.append((frames.shape, frames.dtype))
        n, h, w, _ = frames.shape
        assert n % 17 == 5, n
        return torch.full((1, 24, fm.latent_frames(n), h // 16, w // 16), 0.25)


class FakeAudioVae:
    audio_sample_rate = SR

    def decode(self, latent):  # [B, 32, 2, T] -> [B, samples, 2]
        n = latent.shape[-1] * 800
        return sine(440.0, n).movedim(0, -1)[None] * 0.1

    def encode(self, wave):  # [B, samples, 2] -> [B, 32, 2, T]
        return torch.zeros(1, 32, 2, math.ceil(wave.shape[1] / 800))


class FakeGuider:
    calls = []

    def __init__(self, model):
        self.model_patcher = model

    def set_conds(self, positive):
        self.positive = positive

    def sample(self, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
        FakeGuider.calls.append({"positive": self.positive, "noise": noise, "latent": latent_image, "mask": denoise_mask, "seed": seed})
        return latent_image


class NodeTests(unittest.TestCase):
    def run_node(self, latent, **kwargs):
        FakeGuider.calls.clear()
        vae = FakeVae()
        samples = {"samples": comfy.nested_tensor.NestedTensor((latent, torch.zeros(1, 32, 2, temporal_shape(124)[2])))}
        positive = [[torch.zeros(1, 3, 8), {"minimax_keyframes": [{"resolved_frame_index": 0}], "minimax_refs": [{"kind": "image"}]}]]
        args = dict(model=object(), positive=positive, samples=samples, vae=vae, audio_vae=FakeAudioVae(), noise_seed=7,
                    width=192, height=128, sampler=None, sigmas=torch.tensor([0.92, 0.85, 0.72, 0.42, 0.0]),
                    quality="economy", audio="blend, favour original")
        args.update(kwargs)
        with mock.patch.object(fm, "Guider_Basic", FakeGuider), \
                mock.patch.object(fm.latent_preview, "prepare_callback", return_value=None):
            images, audio, stage1, report = fm.MiniMaxH3FastMotionRerender().run(**args)
        return images, audio, stage1, report, vae, FakeGuider.calls[0]

    def test_fast_clip(self):
        images, audio, stage1, report, vae, call = self.run_node(burst_latent(burst=(18, 19, 20))[:, :, :, :4, :6])
        self.assertEqual(tuple(images.shape), (124, 128, 192, 3))
        self.assertEqual(tuple(stage1.shape), (124, 128, 192, 3))
        (shape, dtype), = vae.encoded
        dilated = shape[0]
        self.assertTrue(dilated > 124 and dilated % 17 == 5)
        self.assertEqual(dtype, torch.float16)
        self.assertEqual(audio["waveform"].shape, (1, 2, round(124 * SPF)))
        self.assertEqual(audio["sample_rate"], SR)
        v, a = call["latent"].unbind()
        self.assertEqual(tuple(v.shape), (1, 24, fm.latent_frames(dilated), 8, 12))
        self.assertEqual(a.shape[-1], temporal_shape(dilated)[2])
        self.assertEqual(call["noise"].unbind()[0].shape, v.shape)
        self.assertTrue(bool((call["mask"].unbind()[1] == 0.5).all()))
        self.assertEqual(set(call["positive"][0][1]), {"minimax_refs"})
        self.assertEqual(call["seed"], 7)
        for text in ("dilated length", "hold runs", "dropped 1 first/last-frame", "slowed with bridges"):
            self.assertIn(text, report)

    def test_calm_clip_is_a_plain_rerender(self):
        still = torch.randn(1, 24, 1, 4, 6).expand(1, 24, 37, 4, 6).clone()
        images, audio, _, report, vae, _ = self.run_node(still, audio="keep original")
        self.assertEqual(vae.encoded[0][0][0], 124)
        self.assertEqual(tuple(images.shape), (124, 128, 192, 3))
        self.assertIn("no fast motion found", report)
        self.assertEqual(audio["waveform"].shape[-1], temporal_shape(124)[2] * 800)  # the original track, untouched

    def test_abstain_and_overrides(self):
        latent = burst_latent()[:, :, :, :4, :6]
        _, _, _, report, vae, _ = self.run_node(latent, abstain_below=50.0)
        self.assertIn("abstained", report)
        self.assertEqual(vae.encoded[0][0][0], 124)
        _, audio, _, report, vae, _ = self.run_node(latent, q=0.95, d_max=2, protect_tail=30, audio="new only",
                                                    profile="jerk, camera-compensated")
        self.assertIn("q 0.95, peak hold 2", report)
        self.assertEqual(audio["waveform"].shape[-1], round(124 * SPF))


if __name__ == "__main__":
    unittest.main(verbosity=2)
