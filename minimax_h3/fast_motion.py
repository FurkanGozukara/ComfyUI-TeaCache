"""MiniMax H3 fast motion fix: re-render fast action on a locally slowed clock (a test-time temporal upsample).

H3 codes every 17 pixel frames as 5 video latents that cover 1, 4, 4, 4, 4 frames (legal clips are 17k+5 frames).
A latent that covers four frames has to hold four poses, so fast action (flips, sword arcs, whip-fast reversals)
smears into rope-like blobs, and re-denoising at the same timing keeps the smear. The fix:

1. find the latents where the motion is too fast: the third time difference ("jerk") of the stage-1 video latent,
   normalised per position in the 1, 4, 4, 4, 4 pattern, thresholded at a quantile, gaps bridged, edges ramped;
2. hold each pixel frame there an integer number of times (local slow motion), padded to the 17k+5 grid;
3. re-encode the stretched clip and re-render it video-to-video on a truncated schedule, the audio stream seeded
   with the soundtrack stretched the same way (pitch kept) and held half-way to it;
4. keep the first frame of every hold group (back to real time, exactly) and compress the new soundtrack back.

The stretched clip is presented on H3's normal time axis, so background motion inside slowed spans can come back a
little fast after recovery.
"""

import bisect
import itertools
import logging
import math

import torch
import torch.nn.functional as F

import comfy.audio
import comfy.model_management
import comfy.nested_tensor
import comfy.samplers
import comfy.utils
import latent_preview
import nodes
from comfy.ldm.minimax.model import FRAME_PER_TOKEN
from comfy_extras.nodes_audio import vae_decode_audio
from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise
from comfy_extras.nodes_minimax_h3 import FPS, temporal_shape

QUALITY_PRESETS = {  # quantile counted as fast, peak hold
    "economy": (0.85, 3),
    "balanced": (0.75, 4),
    "max quality": (0.70, 4),
}
AUDIO_SOURCES = {  # share of the original soundtrack in the output
    "keep original": 1.0,
    "blend, favour original": 0.75,
    "blend, favour new": 0.25,
    "new only": 0.0,
}
PROFILES = ["jerk", "jerk, camera-compensated", "motion energy", "subject trajectory"]
CALM_TAIL = 17  # a calm tail up to this many frames after the last slowed span is slowed with it
CAMERA_SEARCH = 3  # latent cells searched around the previous frame's camera shift
CROSSFADE_SECONDS = 0.005
N_FFT, HOP = 2048, 512


# ---- H3 clock ----

def token_starts(latent_t):
    """Pixel frame each video latent starts at, plus the end of the last one (37 latents -> 0, 1, 5, ... 120, 124)."""
    return [0] + list(itertools.accumulate(FRAME_PER_TOKEN[k % 5] for k in range(latent_t)))


def legal_length(frames):
    """Shortest legal H3 clip (17k+5 frames, at least 39) that holds `frames` frames."""
    return 17 * max(2, -(-(frames - 5) // 17)) + 5


def latent_frames(frames):
    return (frames - 5) // 17 * 5 + 2


# ---- jerk oracle ----

def _edge_padded(values, order):
    """A length T-order difference series back to one value per latent, centred like the difference."""
    lead = order // 2
    return F.pad(values[None, None], (lead, order - lead), mode="replicate")[0, 0]


def _camera_aligned(v):
    """v [T, C, h, w] with each latent rolled onto the previous aligned one (integer cells, mean |diff| search)."""
    out, dy, dx = [v[0]], 0, 0
    for frame in v[1:]:
        err, dy, dx = min(((frame.roll((y, x), dims=(-2, -1)) - out[-1]).abs().mean().item(), y, x)
                          for y in range(dy - CAMERA_SEARCH, dy + CAMERA_SEARCH + 1)
                          for x in range(dx - CAMERA_SEARCH, dx + CAMERA_SEARCH + 1))
        out.append(frame.roll((dy, dx), dims=(-2, -1)))
    return torch.stack(out)


def motion_profile(video, mode="jerk"):
    """One motion score per video latent of [B, C, T, h, w], each position of the 1, 4, 4, 4, 4 pattern
    normalised to mean 1 (the four-frame latents would otherwise always score higher)."""
    v = video.detach().float().cpu().movedim(2, 0).flatten(1, 2)  # [T, B*C, h, w]
    if v.shape[0] < 4:  # too short for a third difference: nothing to slow down
        return torch.zeros(v.shape[0])
    if mode == "subject trajectory":
        energy = v.abs().mean(dim=1)
        energy = energy - energy.flatten(1).amin(dim=1)[:, None, None]
        weight = energy.flatten(1).sum(dim=1).clamp(min=1e-12)
        ys = torch.arange(energy.shape[1], dtype=energy.dtype)
        xs = torch.arange(energy.shape[2], dtype=energy.dtype)
        path = torch.stack([(energy.sum(dim=2) * ys).sum(dim=1), (energy.sum(dim=1) * xs).sum(dim=1)], dim=1) / weight[:, None]
        profile = _edge_padded(torch.diff(path, n=3, dim=0).norm(dim=1), 3)
    else:
        order = 1 if mode == "motion energy" else 3
        if mode == "jerk, camera-compensated":
            v = _camera_aligned(v)
        profile = _edge_padded(torch.diff(v, n=order, dim=0).abs().flatten(1).mean(dim=1), order)
    for phase in range(5):
        mean = profile[phase::5].mean()
        if mean > 0:
            profile[phase::5] /= mean
    return profile


def hold_plan(profile, q, d_max, bridge):
    """Per-latent holds: latents at or above the profile's q quantile get d_max, gaps of up to `bridge` latents
    between them are filled, and linear shoulders d_max-1 ... 2 make neighbours differ by at most 1.
    A latent tied with the calmest one is never fast, so a flat profile (a still clip) slows nothing."""
    threshold = torch.quantile(profile, q).item()
    floor = profile.min().item()
    hot = [t for t, p in enumerate(profile.tolist()) if p >= threshold and p > floor]
    holds = [1] * len(profile)
    for t in hot:
        holds[t] = d_max
    for a, b in zip(hot, hot[1:]):
        if 1 < b - a <= bridge:
            holds[a:b + 1] = [d_max] * (b - a + 1)
    for _ in range(d_max - 1):
        padded = [1] + holds + [1]
        holds = [max(h, max(padded[t], padded[t + 2]) - 1) for t, h in enumerate(holds)]
    return holds, hot


def frame_holds(latent_holds, frames):
    """Latent holds -> one hold per pixel frame through the 1, 4, 4, 4, 4 clock."""
    starts = token_starts(len(latent_holds))
    return [latent_holds[min(bisect.bisect_right(starts, f) - 1, len(latent_holds) - 1)] for f in range(frames)]


# ---- time smear and exact recovery ----

def smear_holds(holds, expand_to_end=True):
    """The holds actually used: sum padded up to the 17k+5 grid.

    expand_to_end: a calm tail of up to CALM_TAIL frames right after the last slowed span is slowed at that span's
    rate, and the frames the grid still needs are spread over span and tail, instead of freezing the last frame
    for up to 16 extra frames. Whatever is still missing is added to the last frame's hold."""
    holds = list(holds)
    n = len(holds)
    tail = next((i for i, h in enumerate(reversed(holds)) if h != 1), n)
    if expand_to_end and 0 < tail <= CALM_TAIL and tail < n:
        rate = holds[n - tail - 1]
        start = n - tail - 1
        while start > 0 and holds[start - 1] == rate:
            start -= 1
        span = n - start
        holds[start:] = [rate] * span
        extra, rem = divmod(legal_length(sum(holds)) - sum(holds), span)
        holds[start:] = [rate + extra + (i >= span - rem) for i in range(span)]
    holds[-1] += legal_length(sum(holds)) - sum(holds)
    return holds


def smear_index(holds):
    """Source frame of every frame of the stretched clip."""
    return [i for i, h in enumerate(holds) for _ in range(h)]


def recover_index(holds):
    """First frame of every hold group of the stretched clip: one per real frame."""
    return [0] + list(itertools.accumulate(holds))[:-1]


def hold_runs(holds):
    return [(h, len(list(group))) for h, group in itertools.groupby(holds)]


# ---- audio ----

def phase_vocoder(spec, rate, phase_advance):
    """Time-scale a complex STFT [..., freq, frames] by 1/rate with the pitch kept: output frames sit at
    t = 0, rate, 2*rate, ...; magnitudes are interpolated between frames floor(t) and floor(t)+1, and every frame
    advances the phase by the expected hop plus the measured deviation, wrapped to (-pi, pi]."""
    times = torch.arange(0, spec.shape[-1], rate, device=spec.device, dtype=spec.real.dtype)
    frac = times % 1.0
    first_phase = spec[..., :1].angle()
    spec = F.pad(spec, (0, 2))
    left = spec.index_select(-1, times.long())
    right = spec.index_select(-1, times.long() + 1)
    delta = right.angle() - left.angle() - phase_advance
    delta = delta - 2 * math.pi * torch.round(delta / (2 * math.pi)) + phase_advance
    phase = torch.cumsum(torch.cat([first_phase, delta[..., :-1]], dim=-1), dim=-1)
    magnitude = frac * right.abs() + (1 - frac) * left.abs()
    return torch.polar(magnitude, phase)


def time_stretch(x, length):
    """x [rows, n] stretched or squeezed to exactly `length` samples, pitch kept."""
    n = x.shape[-1]
    window = torch.hann_window(N_FFT, dtype=x.dtype, device=x.device)
    spec = torch.stft(x, N_FFT, HOP, window=window, center=True, return_complex=True,
                      pad_mode="reflect" if n > N_FFT // 2 else "constant")
    # never fewer output frames than istft needs for `length`, so a short last run is not zero-padded
    rate = min(n / length, spec.shape[-1] * HOP / (length + HOP))
    advance = torch.linspace(0, math.pi * HOP, spec.shape[-2], dtype=x.dtype, device=x.device)[:, None]
    return torch.istft(phase_vocoder(spec, rate, advance), N_FFT, HOP, window=window, center=True, length=length)


def _fit(x, n):
    return x[..., :n] if x.shape[-1] >= n else F.pad(x, (0, n - x.shape[-1]))


def stretch_audio(wave, sample_rate, runs, inverse=False):
    """wave [rows, n] stretched run by run along a hold map: `count` frames held `hold` times become `hold` times
    longer (inverse: `hold` times shorter again), pitch kept. Run edges sit on rounded cumulative frame times, so
    the result is exactly round(frames * sample_rate / 24) samples, and each run is joined to the previous one by
    an equal-power crossfade over audio pre-rolled from just before its start."""
    spf = sample_rate / FPS
    xfade = max(1, round(CROSSFADE_SECONDS * sample_rate))
    n = wave.shape[-1]
    out = wave.new_zeros(wave.shape[0], round(sum(c * (1 if inverse else h) for h, c in runs) * spf))
    src = dst = prev = 0
    for h, count in runs:
        src_frames, dst_frames = (count * h, count) if inverse else (count, count * h)
        s0, s1 = round(src * spf), round((src + src_frames) * spf)
        t0, t1 = round(dst * spf), round((dst + dst_frames) * spf)
        src, dst = src + src_frames, dst + dst_frames
        target = t1 - t0
        # crossfade f output samples over a pre-roll of p source samples, keeping the exact h ratio
        f = min(xfade, target, prev)
        if inverse:
            f = min(f, s0 // h)
            pre = f * h
        else:
            pre = min(f // h, s0)
            f = pre * h
        prev = target
        seg = wave[:, s0 - pre:min(s1, n)]
        if seg.shape[-1] == 0:
            continue
        want = f + target
        if h > 1:
            full = pre + s1 - s0  # the audio ran out before the run did: stretch what there is
            seg = time_stretch(seg, want if seg.shape[-1] == full else max(1, round(seg.shape[-1] * want / full)))
        seg = _fit(seg, want)
        if f:
            w = torch.arange(1, f + 1, dtype=out.dtype, device=out.device) * (math.pi / 2 / f)
            out[:, t0 - f:t0] = out[:, t0 - f:t0] * torch.cos(w) + seg[:, :f] * torch.sin(w)
        out[:, t0:t1] = seg[:, f:]
    return out


def stretch_audio_dict(audio, runs, inverse=False):
    wave = audio["waveform"]
    flat = wave.detach().float().cpu().reshape(-1, wave.shape[-1])
    out = stretch_audio(flat, audio["sample_rate"], runs, inverse)
    return {"waveform": out.reshape(*wave.shape[:-1], out.shape[-1]), "sample_rate": audio["sample_rate"]}


def mix_audio(new, original, original_share):
    """original_share of the original soundtrack plus the rest of the new one, cut to the shorter track."""
    ref = original["waveform"].float().cpu()
    if original["sample_rate"] != new["sample_rate"]:
        ref = comfy.audio.resample(ref, original["sample_rate"], new["sample_rate"])
    y = new["waveform"].float().cpu()
    n = min(y.shape[-1], ref.shape[-1])
    if ref.shape[:-1] != y.shape[:-1]:
        ref = ref.reshape(-1, ref.shape[-1])[:1].expand(*y.shape[:-1], ref.shape[-1])
    return {"waveform": torch.lerp(y[..., :n], ref[..., :n], original_share), "sample_rate": new["sample_rate"]}


# ---- re-render ----

def strip_keyframes(conditioning):
    """Drop the first/last-frame and audio guides (their frame indices point into the original timeline; the
    re-render latent already holds those frames). Reference images, videos and audio stay."""
    out, removed = [], 0
    for emb, opts in conditioning:
        removed += len(opts.get("minimax_keyframes") or [])
        out.append([emb, {k: v for k, v in opts.items() if k != "minimax_keyframes"}])
    return out, removed


def v2v_latent(video, audio, frames, audio_denoise):
    """The re-render's init AV latent and noise mask: the whole video regenerates from the stretched clip, the
    audio rows start from the stretched soundtrack and are held `1 - audio_denoise` of the way to it each step."""
    _, latent_t, audio_t = temporal_shape(frames)
    if video.shape[2] != latent_t:
        raise ValueError(f"the stretched clip encoded to {video.shape[2]} latent frames, expected {latent_t} for {frames} frames")
    audio = _fit(audio.to(video), audio_t)
    video_mask = torch.ones((1, 1) + tuple(video.shape[2:]), dtype=video.dtype, device=video.device)
    audio_mask = torch.full((1, 1) + tuple(audio.shape[2:]), float(audio_denoise), dtype=video.dtype, device=video.device)
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio)),
            "noise_mask": comfy.nested_tensor.NestedTensor((video_mask, audio_mask))}


def resize_frames(images, width, height, chunk=16):
    """[N, H, W, C] -> [N, height, width, 3] on the CPU with lanczos, a few frames at a time."""
    images = images[..., :3]
    if images.shape[1:3] == (height, width):
        return images.cpu()
    out = torch.empty((images.shape[0], height, width, 3), dtype=images.dtype)
    for i in range(0, images.shape[0], chunk):
        piece = images[i:i + chunk].cpu().movedim(-1, 1)
        out[i:i + chunk] = comfy.utils.common_upscale(piece, width, height, "lanczos", "disabled").clamp(0.0, 1.0).movedim(1, -1)
    return out


def _decode_video(vae, latent):
    images = vae.decode(latent)
    return images.reshape(-1, *images.shape[-3:]) if images.ndim == 5 else images


def _encode_audio(audio_vae, audio):
    wave = audio["waveform"]
    vae_rate = getattr(audio_vae, "audio_sample_rate", audio["sample_rate"])
    if audio["sample_rate"] != vae_rate:
        wave = comfy.audio.resample(wave, audio["sample_rate"], vae_rate)
    return audio_vae.encode(wave.movedim(1, -1))


def _spans(indices):
    groups = [[t for _, t in g] for _, g in itertools.groupby(enumerate(indices), key=lambda p: p[1] - p[0])]
    return ", ".join(f"{g[0]}" if len(g) == 1 else f"{g[0]}-{g[-1]}" for g in groups) or "none"


class MiniMaxH3FastMotionRerender:
    """Fix smeared fast motion of an H3 stage-1 result: slow the fast spans down, re-render, return to real time."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The MiniMax H3 model for the re-render (usually the upscale-stage model)."}),
                "positive": ("CONDITIONING", {"tooltip": "The positive conditioning. First/last-frame guides are dropped (the frames are already in the clip); references are kept."}),
                "samples": ("LATENT", {"tooltip": "The stage-1 video+audio latent to fix."}),
                "vae": ("VAE", {"tooltip": "The MiniMax H3 video VAE."}),
                "audio_vae": ("VAE", {"tooltip": "The MiniMax H3 audio VAE."}),
                "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
                "width": ("INT", {"default": 1376, "min": 32, "max": nodes.MAX_RESOLUTION, "step": 32,
                    "tooltip": "Output width. Larger than stage 1 = the re-render also upscales. Keep the stage-1 aspect ratio (frames are stretched)."}),
                "height": ("INT", {"default": 768, "min": 32, "max": nodes.MAX_RESOLUTION, "step": 32}),
                "sampler": ("SAMPLER",),
                "sigmas": ("SIGMAS", {"tooltip": "The re-render schedule, e.g. from MiniMax H3 Re-render Schedule (8 steps, inject 0.5)."}),
                "quality": (list(QUALITY_PRESETS), {"default": "economy",
                    "tooltip": "How much of the clip is slowed down for the re-render (plus soft edges and joined gaps). economy: the "
                               "fastest 15%, up to 3x (cheapest). balanced: the fastest 25%, up to 4x. max quality: the fastest 30%, up to 4x (slowest)."}),
                "audio": (list(AUDIO_SOURCES), {"default": "blend, favour original",
                    "tooltip": "Output soundtrack: the original, the re-rendered one, or a blend (favour original = 75% original)."}),
            },
            "optional": {
                "q": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.99, "step": 0.01, "advanced": True,
                    "tooltip": "0 = from the quality preset. Otherwise the share of the clip counted as calm: 0.85 slows the fastest 15%."}),
                "d_max": ("INT", {"default": 0, "min": 0, "max": 8, "step": 1, "advanced": True,
                    "tooltip": "0 = from the quality preset. Otherwise how many times the fastest frames are held (peak slow-motion factor)."}),
                "bridge": ("INT", {"default": 8, "min": 0, "max": 20, "step": 1, "advanced": True,
                    "tooltip": "Fast spans closer than this many latent frames are joined into one slowed span."}),
                "profile": (PROFILES, {"default": "jerk", "advanced": True,
                    "tooltip": "How fast motion is found. jerk: sudden changes of the latent. camera-compensated: the same after "
                               "removing whole-frame pans (use it for moving cameras). motion energy: plain change. subject trajectory: "
                               "sudden turns of the energy centre."}),
                "protect_tail": ("INT", {"default": 0, "min": 0, "max": 96, "step": 1, "advanced": True,
                    "tooltip": "Never slow the last N frames (e.g. a still ending)."}),
                "abstain_below": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.1, "advanced": True,
                    "tooltip": "Skip slowing when the peak motion score is below this many times the average (a calm clip): "
                               "the node then only re-renders. 0 = always slow the fastest part."}),
                "audio_denoise": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "advanced": True,
                    "tooltip": "How freely the re-render may change the soundtrack it starts from: 0 keeps it exactly, 1 invents new audio."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "IMAGE", "STRING")
    RETURN_NAMES = ("images", "audio", "stage1_images", "report")
    OUTPUT_TOOLTIPS = ("The fixed video at width x height, same frame count as stage 1.",
                       "The soundtrack, same length as the video.",
                       "Stage 1 decoded and resized to width x height, for a before/after comparison.",
                       "What was slowed down and what it cost.")
    FUNCTION = "run"
    CATEGORY = "SECourses/MiniMax H3"
    TITLE = "MiniMax H3 Fast Motion Fix (re-render fast action)"
    DESCRIPTION = ("Fixes fast action that MiniMax H3 smears (flips, fights, whip pans): the fast spans of the stage-1 clip "
                   "are slowed down, re-rendered video-to-video at width x height and returned to real time exactly. "
                   "Costs one re-render of the slowed clip: often 1.3-2x the frames, at most the peak hold (3x economy, 4x otherwise).")

    def run(self, model, positive, samples, vae, audio_vae, noise_seed, width, height, sampler, sigmas, quality, audio,
            q=0.0, d_max=0, bridge=8, profile="jerk", protect_tail=0, abstain_below=0.0, audio_denoise=0.5):
        latent = samples["samples"]
        if not latent.is_nested:
            raise ValueError("MiniMax H3 Fast Motion Fix needs the stage-1 MiniMax H3 video+audio latent.")
        video_latent = latent.unbind()[0]
        latent_t = video_latent.shape[2]
        preset_q, preset_d = QUALITY_PRESETS[quality]
        q = q or preset_q
        d_max = d_max or preset_d
        original_share = AUDIO_SOURCES[audio]

        scores = motion_profile(video_latent, profile)
        contrast = scores.max().item() / max(scores.mean().item(), 1e-8)
        abstained = abstain_below > 0 and contrast < abstain_below
        latent_holds, hot = ([1] * latent_t, []) if abstained else hold_plan(scores, q, d_max, bridge)
        del scores

        comfy.model_management.throw_exception_if_processing_interrupted()
        stage1 = resize_frames(_decode_video(vae, video_latent), width, height)
        frames = stage1.shape[0]
        world_holds = frame_holds(latent_holds, frames)
        if protect_tail:
            world_holds[-protect_tail:] = [1] * min(protect_tail, frames)
        holds = smear_holds(world_holds, expand_to_end=protect_tail == 0)
        dilated = sum(holds)
        runs = hold_runs(holds)

        # The stretched clip goes to the VAE in half precision: half the RAM of a float32 stack, and the VAE
        # computes in fp16/bf16 anyway.
        index = smear_index(holds)
        smeared = torch.empty((dilated, height, width, 3), dtype=torch.float16)
        for i in range(0, dilated, 64):
            smeared[i:i + 64] = stage1[index[i:i + 64]]
        comfy.model_management.throw_exception_if_processing_interrupted()
        video_init = vae.encode(smeared).to(comfy.model_management.intermediate_device())
        del smeared, index

        original_audio = vae_decode_audio(audio_vae, samples)
        audio_init = _encode_audio(audio_vae, stretch_audio_dict(original_audio, runs))
        init = v2v_latent(video_init, audio_init, dilated, audio_denoise)
        del video_init, audio_init
        comfy.model_management.soft_empty_cache()

        conditioning, removed = strip_keyframes(positive)
        guider = Guider_Basic(model)
        guider.set_conds(conditioning)
        noise = Noise_RandomNoise(noise_seed)
        callback = latent_preview.prepare_callback(guider.model_patcher, sigmas.shape[-1] - 1, {})
        out = guider.sample(noise.generate_noise(init), init["samples"], sampler, sigmas, denoise_mask=init["noise_mask"],
                            callback=callback, disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=noise.seed)
        out = out.to(comfy.model_management.intermediate_device())
        del init

        comfy.model_management.throw_exception_if_processing_interrupted()
        rendered = _decode_video(vae, out.unbind()[0])
        if rendered.shape[1:3] != (height, width):  # the VAE crops to its 16 px grid
            rendered = resize_frames(rendered, width, height)
        images = rendered[recover_index(holds)].float().cpu()
        del rendered

        if original_share < 1.0:
            new_audio = stretch_audio_dict(vae_decode_audio(audio_vae, {"samples": out}), runs, inverse=True)
            final_audio = mix_audio(new_audio, original_audio, original_share)
        else:
            final_audio = original_audio
        del out

        seconds = dilated / FPS
        tokens = latent_frames(dilated)
        lines = [f"quality {quality}: q {q:g}, peak hold {d_max}, bridge {bridge}, profile {profile}, peak/mean score {contrast:.2f}"]
        if all(h == 1 for h in world_holds):
            reason = "abstained (peak/mean below abstain_below)" if abstained else "no fast motion found"
            lines.append(f"{reason}: every hold is 1, so this is a plain video-to-video re-render at {width}x{height}")
        else:
            slowed = [t for t, h in enumerate(latent_holds) if h > 1]
            lines.append(f"fast latent frames (of 0-{latent_t - 1}): {_spans(hot)}; slowed with bridges and shoulders: {_spans(slowed)}")
        lines.append("hold runs (hold x frames): " + " ".join(f"{h}x{c}" for h, c in hold_runs(world_holds)))
        if holds != world_holds:
            lines.append("used holds after the 17k+5 pad: " + " ".join(f"{h}x{c}" for h, c in runs))
        lines.append(f"dilated length: {dilated} frames ({seconds:.2f} s) from {frames} ({frames / FPS:.2f} s), {dilated / frames:.2f}x; "
                     f"{tokens} vs {latent_t} latent frames, about {(tokens / latent_t) ** 1.7:.2f}x the time per step "
                     f"of a same-size re-render without slow motion")
        lines.append(f"re-render: {width}x{height}, {sigmas.shape[-1] - 1} steps from sigma {float(sigmas[0]) if sigmas.shape[-1] else 0:.3f}, "
                     f"seed {noise_seed}, audio seeded at denoise {audio_denoise:g}; output audio: {audio}")
        if removed:
            lines.append(f"dropped {removed} first/last-frame or audio guide(s): the re-render latent already holds those frames")
        report = "\n".join(lines)
        logging.info("[MiniMaxH3FastMotion] %s", report.replace("\n", " | "))
        return (images, final_audio, stage1, report)


class MiniMaxH3InjectSigmas:
    """The last round(total_steps * inject) steps of a full schedule: a partial-denoise schedule for re-renders."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "scheduler": (comfy.samplers.SCHEDULER_NAMES, {"default": "beta"}),
                "total_steps": ("INT", {"default": 8, "min": 1, "max": 1000, "step": 1,
                    "tooltip": "Steps of the full schedule; the re-render runs only its last total_steps x inject steps."}),
                "inject": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 1.0, "step": 0.05,
                    "tooltip": "How much of the schedule is re-run. 0.5 keeps the stage-1 content and rebuilds detail; higher re-imagines more."}),
            },
        }

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    FUNCTION = "run"
    CATEGORY = "SECourses/MiniMax H3"
    TITLE = "MiniMax H3 Re-render Schedule (inject strength)"
    DESCRIPTION = ("The tail of a full sigma schedule: the last round(total_steps x inject) steps (8 steps at 0.5 = the last 4). "
                   "Schedulers that merge duplicate steps still give that many steps when the schedule has them.")

    def run(self, model, scheduler, total_steps, inject):
        full = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), scheduler, total_steps).cpu()
        steps = min(full.shape[-1] - 1, max(1, math.floor(total_steps * inject + 0.5 + 1e-6)))
        return (full[-(steps + 1):],)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3FastMotionRerender": MiniMaxH3FastMotionRerender,
    "MiniMaxH3InjectSigmas": MiniMaxH3InjectSigmas,
}

NODE_DISPLAY_NAME_MAPPINGS = {k: v.TITLE for k, v in NODE_CLASS_MAPPINGS.items()}
