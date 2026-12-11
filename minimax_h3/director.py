"""MiniMax H3 Director: seed hunt (several candidates in one run) and candidate pick.

Seed hunt samples 1-4 candidates of the same shot with consecutive seeds, saves each one (with its seed in the
file name) and returns them all. The pick node passes one candidate on to the finishing / 2K stage. Because the
hunt node's inputs do not change when only the pick or the later stages change, ComfyUI keeps the candidates
in its cache: choosing another candidate or re-rolling the upscale never samples stage 1 again.
"""

import os
from fractions import Fraction

import torch

import comfy.model_management
import comfy.nested_tensor
import comfy.sample
import comfy.utils
import folder_paths
import latent_preview

CANDIDATES_TYPE = "H3_SEED_CANDIDATES"
MAX_CANDIDATES = 4
SAVE_VIDEO = "mp4 video with sound"
SAVE_AUDIO = "audio only (flac)"
SAVE_NONE = "do not save"


class _Noise:
    def __init__(self, seed):
        self.seed = int(seed)

    def generate_noise(self, input_latent):
        latent_image = input_latent["samples"]
        batch_inds = input_latent["batch_index"] if "batch_index" in input_latent else None
        return comfy.sample.prepare_noise(latent_image, self.seed, batch_inds)


def _sample_once(noise, guider, sampler, sigmas, latent):
    """Same steps as core SamplerCustomAdvanced (output latent only)."""
    latent = latent.copy()
    latent_image = comfy.sample.fix_empty_latent_channels(
        guider.model_patcher,
        latent["samples"],
        latent.get("downscale_ratio_spacial", None),
        latent.get("downscale_ratio_temporal", None),
    )
    latent["samples"] = latent_image
    noise_mask = latent.get("noise_mask")
    x0_output = {}
    callback = latent_preview.prepare_callback(guider.model_patcher, sigmas.shape[-1] - 1, x0_output)
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
    samples = guider.sample(
        noise.generate_noise(latent), latent_image, sampler, sigmas,
        denoise_mask=noise_mask, callback=callback, disable_pbar=disable_pbar, seed=noise.seed,
    )
    samples = samples.to(comfy.model_management.intermediate_device())
    out = latent.copy()
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out["samples"] = samples
    return out


def _decode(latent, vae, audio_vae):
    """Decode an H3 joint latent to (frames [F,H,W,3] or None, audio dict or None) with the core decoders."""
    frames = None
    if vae is not None:
        import nodes
        frames = nodes.VAEDecode().decode(vae, latent)[0]
    audio = None
    if audio_vae is not None and getattr(latent["samples"], "is_nested", False):
        from comfy_extras.nodes_audio import vae_decode_audio
        audio = vae_decode_audio(audio_vae, latent)
    return frames, audio


def _unique_path(prefix, name, ext):
    output_dir = folder_paths.get_output_directory()
    full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(prefix, output_dir)
    os.makedirs(full_output_folder, exist_ok=True)
    while True:
        file = f"{filename}_{name}_{counter:05}.{ext}"
        path = os.path.join(full_output_folder, file)
        if not os.path.exists(path):
            return path, file, subfolder
        counter += 1


def _save_video(frames, audio, prefix, name, fps):
    from comfy_api.latest import InputImpl, Types
    path, file, subfolder = _unique_path(prefix, name, "mp4")
    video = InputImpl.VideoFromComponents(Types.VideoComponents(images=frames, audio=audio, frame_rate=Fraction(fps)))
    video.save_to(path, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
    return {"filename": file, "subfolder": subfolder, "type": "output"}


def _save_flac(audio, prefix, name):
    from comfy_api.latest._ui import AudioSaveHelper
    from comfy_api.latest._io import FolderType
    saved = AudioSaveHelper.save_audio(audio, f"{prefix}_{name}", FolderType.output, None, format="flac")
    return dict(saved[0])


def _label_frame(frames, text):
    """Burn a small label into the top-left corner (CPU, uint8 round trip)."""
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np
    out = frames.clone()
    h, w = frames.shape[1], frames.shape[2]
    size = max(14, h // 18)
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:
        font = ImageFont.load_default()
    tile = Image.new("RGB", (w, size * 2), (0, 0, 0))
    draw = ImageDraw.Draw(tile)
    draw.text((size // 2, size // 3), text, fill=(255, 214, 92), font=font)
    box = draw.textbbox((size // 2, size // 3), text, font=font)
    bw, bh = min(w, box[2] + size // 2), min(size * 2, box[3] + size // 3)
    label = torch.from_numpy(np.asarray(tile, dtype=np.float32)[:bh, :bw] / 255.0)
    region = out[:, :bh, :bw, :]
    out[:, :bh, :bw, :] = region * 0.25 + label.unsqueeze(0) * 0.75
    return out


def _grid(frame_list, labels):
    """Candidates side by side with labels (1-3 in one row, 4 as 2x2); frame counts clamped to the shortest."""
    count = len(frame_list)
    n = min(f.shape[0] for f in frame_list)
    h = min(f.shape[1] for f in frame_list)
    w = min(f.shape[2] for f in frame_list)
    tiles = [_label_frame(f[:n, :h, :w, :].cpu(), lbl) for f, lbl in zip(frame_list, labels)]
    cols = count if count <= 3 else 2  # no empty tile for 3 candidates
    rows = (count + cols - 1) // cols
    while len(tiles) < rows * cols:
        tiles.append(torch.zeros_like(tiles[0]))
    row_tensors = [torch.cat(tiles[r * cols:(r + 1) * cols], dim=2) for r in range(rows)]
    grid = torch.cat(row_tensors, dim=1)
    # keep the grid at most ~2560 px wide so it stays light to play in the browser
    max_w = 2560
    if grid.shape[2] > max_w:
        scale = max_w / grid.shape[2]
        nh = int(round(grid.shape[1] * scale / 2) * 2)
        nw = int(round(grid.shape[2] * scale / 2) * 2)
        grid = comfy.utils.common_upscale(grid.movedim(-1, 1), nw, nh, "bilinear", "disabled").movedim(1, -1)
    return grid


class MiniMaxH3SeedHunt:
    """Sample several candidates of the same shot with consecutive seeds and keep them all."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "noise": ("NOISE", {"tooltip": "The SEED node. Candidate k uses seed + (k-1) x seed_step, so every candidate seed can be typed back in to remake it."}),
                "guider": ("GUIDER",),
                "sampler": ("SAMPLER",),
                "sigmas": ("SIGMAS",),
                "latent_image": ("LATENT",),
                "candidates": ("INT", {"default": 3, "min": 1, "max": MAX_CANDIDATES, "step": 1,
                                        "tooltip": "How many versions of the shot to make in one run (1 = a normal single run)."}),
                "seed_step": ("INT", {"default": 1, "min": 1, "max": 1000000, "step": 1,
                                       "tooltip": "Distance between candidate seeds (1 = seed, seed+1, seed+2...)."}),
                "save_candidates": ([SAVE_VIDEO, SAVE_AUDIO, SAVE_NONE], {"default": SAVE_VIDEO,
                                     "tooltip": "Save every candidate with its seed in the file name (video with sound, or only the sound for voice lines)."}),
                "filename_prefix": ("STRING", {"default": "H3_Director/seed_hunt/candidate"}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 1.0}),
            },
            "optional": {
                "vae": ("VAE", {"tooltip": "Video VAE, used only to save the candidate previews."}),
                "audio_vae": ("VAE", {"tooltip": "Audio VAE, used only to save the candidate previews."}),
            },
        }

    RETURN_TYPES = (CANDIDATES_TYPE, "LATENT", "STRING")
    RETURN_NAMES = ("candidates", "first_latent", "seeds")
    OUTPUT_NODE = True
    FUNCTION = "hunt"
    CATEGORY = "SECourses/MiniMax H3"
    DESCRIPTION = (
        "Seed hunt: makes 1-4 candidates of the same shot in one run (seed, seed+1, ...), saves each with its seed "
        "and shows them side by side. Pick one with MiniMax H3 Pick Candidate; changing the pick or the 2K stage "
        "reuses the cached candidates instead of sampling again."
    )

    def hunt(self, noise, guider, sampler, sigmas, latent_image, candidates, seed_step, save_candidates,
             filename_prefix, fps, vae=None, audio_vae=None):
        base_seed = int(getattr(noise, "seed", 0) or 0)
        count = max(1, min(MAX_CANDIDATES, int(candidates)))
        results = []
        for k in range(count):
            comfy.model_management.throw_exception_if_processing_interrupted()
            seed = base_seed + k * int(seed_step)
            print(f"[MiniMaxH3SeedHunt] candidate {k + 1}/{count}, seed {seed}", flush=True)
            out = _sample_once(_Noise(seed), guider, sampler, sigmas, latent_image)
            results.append({"index": k + 1, "seed": seed, "latent": out})

        ui_items = []
        audio_items = []
        if save_candidates != SAVE_NONE:
            decoded = []
            for item in results:
                comfy.model_management.throw_exception_if_processing_interrupted()
                want_video = save_candidates == SAVE_VIDEO and vae is not None
                frames, audio = _decode(item["latent"], vae if want_video else None, audio_vae)
                name = f"c{item['index']}_seed{item['seed']}"
                if want_video and frames is not None:
                    ui_items.append(_save_video(frames, audio, filename_prefix, name, fps))
                    decoded.append((frames, f"{item['index']}  seed {item['seed']}"))
                elif audio is not None:
                    audio_items.append(_save_flac(audio, filename_prefix, name))
            if len(decoded) > 1:
                grid = _grid([d[0] for d in decoded], [d[1] for d in decoded])
                ui_items.insert(0, _save_video(grid, None, filename_prefix, "grid", fps))
            del decoded

        seeds = ", ".join(f"{r['index']}: {r['seed']}" for r in results)
        ui = {}
        if ui_items:
            ui["images"] = ui_items
            ui["animated"] = (True,)
        if audio_items:
            ui["audio"] = audio_items
        ui["text"] = [f"Candidates (number: seed) - {seeds}"]
        return {"ui": ui, "result": (results, results[0]["latent"], seeds)}


class MiniMaxH3PickCandidate:
    """Pass one seed-hunt candidate on to the next stage."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "candidates": (CANDIDATES_TYPE,),
                "pick": ("INT", {"default": 1, "min": 1, "max": MAX_CANDIDATES, "step": 1,
                                  "tooltip": "Number of the candidate to keep (shown on each candidate preview)."}),
            }
        }

    RETURN_TYPES = ("LATENT", "INT")
    RETURN_NAMES = ("latent", "seed")
    FUNCTION = "pick"
    CATEGORY = "SECourses/MiniMax H3"
    DESCRIPTION = "Keeps the chosen seed-hunt candidate. Changing only this number reuses the cached candidates."

    def pick(self, candidates, pick):
        if not candidates:
            raise ValueError("No seed-hunt candidates were made.")
        index = int(pick)
        for item in candidates:
            if item["index"] == index:
                return (item["latent"], int(item["seed"]))
        raise ValueError(
            f"Candidate {index} does not exist: this run made {len(candidates)} candidate(s). "
            f"Choose a number from 1 to {len(candidates)} or raise CANDIDATES."
        )


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3SeedHunt": MiniMaxH3SeedHunt,
    "MiniMaxH3PickCandidate": MiniMaxH3PickCandidate,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3SeedHunt": "MiniMax H3 Seed Hunt (several candidates, pick the best)",
    "MiniMaxH3PickCandidate": "MiniMax H3 Pick Candidate",
}
