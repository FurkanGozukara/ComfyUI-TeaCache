# ComfyUI-TeaCache

## Introduction
Timestep Embedding Aware Cache ([TeaCache](https://github.com/ali-vilab/TeaCache)) is a training-free caching approach that estimates and leverages the fluctuating differences among model outputs across timesteps, thereby accelerating the inference. TeaCache works well for Image Diffusion models, Video Diffusion Models, and Audio Diffusion Models.

TeaCache has now been integrated into ComfyUI and is compatible with the ComfyUI native nodes. ComfyUI-TeaCache is easy to use, simply connect the TeaCache node with the ComfyUI native nodes for seamless usage.

## MiniMax H3 Speed Optimizer

The existing controls now call **ComfyUI's native H3 sparse attention producer**.
The duplicate bundled SOL kernels have been retired. Update ComfyUI and
`comfy-kitchen>=0.2.37` before using sparse attention.

- **Master switch:** `enable_speedup=false` returns the original model. Its Boolean
  output can also control the paired VAE node.
- **SOL:** `sparse_attention=auto` benchmarks the complete native attention path
  against dense attention and requires a 5% win. `enabled` skips that benchmark;
  `disabled` uses dense attention. Unsupported workloads fall back to dense.
- **VSA (FastH3):** `sparse_attention=vsa` runs the Video Sparse Attention FastH3
  models such as FastH3 Omni were trained with: ComfyUI's native VSA tiles keep 10%
  of the video cubes plus the learned coarse branch in every step and block, with no
  benchmark. Models without that branch (plain MiniMax H3) stay dense. FastH3 Omni
  INT8, 1344x768, RTX 5090: sampling 1.37x faster than dense at 5 s and 1.87x at
  10 s, bit-identical to ComfyUI's own Model Sparse Attention node in VSA mode.
- **Quality controls:** the default first 20% of steps, first two blocks and last
  step stay dense. SOL uses tau 1.0, 256 extra tokens, and native exact KV/query
  sinks for conditioning. Sparse attention is approximate, not lossless.
- **FirstBlockCache:** remains independently switchable, with threshold and skip
  limits. It always computes the last step and now composes pre-existing native
  block patches, including SLA, instead of replacing them.
- **Compatibility:** existing node names, widget positions and saved backend values
  still load. Old `auto`, `comfy_kitchen` and `vendored` backend selections all route
  to native ComfyUI. No bundled-kernel fallback is kept.

The auto benchmark checks finite output and reports sampled output-projection
error; it is not a claim of dense-equivalent quality. Speed depends on token
count, GPU, step schedule, conditioning, and model. There is no universal 4x gain.
See [SOL update validation](docs/sol_attention_update.md) for dated measurements.

- **`MiniMax H3 VAE Speedup`** (`VAE -> VAE`): place after the video `VAELoader`. Feeds the
  identical-shape spatial decode tiles through the ViT decoder as one batch instead of one
  launch per tile — same arithmetic, up to ~2x faster decode. Measured bit-identical on RTX
  5090; on GPUs whose GEMM kernel selection differs by batch size (e.g. RTX 3090) the
  deviation is fp16 rounding only (measured max 2.4e-4 — far below one 8-bit pixel step).
  Batch size auto-sizes to free VRAM (with an OOM-safe sequential fallback) or can be fixed.
  The node patches a shallow VAE copy, leaving the loader's cached VAE untouched, so disabling
  the shared master switch after an accelerated run still uses the original decoder.

- **`pika_h3_flex` scheduler:** loading this pack adds the Pika H3 Flex 6-step schedule to
  ComfyUI's scheduler list (`1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0`, the same
  list Comfy-Org's Pika H3 Flex templates give `ManualSigmas`). Use it with the Pika H3 Flex
  LoRAs, the `lcm` sampler, 6 steps and CFG 1; frontends with only a scheduler dropdown (the
  SwarmUI sampler) can then run Pika H3 Flex. Other step counts log a warning and keep 6 steps.

Notes: the AdaLN-precompute stage of the reference line is already baked into ComfyUI's H3
checkpoints (`adaln_t_table` curve basis), and ComfyUI core already fuses QKV projection,
RMSNorm+partial-RoPE and SwiGLU via comfy-kitchen, so those stages are not duplicated here.
The first eligible workload pays native compilation and optional benchmarking; subsequent matching calls reuse the decision.

## MiniMax H3 Face Inpaint (YOLO face refinement)

A second-pass face refinement pipeline for MiniMax H3 videos: detect and track the
subject's face in every generated frame with a YOLO face model, crop it to a stabilised
constant-size canvas, regenerate the crops with the same H3 model as ordinary img2img
(the generated audio latent is copied over and frozen, so speech and lipsync are
preserved exactly), then warp the refined faces back with feathered, colour-matched
compositing. Adapted from [Carasibana/ComfyUI-H3-FaceRefine](https://github.com/Carasibana/ComfyUI-H3-FaceRefine) (MIT).

Nodes (category `TeaCache/MiniMaxH3/FaceInpaint`):

- **`MiniMax H3 Face Refinement Prompt`**: appends a face-only prompt that asks for
  coherent eyes, skin, beard and hair detail while explicitly preserving identity,
  expression, pose and facial proportions.
- **`MiniMax H3 Face Track + Crop`**: per-frame YOLO face detection (models from the
  shared `models/yolov8` folder, e.g. `yolov9e-face-lindevs.pt`), gap interpolation,
  Gaussian trajectory smoothing, sub-pixel affine crops and an auto-sized refine canvas
  (384-768). Optional identity tracking holds one subject through crowds via InsightFace
  embeddings, consulted only on ambiguous frames; it degrades gracefully to continuity
  tracking when InsightFace is unavailable. An optional body-detector fallback estimates
  the head position on frames where the subject faces away.
  - **`faces`** (text, default `1`): which face(s) to refine. Every face in the clip is
    tracked and ranked by size - `1` = the biggest (average detected face height over the
    clip, ties go to the face on screen longer), `2` = second biggest, ... `1` keeps the
    classic single-subject path exactly as before; `2` refines only the second biggest,
    `1,3` faces 1 and 3, `all` every detected face. Spaces, `;` and case do not matter
    (` 1, 3 `, `ALL`); ranks that do not exist are skipped with a log line, and if none of the
    requested faces exist the node stops with a clear message. Selected faces are emitted as
    **one crop batch + one transform per face** (`OUTPUT_IS_LIST`), so ComfyUI runs the inject,
    audio-lock, sampler and decode nodes once per face - sequentially, because the H3 model
    only samples batch size 1 - and the stitch node collects them (`INPUT_IS_LIST`). Time
    scales with the face count, VRAM does not. The tracking preview tags each selected face
    with its rank (#1 green, #2 cyan, #3 yellow, ...).
- **`MiniMax H3 Face Inject Video Latent`**: VAE-encodes the crops into the video stream
  of a joint AV latent, turning the refine pass into ordinary img2img.
- **`MiniMax H3 Face Audio Lock`**: copies the audio stream of the first pass's sampled
  latent into the refine latent bit-exact and freezes it via the noise mask (video
  denoises, audio never changes) - this is what keeps speech and lipsync intact.
- **`MiniMax H3 Face Size Scaling`**: optional per-frame scaling by detected face size.
  It is disabled in the presets, so the default is a constant `0.55` face pass. When
  enabled, editable start/end multipliers default to `1.0` and `0.25` across the 60-150
  px ramp. For example, `1.0` to `0.50` produces effective denoise `0.55` to `0.275`.
  These values are multipliers, not additional denoise settings.
- **`MiniMax H3 Face Sampler` / `MiniMax H3 Face Scheduler`**: preset-safe wrappers for
  the sampler and sigma schedule. The scheduler exposes the real face-pass denoise with
  an explicit `0.55` default, separate from the optional size-scaling controls.
- **`MiniMax H3 Face Landmark Align`** (legacy, not used by the presets): detects dense
  InsightFace landmarks in the input and regenerated crops, then applies a temporally
  smoothed similarity correction before stitching. Superseded by the stitch node's
  geometry lock, which corrects per frame and non-rigidly without a landmark model. The
  first use automatically downloads the `buffalo_l` model pack into
  `models/insightface/models/buffalo_l` when it is not already installed.
- **`MiniMax H3 Face Stitch Back`**: batched sub-pixel warp back onto the source frames
  with dilated + Gaussian-feathered face masks, per-channel colour matching, and fade-out
  over frames where no face was found. Size-aware blending uses the refined result fully
  at 60 px and below, fades it smoothly, and keeps original pixels at 180 px and above;
  this prevents the face pass from softening an already-detailed close-up through an
  unnecessary VAE round trip. Presets expose this as a separate toggle that defaults on.
  - **Geometry lock** (`geometry_lock`, default on, `geometry_lock_strength` 0-1): the face
    pass redraws eyes / nose / jaw a few pixels differently in every frame (measured 5 px mean
    / 8 px p95 landmark drift and up to +-3 deg of roll on a 768 px crop at 0.55 denoise), which
    reads as the face shaking or tilting on the head once pasted back. Before compositing, the
    stitch node estimates dense optical flow (OpenCV DIS, half canvas resolution, blurred
    greyscale so sharpness differences do not matter) from the source crop to the refined crop,
    smooths and clamps it, and resamples the refined crop so the regenerated face lands exactly
    on the source geometry. Only geometry moves; the regenerated detail is kept. Measured on a
    243-frame clip: relative face motion against the source drops from 1.37 to 0.54 px/frame
    (p95 2.84 -> 0.89) with unchanged sharpness. The correction is per frame on purpose:
    temporally smoothing it (as the landmark node did) re-introduces the jitter, and
    landmark-driven warps add detector noise. Set the toggle off to paste raw crops.
  - **Other-face guard** (`suppress_other_faces`, default on): the face detector compares
    every regenerated crop with its input crop - the same faces must be in the same places.
    A neighbour's face that falls inside the crop is cut out of the paste (it keeps its
    original pixels), a face H3 invented beside the subject is cut out too, and frames where
    H3 rewrote the head (new pose / size, IoU < 0.45 with the input face) or painted a face over
    the subject are not pasted at all - they fade back to the original. Measured on a
    three-person clip this removed every hallucinated face; on a clean single-subject clip it
    triggers on zero frames.
- **`MiniMax H3 Face Transform Info`**: prints the per-frame transform for debugging.

The SECourses MiniMax H3 presets ship an "Optional Face Inpaint" subgraph built from
these nodes; it is off by default and costs nothing while disabled.

## MiniMax H3 Live Preview (animated latent preview while sampling)

- **`MiniMax H3 Live Preview`** (`value -> value`, category `TeaCache/MiniMaxH3`): a typed
  passthrough (VIDEO or IMAGE) that shows an animated preview of the video stream on the node
  after every sampler step. Route the final video (or image) through it right before the output
  node; the value passes through unchanged. Playback runs at the latent frame rate
  (24 fps * 5 / 17, H3 codes 17 pixel frames per 5 latent frames), with pause and 0.5x/1x/2x
  speed buttons and a status line (step, frame count, seconds per step, ETA).
  - Zero-cost by design: the frames come from ComfyUI's own `latent_rgb_factors` for H3, a
    24 -> 3 projection of the x0 latents that are already on the GPU. There is no tiny VAE
    or extra model, the transient output is about a megabyte and is allocated between steps
    (peak VRAM does not change), and the sprite-sheet JPEG encoding runs on a background
    thread. Measured on an RTX 5090 at 864x480 / 5 s / 8 steps: 1.85-1.87 s/step with the
    preview on and off.
  - The preview is produced by wrapping `latent_preview.prepare_callback`; the wrapper acts
    only when the sampled model uses the MiniMax H3 latent format and the running prompt
    contains an enabled `MiniMax H3 Live Preview` node. Every other model, and prompts
    without the node, run the stock callback. It coexists with ComfyUI's own single-frame
    preview (`Settings > Execution > Live preview method`), which stays under the user's
    control.
  - The SECourses MiniMax H3 video and image presets place this node right before the
    output node. Switch it off (or bypass it) to send nothing.

## MiniMax H3 Fast Motion Fix

MiniMax H3 smears very fast action (flips, fights, sword swings, whip-fast turns) into
rope-like blurs: each of its latent frames covers up to four video frames, and four very
different poses do not fit in one. Re-rendering at the same timing keeps the smear.

**`MiniMax H3 Fast Motion Fix (re-render fast action)`** (category `SECourses/MiniMax H3`)
fixes it in one step after stage 1. It finds the moments where the stage-1 latent changes
too abruptly, plays them in slow motion (every frame held 2-4 times), re-renders the slowed
clip video-to-video at your `width` x `height`, then drops the extra frames again. The
output has exactly the stage-1 frame count and timing. The soundtrack is slowed the same way
(pitch kept) to guide the re-render, then brought back to real time and blended with the
original.

- **When to use:** a stage-1 result whose fast action looks smeared. It replaces the normal
  upscale pass (it upscales too). On a calm clip nothing is slowed and it is a plain
  re-render; the `report` output says so.
- **Schedule:** feed `sigmas` from **`MiniMax H3 Re-render Schedule (inject strength)`**:
  scheduler `beta`, 8 total steps, inject 0.5 = the last 4 steps. Use the `lcm` sampler
  and the same H3 model as for the upscale pass.
- **Cost:** the re-render runs on the slowed clip, often 1.3-2x the frames, at most the peak
  hold (3x with economy, 4x with balanced or max quality). Time per step grows faster than
  the length (about length^1.7). VAE encode and decode and RAM grow with it: the slowed clip
  is held in RAM in half precision, about 1.6 GB per 250 frames at 1376x768.
- **Settings:** `quality` economy (default; the fastest 15%, up to 3x), balanced (25%, up
  to 4x), max quality (30%, up to 4x). `audio`: keep original, blend favour original
  (default, 75% original), blend favour new, new only. Advanced: `q` and `d_max` override
  the preset (0 = preset); `bridge` joins fast moments closer than that many latent frames;
  `profile` camera-compensated for moving-camera shots; `protect_tail` keeps the last
  frames at normal speed; `abstain_below` skips the slow motion when no moment clearly
  stands out (off by default); `audio_denoise` (0.5) sets how much the re-render may
  change the soundtrack.
- **Outputs:** `images` and `audio` (the fix), `stage1_images` (stage 1 at the same size,
  for a before/after compare), `report` (slowed spans, hold runs, slowed length, time factor).
- **Limits:** first/last-frame guides are dropped for the re-render (the frames are already
  in the clip; references are kept). Background motion inside a slowed moment can look a
  little fast afterwards. Frames are stretched to `width` x `height`, so keep the stage-1
  aspect ratio. It helps big fast moves (a spinning staff, swings, sports); small fast
  details (a hammer tip) may not improve, so compare with it off at the same seed.

## Updates
- Jul 11 2025: ComfyUI-TeaCache supports FLUX-Kontext:
    - It can achieve a 1.5x lossless speedup and a 2x speedup without much visual quality degradation for FLUX-Kontext.
    - Support FLUX-Kontext LoRA!
- Jun 22 2025: ComfyUI-TeaCache supports HiDream-I1-Fast:
    - It can achieve a 1.4x lossless speedup and a 1.7x speedup without much visual quality degradation for HiDream-I1-Fast.
    - Support HiDream-I1-Fast LoRA!
- Jun 15 2025: ComfyUI-TeaCache supports HiDream-I1-Dev and Lumina-Image-2.0, adds cache_device option:
    - It can achieve a 1.5x lossless speedup and a 2x speedup without much visual quality degradation for HiDream-I1-Dev.
    - Support HiDream-I1-Dev LoRA!
    - It can achieve a 1.5x lossless speedup and a 1.7x speedup without much visual quality degradation for Lumina-Image-2.0.
    - Support Lumina-Image-2.0 LoRA!
    - Add cache_device option according to the feedback from [3](https://github.com/welltop-cn/ComfyUI-TeaCache/issues/74), [4](https://github.com/welltop-cn/ComfyUI-TeaCache/issues/104) and [5](https://github.com/welltop-cn/ComfyUI-TeaCache/issues/143).
- May 22 2025: ComfyUI-TeaCache supports HiDream-I1-Full and redesigns TeaCache options:
    - It can achieve a 1.5x lossless speedup and a 2x speedup without much visual quality degradation.
    - Support HiDream-I1-Full LoRA!
    - Add start_percent, end_percent options and remove max_skip_steps option according to the feedback from [1](https://github.com/welltop-cn/ComfyUI-TeaCache/issues/112) and [2](https://github.com/welltop-cn/ComfyUI-TeaCache/issues/84).
    - Fix compatibility issues to match the latest official ComfyUI version.
- Mar 26 2025: ComfyUI-TeaCache supports retention mode for Wan2.1 models and HunyuanVideo I2V v2 model:
    - Retention mode for Wan2.1 models can bring faster generation and better generation quality.
    - Fixes a bug about HunyuanVideo I2V v2 model.
- Mar 10 2025: ComfyUI-TeaCache adds max_skip_steps option and has made some changes for ease of use:
    - Add max_skip_steps option to enjoy a good trade-off between quality and speed for Wan2.1 models. The best settings are shown in the usage section.
    - Merge TeaCache For Img Gen and TeaCache For Vid Gen nodes into a single TeaCache node.
    - Fix compatibility issues about HunyuanVideo and LTX-Video to match the latest official ComfyUI version.
- Mar 6 2025: ComfyUI-TeaCache supports Wan2.1:
    - It can achieve a 1.5x lossless speedup and a 2x speedup without much visual quality degradation.
    - Support Text to Video and Image to Video!
- Jan 17 2025: ComfyUI-TeaCache supports CogVideoX:
    - It can achieve a 1.5x lossless speedup and a 2x speedup without much visual quality degradation.
    - Support Text to Video and Image to Video!
    - Note that TeaCache for CogVideoX node needs to be used with kijai's ComfyUI-CogVideoXWrapper nodes.
- Jan 15 2025: Thanks [@TangYanxin](https://github.com/TangYanxin), ComfyUI-TeaCache supports PuLID-FLUX and fixes bug about rel_l1_thresh:
    - It can achieve a 1.2x lossless speedup and a 1.7x speedup without much visual quality degradation.
    - Fixes a bug about rel_l1_thresh, when there are multiple TeaCache nodes in a workflow, the rel_l1_thresh value is always the value of the last TeaCache node.
- Jan 14 2025: ComfyUI-TeaCache supports Compile Model and fixes a bug that TeaCache keeps forever even if we remove/bypass the node:
    - Support Compile Model, now it can bring a faster inference when you add Compile Model node!
    - Fixes a bug related to usability, now we can go back to the workflow state without TeaCache if we remove/bypass TeaCache node.
- Jan 13 2025: Thanks [@TangYanxin](https://github.com/TangYanxin), ComfyUI-TeaCache remove the Steps setting from the node:
    - Now, it works fine even if there are multiple sampling nodes with different sampling steps in the workflow.
    - Fixes a bug, RuntimeError: The size of tensor a must match the size of tensor b at non-singleton dimension.
- Jan 10 2025: ComfyUI-TeaCache supports LTX-Video:
    - It can achieve a 1.4x lossless speedup and a 1.7x speedup without much visual quality degradation.
    - Support Text to Video and Image to Video!
- Jan 9 2025: ComfyUI-TeaCache supports HunyuanVideo:
    - It can achieve a 1.6x lossless speedup and a 2x speedup without much visual quality degradation.
- Jan 8 2025: ComfyUI-TeaCache supports FLUX:
    - It can achieve a 1.4x lossless speedup and a 2x speedup without much visual quality degradation.
    - Support FLUX LoRA!
    - Support FLUX ControlNet!

## Installation
Installation via ComfyUI-Manager is preferred. Simply search for ComfyUI-TeaCache in the list of nodes and click install.
### Manual installation
1. Go to comfyUI custom_nodes folder, `ComfyUI/custom_nodes/`
2. git clone https://github.com/welltop-cn/ComfyUI-TeaCache.git
3. Go to ComfyUI-TeaCache folder, `cd ComfyUI-TeaCache/`
4. pip install -r requirements.txt

## Usage
### TeaCache
To use TeaCache node, simply add `TeaCache` node to your workflow after `Load Diffusion Model` node or `Load LoRA` node (if you need LoRA). Generally, TeaCache can achieve a speedup of 1.5x to 3x with acceptable visual quality loss. The following table gives the recommended rel_l1_thresh, start_percent and end_percent ​for different models:

<div align="center">

| Models                       |   rel_l1_thresh   |    start_percent  |     end_percent   |      speedup      |
|:----------------------------:|:-----------------:|:-----------------:|:-----------------:|:-----------------:|
| FLUX                         |        0.4        |         0         |         1         |        ~2x        |
| PuLID-FLUX                   |        0.4        |         0         |         1         |        ~1.7x      |
| FLUX-Kontext                 |        0.22       |         0.2       |         0.9       |        ~2x        |
| HiDream-I1-Full              |        0.35       |         0.1       |         1         |        ~2x        |
| HiDream-I1-Dev               |        1          |         0         |         1         |        ~2x        |
| HiDream-I1-Fast              |        1.5        |         0         |         0.9       |        ~1.7x      |
| Lumina-Image-2.0             |        0.38       |         0.2       |         1         |        ~1.7x      |
| HunyuanVideo                 |        0.15       |         0         |         1         |        ~1.9x      |
| LTX-Video                    |        0.06       |         0         |         1         |        ~1.7x      |
| CogVideoX                    |        0.3        |         0         |         1         |        ~2x        |
| Wan2.1-T2V-1.3B              |        0.08       |         0         |         1         |        ~1.6x      |
| Wan2.1-T2V-14B               |        0.2        |         0         |         1         |        ~1.8x      |
| Wan2.1-I2V-480P-14B          |        0.26       |         0         |         1         |        ~1.9x      |
| Wan2.1-I2V-720P-14B          |        0.25       |         0         |         1         |        ~1.6x      |
| Wan2.1-T2V-1.3B-ret-mode     |        0.15       |         0.1       |         1         |        ~2.2x      |
| Wan2.1-T2V-14B-ret-mode      |        0.2        |         0.1       |         1         |        ~2.1x      |
| Wan2.1-I2V-480P-14B-ret-mode |        0.3        |         0.1       |         1         |        ~2.3x      |
| Wan2.1-I2V-720P-14B-ret-mode |        0.3        |         0.1       |         1         |        ~2x        |

</div>

If the image/video after applying TeaCache is of low quality, please reduce rel_l1_thresh. I really don't recommend adjusting start_percent and end_percent unless you are an experienced engineer or creator.

If you have enough VRAM, please select `cuda` in the `cache_device` option, which can bring faster inference, but will increase VRAM slightly. If you have limited VRAM, please select `cpu` in the `cache_device` option, which do not increase VRAM, but will make inference slower slightly.

The demo workflows ([flux](./examples/flux.json), [pulid_flux](./examples/pulid_flux.json), [flux_kontext](./examples/flux_kontext.json), [hidream_i1_full](./examples/hidream_i1_full.json), [hidream_i1_dev](./examples/hidream_i1_dev.json), [hidream_i1_fast](./examples/hidream_i1_fast.json), [lumina_image_2](./examples/lumina_image_2.json), [hunyuanvideo](./examples/hunyuanvideo.json), [ltx_video](./examples/ltx_video.json), [cogvideox](./examples/cogvideox.json), [wan2.1_t2v](./examples/wan2.1_t2v.json) and [wan2.1_i2v](./examples/wan2.1_i2v.json)) are placed in examples folder.

### Compile Model
To use Compile Model node, simply add `Compile Model` node to your workflow after `Load Diffusion Model` node or `TeaCache` node. Compile Model uses `torch.compile` to enhance the model performance by compiling model into more efficient intermediate representations (IRs). This compilation process leverages backend compilers to generate optimized code, which can significantly speed up inference. The compilation may take long time when you run the workflow at first, but once it is compiled, inference is extremely fast. The usage is shown below:
![](./assets/compile.png)

## Result comparison
- <p><strong>FLUX</strong></p>
![](./assets/compare_flux.png)

- <p><strong>PuLID-FLUX</strong></p>
![](./assets/compare_pulid_flux.png)

- <p><strong>FLUX-Kontext</strong></p>
![](./assets/compare_flux_kontext.png)

- <p><strong>HiDream-I1-Full</strong></p>
![](./assets/compare_hidream_i1_full.png)

- <p><strong>HiDream-I1-Dev</strong></p>
![](./assets/compare_hidream_i1_dev.png)

- <p><strong>HiDream-I1-Fast</strong></p>
![](./assets/compare_hidream_i1_fast.png)

- <p><strong>Lumina-Image-2.0</strong></p>
![](./assets/compare_lumina_image_2.png)

- <p><strong>HunyuanVideo</strong></p>
https://github.com/user-attachments/assets/b3aca64d-c2ae-440c-a362-f3a7b6c633e0

- <p><strong>LTX-Video</strong></p>
https://github.com/user-attachments/assets/8fce9b48-2243-46f1-b411-80e4a53f6f7d

- <p><strong>CogVideoX</strong></p>
https://github.com/user-attachments/assets/de8f5400-e885-446d-936f-c026a78ba5c2

- <p><strong>Wan2.1-T2V</strong></p>
https://github.com/user-attachments/assets/8a84a862-1947-4ba8-8298-047d50d8f670

- <p><strong>Wan2.1-I2V</strong></p>
https://github.com/user-attachments/assets/0ed5c2c6-b749-41cb-9e2b-e152ecd6c7c1

## Acknowledgments
Thanks to TeaCache repo owner [ali-vilab/TeaCache: Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model](https://github.com/ali-vilab/TeaCache)
