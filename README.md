---
title: ControlNet Room Restyler
emoji: 🛋️
colorFrom: indigo
colorTo: pink
sdk: gradio
app_file: app.py
python_version: "3.10"
pinned: false
license: mit
---

# ControlNet Room Restyler

Restyle a room photo while preserving its exact layout, using Stable Diffusion 1.5 + ControlNet (Canny).

## Use case
- Interior redesign previews where walls, windows, and furniture must stay fixed while materials, lighting, and decor style change.

## How it works
- **Pipeline:** `photo -> center-crop 512 -> Canny edges -> ControlNet-guided generation`
- **Comparison:** plain text-to-image (SD 1.5 without ControlNet) is generated with the same prompt and seed so spatial preservation is directly visible.

## Demo gallery

| Room & Style | 4-Panel Comparison |
| :--- | :--- |
| Living room (`room1`) — Japandi | ![room1 Japandi comparison](outputs/demo/room1_japandi_compare.png) |
| Bedroom (`room2`) — Boho | ![room2 Boho comparison](outputs/demo/room2_boho_compare.png) |
| Dining room (`room4`) — Industrial | ![room4 Industrial comparison](outputs/demo/room4_industrial_compare.png) |
| Kitchen (`room5`) — Mid-century | ![room5 Mid-century comparison](outputs/demo/room5_midcentury_compare.png) |

*Columns: original | Canny edges | plain text-to-image | ControlNet output*

## Tech stack
- `diffusers` (`StableDiffusionControlNetPipeline`, `StableDiffusionPipeline`, `UniPCMultistepScheduler`)
- ControlNet (`lllyasviel/sd-controlnet-canny`)
- Stable Diffusion 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`)
- Gradio
- Hugging Face Spaces

## Run locally
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```
- Launch the Gradio app:
  ```bash
  python app.py
  ```
- GPU recommended; CPU takes a few minutes per image (use 384px and 20 steps on CPU).

## Project structure
```text
controlnet-room-restyler/
├── .gitattributes
├── .gitignore
├── README.md
├── app.py
├── requirements.txt
├── inputs/
│   ├── SOURCES.md
│   └── room1.jpg ... room5.jpg
├── notebooks/
│   └── colab_setup.md
├── outputs/
│   └── demo/
└── src/
    ├── baseline.py
    ├── batch.py
    ├── control.py
    └── controlnet_gen.py
```

## Credits
- Input room photos from Unsplash (see [inputs/SOURCES.md](inputs/SOURCES.md) for photographers and licenses).
- Base and conditioning models by RunwayML / Stability AI (`stable-diffusion-v1-5`) and Lvmin Zhang (`lllyasviel/sd-controlnet-canny`).

Live demo: https://huggingface.co/spaces/ash1807/controlnet-room-restyler
