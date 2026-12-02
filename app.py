import os, sys
from pathlib import Path
import torch
import gradio as gr
from diffusers import (StableDiffusionPipeline, StableDiffusionControlNetPipeline,
                       ControlNetModel, UniPCMultistepScheduler)

sys.path.insert(0, "src")
from control import make_canny

BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CN = "lllyasviel/sd-controlnet-canny"
NEG = "blurry, low quality, distorted, deformed, text, watermark"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

STYLES = {
    "Japandi": "a Japandi style room, warm light wood, neutral linen tones, soft natural light, photorealistic interior design",
    "Industrial": "an industrial loft style room, exposed brick, black metal accents, leather furniture, warm lighting, photorealistic interior design",
    "Scandinavian": "a bright Scandinavian minimalist room, white walls, pale oak, cozy textiles, photorealistic interior design",
    "Mid-century": "a mid-century modern room, walnut furniture, mustard and teal accents, photorealistic interior design",
    "Boho": "a bohemian style room, rattan furniture, many plants, warm earthy colors, photorealistic interior design",
}

cn = ControlNetModel.from_pretrained(CN, torch_dtype=DTYPE)
cpipe = StableDiffusionControlNetPipeline.from_pretrained(BASE, controlnet=cn, torch_dtype=DTYPE).to(DEVICE)
cpipe.scheduler = UniPCMultistepScheduler.from_config(cpipe.scheduler.config)
tpipe = StableDiffusionPipeline(**{k: v for k, v in cpipe.components.items() if k != "controlnet"}).to(DEVICE)

def run(image, style, extra, strength, steps, low, high, size, compare, seed):
    if image is None:
        raise gr.Error("Upload a room photo first.")
    prompt = STYLES[style] + (", " + extra.strip() if extra and extra.strip() else "")
    size = int(size)
    _, canny = make_canny(image, int(low), int(high), size)
    g = torch.Generator(DEVICE).manual_seed(int(seed))
    guided = cpipe(prompt, image=canny, negative_prompt=NEG, num_inference_steps=int(steps),
                   controlnet_conditioning_scale=float(strength), generator=g).images[0]
    plain = None
    if compare:
        g = torch.Generator(DEVICE).manual_seed(int(seed))
        plain = tpipe(prompt, negative_prompt=NEG, num_inference_steps=int(steps),
                      height=size, width=size, generator=g).images[0]
    return canny, guided, plain

with gr.Blocks(title="ControlNet Room Restyler") as demo:
    gr.Markdown("# ControlNet Room Restyler\nUpload a room photo. The layout (walls, windows, furniture) is locked using Canny edges while the style changes. Tick the comparison box to see plain text-to-image without ControlNet.")
    if DEVICE == "cpu":
        gr.Markdown("**Running on CPU: one image takes a few minutes. Use 384px and 20 steps.**")
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="pil", label="Room photo")
            style = gr.Dropdown(list(STYLES), value="Japandi", label="Style")
            extra = gr.Textbox(label="Extra prompt details (optional)")
            strength = gr.Slider(0.3, 1.5, value=1.0, step=0.1, label="ControlNet strength")
            steps = gr.Slider(10, 40, value=25 if DEVICE == "cuda" else 20, step=1, label="Steps")
            with gr.Accordion("Advanced", open=False):
                low = gr.Slider(50, 150, value=100, step=10, label="Canny low threshold")
                high = gr.Slider(150, 300, value=200, step=10, label="Canny high threshold")
                size = gr.Dropdown([384, 512], value=512 if DEVICE == "cuda" else 384, label="Image size")
                seed = gr.Number(value=42, precision=0, label="Seed")
            compare = gr.Checkbox(value=False, label="Also generate plain text-to-image (no ControlNet) for comparison")
            btn = gr.Button("Generate", variant="primary")
        with gr.Column():
            out_canny = gr.Image(label="Control input (Canny edges)")
            out_guided = gr.Image(label="ControlNet output (layout preserved)")
            out_plain = gr.Image(label="Plain text-to-image (layout not preserved)")
    btn.click(run, [image, style, extra, strength, steps, low, high, size, compare, seed],
              [out_canny, out_guided, out_plain])
    gr.Examples([[str(p)] for p in sorted(Path("inputs").glob("room*.jpg"))], inputs=[image])

if __name__ == "__main__":
    demo.launch(share=os.environ.get("SHARE") == "1")
