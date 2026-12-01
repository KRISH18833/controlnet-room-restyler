import sys
from pathlib import Path
import torch
from PIL import Image
from diffusers import (StableDiffusionPipeline, StableDiffusionControlNetPipeline,
                       ControlNetModel, UniPCMultistepScheduler)
from control import make_canny

BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CN = "lllyasviel/sd-controlnet-canny"
NEG = "blurry, low quality, distorted, deformed, text, watermark"
DEFAULT_PROMPT = "a Japandi style living room, warm wood, soft natural light, photorealistic"

def load_pipes():
    cn = ControlNetModel.from_pretrained(CN, torch_dtype=torch.float16)
    cpipe = StableDiffusionControlNetPipeline.from_pretrained(
        BASE, controlnet=cn, torch_dtype=torch.float16, safety_checker=None).to("cuda")
    cpipe.scheduler = UniPCMultistepScheduler.from_config(cpipe.scheduler.config)
    shared = {k: v for k, v in cpipe.components.items() if k != "controlnet"}
    tpipe = StableDiffusionPipeline(**shared).to("cuda")
    return tpipe, cpipe

def gen_text2img(pipe, prompt, steps=25, seed=42):
    g = torch.Generator("cuda").manual_seed(seed)
    return pipe(prompt, negative_prompt=NEG, num_inference_steps=steps,
                generator=g, height=512, width=512).images[0]

def gen_controlnet(pipe, canny, prompt, scale=1.0, steps=25, seed=42):
    g = torch.Generator("cuda").manual_seed(seed)
    return pipe(prompt, image=canny, negative_prompt=NEG, num_inference_steps=steps,
                controlnet_conditioning_scale=scale, generator=g).images[0]

if __name__ == "__main__":
    prompt = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PROMPT
    Path("outputs").mkdir(exist_ok=True)
    tpipe, cpipe = load_pipes()
    for p in sorted(Path("inputs").glob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        src, canny = make_canny(Image.open(p))
        plain = gen_text2img(tpipe, prompt)
        guided = gen_controlnet(cpipe, canny, prompt)
        sheet = Image.new("RGB", (2048, 512))
        for i, im in enumerate([src, canny, plain, guided]):
            sheet.paste(im, (i * 512, 0))
        sheet.save(f"outputs/compare_{p.stem}.png")
        guided.save(f"outputs/guided_{p.stem}.png")
        print("Done:", p.name)
