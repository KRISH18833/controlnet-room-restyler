import sys, torch
from diffusers import StableDiffusionPipeline

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"

def load_pipe():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=dtype, safety_checker=None)
    return pipe.to(device), device

if __name__ == "__main__":
    prompt = sys.argv[1] if len(sys.argv) > 1 else "a cozy Japandi living room, soft natural light, photorealistic"
    pipe, device = load_pipe()
    print("Device:", device)
    image = pipe(prompt, num_inference_steps=25, guidance_scale=7.5, height=512, width=512).images[0]
    image.save("outputs/baseline_text2img.png")
    print("Saved outputs/baseline_text2img.png")
