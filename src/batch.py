from pathlib import Path
from PIL import Image
from control import make_canny
from controlnet_gen import load_pipes, gen_text2img, gen_controlnet

STYLES = {
    "japandi": "a Japandi style room, warm light wood, neutral linen tones, soft natural light, photorealistic interior design",
    "industrial": "an industrial loft style room, exposed brick, black metal accents, leather furniture, warm lighting, photorealistic interior design",
    "scandinavian": "a bright Scandinavian minimalist room, white walls, pale oak, cozy textiles, photorealistic interior design",
    "midcentury": "a mid-century modern room, walnut furniture, mustard and teal accents, photorealistic interior design",
    "boho": "a bohemian style room, rattan furniture, many plants, warm earthy colors, photorealistic interior design",
}

# 5 rooms x 2 styles = 10 images
PLAN = {
    "room1": ["japandi", "industrial"],
    "room2": ["scandinavian", "boho"],
    "room3": ["midcentury", "japandi"],
    "room4": ["industrial", "scandinavian"],
    "room5": ["boho", "midcentury"],
}

if __name__ == "__main__":
    out = Path("outputs/demo")
    out.mkdir(parents=True, exist_ok=True)
    tpipe, cpipe = load_pipes()
    count = 0
    for room, styles in PLAN.items():
        src_path = next(Path("inputs").glob(f"{room}.*"))
        src, canny = make_canny(Image.open(src_path))
        for style in styles:
            prompt = STYLES[style]
            plain = gen_text2img(tpipe, prompt)
            guided = gen_controlnet(cpipe, canny, prompt)
            sheet = Image.new("RGB", (2048, 512))
            for i, im in enumerate([src, canny, plain, guided]):
                sheet.paste(im, (i * 512, 0))
            sheet.save(out / f"{room}_{style}_compare.png")
            guided.save(out / f"{room}_{style}_guided.png")
            count += 1
            print(f"[{count}/10] {room} + {style}")
