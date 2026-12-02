import os
import sys

try:
    import spaces
    gpu = spaces.GPU(duration=90)
except ImportError:
    def gpu(f):
        return f

import inspect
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


@gpu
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


class StudioGlassTheme(gr.themes.Base):
    """Warm architectural studio theme tuned for translucent glass panels in light and dark modes."""

    def __init__(self):
        terracotta = gr.themes.Color(
            name="terracotta",
            c50="#fbf5f2",
            c100="#f5e6de",
            c200="#eacbbf",
            c300="#dca895",
            c400="#c98268",
            c500="#a85a3d",
            c600="#8f4a2e",
            c700="#753b24",
            c800="#5d2f1d",
            c900="#472518",
            c950="#2c160d",
        )
        travertine = gr.themes.Color(
            name="travertine",
            c50="#f9f7f3",
            c100="#f3efe8",
            c200="#e6e0d5",
            c300="#d4ccc0",
            c400="#b2a89a",
            c500="#8a8073",
            c600="#6a6156",
            c700="#504940",
            c800="#332e28",
            c900="#1e1b18",
            c950="#141311",
        )
        super().__init__(
            primary_hue=terracotta,
            secondary_hue=travertine,
            neutral_hue=travertine,
            spacing_size=gr.themes.sizes.spacing_md,
            radius_size=gr.themes.sizes.radius_md,
        )
        self.set(
            body_background_fill="transparent",
            body_background_fill_dark="transparent",
            body_text_color="#1e1b18",
            body_text_color_dark="#f2ede6",
            body_text_color_subdued="#524b43",
            body_text_color_subdued_dark="#c2b9ad",
            block_background_fill="rgba(255, 252, 247, 0.56)",
            block_background_fill_dark="rgba(32, 29, 26, 0.58)",
            block_border_color="rgba(80, 68, 54, 0.14)",
            block_border_color_dark="rgba(255, 248, 238, 0.12)",
            block_border_width="1px",
            block_label_background_fill="rgba(243, 239, 232, 0.85)",
            block_label_background_fill_dark="rgba(38, 34, 30, 0.85)",
            block_label_text_color="#332e28",
            block_label_text_color_dark="#e6dfd6",
            block_label_text_size="0.8125rem",
            block_label_text_weight="500",
            block_title_text_color="#1e1b18",
            block_title_text_color_dark="#f2ede6",
            block_shadow="none",
            block_shadow_dark="none",
            panel_background_fill="rgba(255, 252, 247, 0.44)",
            panel_background_fill_dark="rgba(28, 25, 22, 0.48)",
            panel_border_color="rgba(80, 68, 54, 0.12)",
            panel_border_color_dark="rgba(255, 248, 238, 0.10)",
            input_background_fill="rgba(255, 253, 250, 0.78)",
            input_background_fill_dark="rgba(24, 22, 20, 0.72)",
            input_border_color="rgba(80, 68, 54, 0.20)",
            input_border_color_dark="rgba(255, 248, 238, 0.16)",
            input_border_color_focus="#8f4a2e",
            input_border_color_focus_dark="#d48866",
            slider_color="#8f4a2e",
            slider_color_dark="#d48866",
            checkbox_background_color="rgba(255, 253, 250, 0.85)",
            checkbox_background_color_dark="rgba(24, 22, 20, 0.82)",
            checkbox_background_color_selected="#8f4a2e",
            checkbox_background_color_selected_dark="#d48866",
            checkbox_border_color="rgba(80, 68, 54, 0.28)",
            checkbox_border_color_dark="rgba(255, 248, 238, 0.26)",
            button_primary_background_fill="#8f4a2e",
            button_primary_background_fill_hover="#753b24",
            button_primary_background_fill_dark="#d48866",
            button_primary_background_fill_hover_dark="#e09a7a",
            button_primary_text_color="#fdfaf6",
            button_primary_text_color_dark="#1c1410",
            button_primary_border_color="transparent",
            button_primary_border_color_dark="transparent",
            button_secondary_background_fill="rgba(255, 252, 247, 0.72)",
            button_secondary_background_fill_hover="rgba(243, 239, 232, 0.92)",
            button_secondary_background_fill_dark="rgba(42, 38, 34, 0.75)",
            button_secondary_background_fill_hover_dark="rgba(56, 51, 46, 0.92)",
            button_secondary_text_color="#1e1b18",
            button_secondary_text_color_dark="#f2ede6",
            button_secondary_border_color="rgba(80, 68, 54, 0.18)",
            button_secondary_border_color_dark="rgba(255, 248, 238, 0.14)",
        )


STUDIO_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@400;500;600&display=swap');

:root {
  --studio-font-display: 'Instrument Serif', Georgia, 'Times New Roman', serif;
  --studio-font-sans: 'Plus Jakarta Sans', ui-sans-serif, system-ui, -apple-system, sans-serif;
  --studio-font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
  --studio-bg: #efe9df;
  --studio-mesh-1: rgba(214, 179, 145, 0.56);
  --studio-mesh-2: rgba(168, 190, 172, 0.48);
  --studio-mesh-3: rgba(206, 165, 142, 0.42);
  --studio-ink: #1e1b18;
  --studio-ink-muted: #4f4840;
  --studio-accent: #8f4a2e;
  --studio-accent-hover: #753b24;
  --studio-accent-ink: #fdfaf6;
  --studio-focus: #8f4a2e;
  --glass-surface: rgba(252, 249, 243, 0.62);
  --glass-surface-strong: rgba(255, 253, 249, 0.76);
  --glass-border: rgba(255, 255, 255, 0.68);
  --glass-edge-outer: rgba(74, 62, 48, 0.12);
  --glass-highlight: rgba(255, 255, 255, 0.78);
  --glass-shadow: 0 22px 48px -22px rgba(40, 30, 20, 0.18);
  --studio-well: rgba(235, 228, 216, 0.58);
  --studio-rule: rgba(74, 62, 48, 0.14);
  --studio-notice-bg: rgba(168, 90, 61, 0.10);
  --studio-notice-border: rgba(143, 74, 46, 0.28);
  --studio-radius-panel: 20px;
  --studio-radius-control: 12px;
  --studio-radius-media: 12px;
}

.dark,
body.dark,
html.dark {
  --studio-bg: #151412;
  --studio-mesh-1: rgba(126, 86, 56, 0.40);
  --studio-mesh-2: rgba(62, 84, 71, 0.42);
  --studio-mesh-3: rgba(96, 76, 66, 0.34);
  --studio-ink: #f2ede6;
  --studio-ink-muted: #c2b9ad;
  --studio-accent: #d48866;
  --studio-accent-hover: #e09a7a;
  --studio-accent-ink: #1c1410;
  --studio-focus: #e59e7f;
  --glass-surface: rgba(30, 27, 24, 0.66);
  --glass-surface-strong: rgba(38, 34, 30, 0.78);
  --glass-border: rgba(255, 248, 238, 0.13);
  --glass-edge-outer: rgba(0, 0, 0, 0.32);
  --glass-highlight: rgba(255, 248, 238, 0.08);
  --glass-shadow: 0 24px 52px -20px rgba(0, 0, 0, 0.58);
  --studio-well: rgba(20, 18, 16, 0.55);
  --studio-rule: rgba(255, 248, 238, 0.12);
  --studio-notice-bg: rgba(212, 136, 102, 0.14);
  --studio-notice-border: rgba(212, 136, 102, 0.32);
}

@media (prefers-color-scheme: dark) {
  :root:not(.light) {
    --studio-bg: #151412;
    --studio-mesh-1: rgba(126, 86, 56, 0.40);
    --studio-mesh-2: rgba(62, 84, 71, 0.42);
    --studio-mesh-3: rgba(96, 76, 66, 0.34);
    --studio-ink: #f2ede6;
    --studio-ink-muted: #c2b9ad;
    --studio-accent: #d48866;
    --studio-accent-hover: #e09a7a;
    --studio-accent-ink: #1c1410;
    --studio-focus: #e59e7f;
    --glass-surface: rgba(30, 27, 24, 0.66);
    --glass-surface-strong: rgba(38, 34, 30, 0.78);
    --glass-border: rgba(255, 248, 238, 0.13);
    --glass-edge-outer: rgba(0, 0, 0, 0.32);
    --glass-highlight: rgba(255, 248, 238, 0.08);
    --glass-shadow: 0 24px 52px -20px rgba(0, 0, 0, 0.58);
    --studio-well: rgba(20, 18, 16, 0.55);
    --studio-rule: rgba(255, 248, 238, 0.12);
    --studio-notice-bg: rgba(212, 136, 102, 0.14);
    --studio-notice-border: rgba(212, 136, 102, 0.32);
  }
}

html,
body {
  overflow-x: clip;
  font-family: var(--studio-font-sans);
  color: var(--studio-ink);
  background-color: var(--studio-bg);
}

body {
  min-height: 100vh;
  background-image:
    radial-gradient(46rem 38rem at 12% 14%, var(--studio-mesh-1), transparent 72%),
    radial-gradient(42rem 36rem at 86% 18%, var(--studio-mesh-2), transparent 70%),
    radial-gradient(48rem 40rem at 54% 88%, var(--studio-mesh-3), transparent 74%);
  background-attachment: fixed;
}

.gradio-container {
  --font: var(--studio-font-sans);
  --font-mono: var(--studio-font-mono);
  max-width: 1380px !important;
  margin: 0 auto !important;
  padding: 28px 24px 44px !important;
  background: transparent !important;
  font-family: var(--studio-font-sans) !important;
  color: var(--studio-ink) !important;
}

.gradio-container h2,
.gradio-container h3 {
  font-family: var(--studio-font-sans) !important;
}

.gradio-container button,
.gradio-container input,
.gradio-container textarea,
.gradio-container select {
  font-family: var(--studio-font-sans) !important;
}

.gradio-container code,
.gradio-container pre,
.gradio-container input[type="number"] {
  font-family: var(--studio-font-mono) !important;
  font-variant-numeric: tabular-nums;
}

.studio-header {
  margin-bottom: 18px;
  padding: 20px 26px;
  background: var(--glass-surface);
  backdrop-filter: blur(22px) saturate(135%);
  -webkit-backdrop-filter: blur(22px) saturate(135%);
  border: 1px solid var(--glass-border);
  outline: 1px solid var(--glass-edge-outer);
  box-shadow: inset 0 1px 0 var(--glass-highlight), var(--glass-shadow);
  border-radius: var(--studio-radius-panel);
}

.studio-header h1 {
  font-family: var(--studio-font-display) !important;
  font-weight: 400 !important;
  font-size: clamp(2.1rem, 3.2vw, 2.85rem) !important;
  line-height: 1.04 !important;
  letter-spacing: -0.02em !important;
  color: var(--studio-ink) !important;
  margin: 0 0 8px 0 !important;
  text-wrap: balance;
  overflow-wrap: break-word;
  min-width: 0;
}

.studio-header p {
  font-size: 0.96rem !important;
  line-height: 1.55 !important;
  color: var(--studio-ink-muted) !important;
  max-width: 68ch;
  margin: 0 !important;
}

.cpu-notice {
  margin-bottom: 18px;
  padding: 12px 18px;
  background: var(--studio-notice-bg);
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
  border: 1px solid var(--studio-notice-border);
  border-radius: var(--studio-radius-control);
}

.cpu-notice p {
  margin: 0 !important;
  font-size: 0.9rem !important;
  color: var(--studio-ink) !important;
}

.studio-workbench {
  gap: 22px !important;
  align-items: stretch !important;
}

.glass-panel {
  background: var(--glass-surface) !important;
  backdrop-filter: blur(24px) saturate(140%) !important;
  -webkit-backdrop-filter: blur(24px) saturate(140%) !important;
  border: 1px solid var(--glass-border) !important;
  outline: 1px solid var(--glass-edge-outer);
  box-shadow: inset 0 1px 0 var(--glass-highlight), var(--glass-shadow) !important;
  border-radius: var(--studio-radius-panel) !important;
  padding: 22px !important;
  gap: 14px !important;
  min-width: 0;
}

.panel-heading h2 {
  font-family: var(--studio-font-sans) !important;
  font-size: 1.05rem !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em !important;
  color: var(--studio-ink) !important;
  margin: 0 0 4px 0 !important;
}

.panel-heading p {
  font-size: 0.875rem !important;
  line-height: 1.45 !important;
  color: var(--studio-ink-muted) !important;
  margin: 0 !important;
}

/* Remove double card chrome inside glass panels */
.glass-panel .block,
.glass-panel .form {
  background: var(--glass-surface-strong) !important;
  border: 1px solid var(--studio-rule) !important;
  border-radius: var(--studio-radius-control) !important;
  box-shadow: none !important;
}

.glass-panel .panel-heading.block,
.glass-panel .studio-divider.block,
.glass-panel .studio-examples {
  background: transparent !important;
  border: none !important;
  padding-left: 0 !important;
  padding-right: 0 !important;
}

/* Typography & labels: sentence case, crisp contrast */
.glass-panel label,
.glass-panel .label-wrap span {
  font-family: var(--studio-font-sans) !important;
  font-size: 0.84rem !important;
  font-weight: 500 !important;
  letter-spacing: 0 !important;
  text-transform: none !important;
  color: var(--studio-ink) !important;
}

/* Inputs, dropdowns, sliders, numbers */
.glass-panel input[type="text"],
.glass-panel input[type="number"],
.glass-panel textarea,
.glass-panel select,
.glass-panel .wrap-inner {
  border-radius: 10px !important;
  color: var(--studio-ink) !important;
  font-family: var(--studio-font-sans) !important;
}

.glass-panel input[type="number"] {
  font-family: var(--studio-font-mono) !important;
  font-variant-numeric: tabular-nums;
}

.glass-panel input[type="range"] {
  accent-color: var(--studio-accent);
}

/* Accordion */
.advanced-accordion {
  background: var(--studio-well) !important;
  border: 1px solid var(--studio-rule) !important;
  border-radius: var(--studio-radius-control) !important;
}

.advanced-accordion > button.label-wrap {
  padding: 12px 14px !important;
  color: var(--studio-ink) !important;
  font-weight: 500 !important;
}

/* Primary Generate button */
.generate-btn {
  min-height: 46px !important;
  border-radius: var(--studio-radius-control) !important;
  background: var(--studio-accent) !important;
  color: var(--studio-accent-ink) !important;
  font-family: var(--studio-font-sans) !important;
  font-weight: 600 !important;
  font-size: 0.95rem !important;
  letter-spacing: 0 !important;
  border: 1px solid transparent !important;
  box-shadow: 0 8px 20px -10px rgba(40, 22, 12, 0.45) !important;
  transition: background-color 160ms ease-out, transform 120ms ease-out, box-shadow 160ms ease-out !important;
}

.generate-btn:hover:not(:disabled) {
  background: var(--studio-accent-hover) !important;
  transform: translateY(-1px);
}

.generate-btn:active:not(:disabled) {
  transform: translateY(0);
}

/* Tidy 3-up studio results grid */
.results-grid {
  display: grid !important;
  grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
  gap: 14px !important;
  align-items: start !important;
}

.results-grid > .output-card {
  width: 100% !important;
  min-width: 0 !important;
  overflow: hidden !important;
  background: var(--glass-surface-strong) !important;
  border: 1px solid var(--studio-rule) !important;
  border-radius: 14px !important;
  padding: 10px !important;
  gap: 8px !important;
}

.results-grid > .output-card > .block {
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
}

.results-grid > .output-card .image-container,
.results-grid > .output-card .image-frame,
.results-grid > .output-card img {
  border-radius: var(--studio-radius-media) !important;
  aspect-ratio: 1 / 1;
  object-fit: cover;
  width: 100%;
}

.output-caption {
  font-size: 0.8rem !important;
  line-height: 1.4 !important;
  color: var(--studio-ink-muted) !important;
  padding: 0 2px !important;
}

.output-caption p {
  margin: 0 !important;
  font-size: 0.8rem !important;
  color: var(--studio-ink-muted) !important;
}

.studio-divider {
  height: 1px;
  margin: 6px 0 2px;
  border-top: 1px solid var(--studio-rule);
}

/* Example room thumbnails */
.studio-examples .gallery {
  display: grid !important;
  grid-template-columns: repeat(5, minmax(0, 1fr)) !important;
  gap: 10px !important;
}

.studio-examples button.gallery-item,
.studio-examples .examples-table button {
  background: var(--glass-surface-strong) !important;
  border: 1px solid var(--studio-rule) !important;
  border-radius: 10px !important;
  padding: 4px !important;
  overflow: hidden !important;
  transition: border-color 160ms ease-out, transform 140ms ease-out !important;
}

.studio-examples button.gallery-item:hover {
  border-color: var(--studio-accent) !important;
  transform: translateY(-1px);
}

.studio-examples img {
  border-radius: 7px !important;
  aspect-ratio: 4 / 3;
  object-fit: cover;
}

/* Instant accessible focus ring */
.gradio-container button:focus-visible,
.gradio-container input:focus-visible,
.gradio-container select:focus-visible,
.gradio-container textarea:focus-visible,
.gradio-container [tabindex]:focus-visible {
  outline: 2px solid var(--studio-focus) !important;
  outline-offset: 2px !important;
  transition: none !important;
}

@media (max-width: 1040px) {
  .results-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
  }
  .studio-examples .gallery {
    grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
  }
}

@media (max-width: 720px) {
  .gradio-container {
    padding: 16px 14px 32px !important;
  }
  .results-grid {
    grid-template-columns: minmax(0, 1fr) !important;
  }
  .studio-examples .gallery {
    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
  }
}

@media (prefers-reduced-motion: reduce) {
  .generate-btn,
  .studio-examples button.gallery-item {
    transition: none !important;
    transform: none !important;
  }
}
"""


studio_theme = StudioGlassTheme()
_blocks_params = inspect.signature(gr.Blocks.__init__).parameters
_launch_params = inspect.signature(gr.Blocks.launch).parameters
_blocks_kwargs = {"title": "ControlNet Room Restyler"}
_launch_kwargs = {"share": os.environ.get("SHARE") == "1"}

if "theme" in _blocks_params:
    _blocks_kwargs["theme"] = studio_theme
elif "theme" in _launch_params:
    _launch_kwargs["theme"] = studio_theme

if "css" in _blocks_params:
    _blocks_kwargs["css"] = STUDIO_CSS
elif "css" in _launch_params:
    _launch_kwargs["css"] = STUDIO_CSS


with gr.Blocks(**_blocks_kwargs) as demo:
    gr.Markdown(
        "# ControlNet Room Restyler\n"
        "Upload a room photo to preview a new interior aesthetic while keeping walls, windows, and furniture geometry anchored with Canny edges. "
        "Enable the comparison toggle to inspect an unguided text-to-image render side by side.",
        elem_classes=["studio-header"],
    )
    if DEVICE == "cpu":
        gr.Markdown(
            "**Running on CPU:** one image takes a few minutes. Use 384px and 20 steps.",
            elem_classes=["cpu-notice"],
        )

    with gr.Row(elem_classes=["studio-workbench"]):
        with gr.Column(scale=5, min_width=320, elem_classes=["glass-panel", "inputs-panel"]):
            gr.Markdown(
                "## Room & style controls\n"
                "Set the source photograph, target material palette, and edge-conditioning strength.",
                elem_classes=["panel-heading"],
            )
            image = gr.Image(type="pil", label="Room photo")
            style = gr.Dropdown(list(STYLES), value="Japandi", label="Style")
            extra = gr.Textbox(
                label="Extra prompt details (optional)",
                placeholder="e.g., linen curtains, travertine coffee table, morning sunlight",
            )
            strength = gr.Slider(0.3, 1.5, value=1.0, step=0.1, label="ControlNet strength")
            steps = gr.Slider(10, 40, value=25 if DEVICE == "cuda" else 20, step=1, label="Steps")
            with gr.Accordion("Advanced", open=False, elem_classes=["advanced-accordion"]):
                low = gr.Slider(50, 150, value=100, step=10, label="Canny low threshold")
                high = gr.Slider(150, 300, value=200, step=10, label="Canny high threshold")
                size = gr.Dropdown([384, 512], value=512 if DEVICE == "cuda" else 384, label="Image size")
                seed = gr.Number(value=42, precision=0, label="Seed")
            compare = gr.Checkbox(
                value=False,
                label="Also generate plain text-to-image (no ControlNet) for comparison",
            )
            btn = gr.Button("Generate", variant="primary", elem_classes=["generate-btn"])

        with gr.Column(scale=7, min_width=400, elem_classes=["glass-panel", "results-panel"]):
            gr.Markdown(
                "## Studio comparison\n"
                "Aligned outputs from edge extraction, ControlNet restyling, and optional unguided generation.",
                elem_classes=["panel-heading"],
            )
            with gr.Row(elem_classes=["results-grid"]):
                with gr.Column(min_width=0, elem_classes=["output-card"]):
                    out_canny = gr.Image(label="Canny edges", interactive=False)
                    gr.Markdown("Structural edge map extracted from the center-cropped room.", elem_classes=["output-caption"])
                with gr.Column(min_width=0, elem_classes=["output-card"]):
                    out_guided = gr.Image(label="ControlNet output", interactive=False)
                    gr.Markdown("Restyled room preserving walls, openings, and furniture placement.", elem_classes=["output-caption"])
                with gr.Column(min_width=0, elem_classes=["output-card"]):
                    out_plain = gr.Image(label="Plain text-to-image", interactive=False)
                    gr.Markdown("Unguided SD 1.5 render without spatial conditioning (optional).", elem_classes=["output-caption"])

            gr.HTML('<div class="studio-divider" aria-hidden="true"></div>')
            gr.Markdown(
                "## Sample rooms\n"
                "Select a prepared room photograph to populate the input frame.",
                elem_classes=["panel-heading"],
            )
            with gr.Column(elem_classes=["studio-examples"]):
                gr.Examples(
                    [[str(p)] for p in sorted(Path("inputs").glob("room*.jpg"))],
                    inputs=[image],
                    label="Room presets",
                )

    btn.click(
        run,
        [image, style, extra, strength, steps, low, high, size, compare, seed],
        [out_canny, out_guided, out_plain],
    )

if __name__ == "__main__":
    demo.launch(**_launch_kwargs)
