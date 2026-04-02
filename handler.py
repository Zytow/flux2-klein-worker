import runpod
import torch
import base64
import io
import os
from diffusers import FluxPipeline

MODEL_PATH = os.environ.get("MODEL_PATH", "/runpod-volume/models/flux2-klein-9b")

print(f"Lade FLUX.2 klein 9B von: {MODEL_PATH}")
pipe = FluxPipeline.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
).to("cuda")
print("FLUX.2 klein 9B bereit")

STYLE_PRESETS = {
    "default":   "",
    "thumbnail": "YouTube thumbnail, eye-catching, vibrant colors, high contrast, professional, ",
    "text":      "sharp readable text, bold typography, high contrast, ",
    "realistic": "photorealistic, 8K, RAW photo, ultra-detailed, cinematic, ",
    "photo":     "DSLR photography, natural lighting, sharp focus, ",
    "comic":     "comic book style, bold outlines, cel shading, vibrant, ",
    "cinematic": "cinematic shot, film grain, anamorphic lens, ",
}

def handler(job):
    inp   = job["input"]
    style = inp.get("style", "thumbnail")
    prompt = STYLE_PRESETS.get(style, "") + inp.get("prompt", "")
    seed   = inp.get("seed", -1)

    gen = torch.Generator("cuda")
    if seed != -1:
        gen.manual_seed(seed)

    result = pipe(
        prompt=prompt,
        negative_prompt=inp.get("negative_prompt", "blur, watermark, low quality"),
        width=inp.get("width", 1280),
        height=inp.get("height", 720),
        num_inference_steps=inp.get("steps", 4),
        guidance_scale=inp.get("guidance_scale", 3.5),
        num_images_per_prompt=inp.get("num_images", 1),
        generator=gen,
    )

    images_b64 = []
    for img in result.images:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        images_b64.append(base64.b64encode(buf.getvalue()).decode())

    return {
        "images": images_b64,
        "count": len(images_b64),
        "style_used": style,
        "width": inp.get("width", 1280),
        "height": inp.get("height", 720),
    }

runpod.serverless.start({"handler": handler})
