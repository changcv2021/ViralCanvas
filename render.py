"""Render one input with the frozen ViralCanvas forward image path."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import torch
from safetensors.torch import load_file
from safetensors import safe_open
from viralcanvas.generator import ImageGenerator, restore_trainable


@torch.no_grad()
def render(stage, weights, sd35, seed, features=None):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This reference renderer requires a BF16-capable CUDA GPU.")
    device = torch.device("cuda")
    features = features or weights / "example" / (stage + ".safetensors")
    with safe_open(str(features), framework="pt", device="cpu") as file:
        if (file.metadata() or {}).get("stage") != stage:
            raise ValueError(f"Expected features for {stage}.")
        bins = file.get_tensor("bins").to(device)
        sizes = file.get_tensor("counts").to(device)
        global_condition = file.get_tensor("global_condition").to(device)
    stage_dir = weights / stage
    config = json.loads((stage_dir / "inference.json").read_text())
    empty = load_file(str(stage_dir / "empty_prompt.safetensors"))
    with TemporaryDirectory() as tmp:
        cache = Path(tmp) / "prompt.pt"
        torch.save(dict(empty, prompt="", model_path=str(sd35), guidance_scale=1.0), cache)
        generator = ImageGenerator(sd35, cache, config)
    restore_trainable(generator, load_file(str(stage_dir / "generator.safetensors")))
    generator.eval().to(device)
    side = 512 // generator.generator.vae_scale
    noise = torch.randn((1, generator.generator.latent_channels, side, side), device=device,
                        dtype=torch.bfloat16, generator=torch.Generator(device=device).manual_seed(seed))
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        condition, _ = generator.write(bins, sizes)
        condition = condition + global_condition[:, None].to(condition.dtype)
        rgb = generator.generator(condition, {"s2": 3673, "s3": 16800}[stage], noise)
    pixels = (rgb[0].float().permute(1, 2, 0).clamp(0, 1) * 255).round().byte().cpu().numpy()
    return Image.fromarray(pixels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, help="Stage-matched feature file. Defaults to the bundled MS2 control.")
    parser.add_argument("--stage", choices=("s2", "s3"), default="s3")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--sd35", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = render(args.stage, args.weights, args.sd35, args.seed, args.features)
    result.save(args.output, format="PNG")
