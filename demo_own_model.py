"""Run the experimental C model on an image; input is the low-resolution image."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from improved_srcnn import EdgeAdaptiveSRCNN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path, help='Low-resolution image')
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('demo_output'))
    parser.add_argument('--scale', type=int, default=3, choices=[3])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = Image.open(args.image).convert('RGB')
    enlarged = source.resize((source.width * args.scale, source.height * args.scale), Image.Resampling.BICUBIC)
    rgb = np.asarray(enlarged, dtype=np.float32)
    # Limited-range BT.601 luma, matching the training data. Preserve colour
    # differences while replacing only the luminance prediction.
    y = 16.0 + (64.738 * rgb[..., 0] + 129.057 * rgb[..., 1] + 25.064 * rgb[..., 2]) / 256.0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EdgeAdaptiveSRCNN().to(device).eval()
    checkpoint = torch.load(args.weights, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    with torch.inference_mode():
        tensor = torch.from_numpy(y / 255.0)[None, None].to(device)
        predicted = model(tensor).clamp(0, 1).squeeze().cpu().numpy() * 255.0
    # BT.601 inverse luminance gain; leave the bicubic chroma components intact.
    delta = (predicted - y)[..., None] * (256.0 / 219.0)
    restored = np.clip(np.rint(rgb + delta), 0, 255).astype(np.uint8)
    enlarged.save(args.output / 'bicubic.png')
    Image.fromarray(restored).save(args.output / 'restored.png')
    print(f'입력 {source.size} -> 출력 {enlarged.size}; 장치: {device}')
    print(f'저장 위치: {args.output.resolve()}')


if __name__ == '__main__':
    main()
