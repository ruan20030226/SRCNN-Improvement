"""Image restoration functions used by the Colab demonstration."""
from pathlib import Path
import importlib.util
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

from improved_srcnn import QualityBlock, QualityGate, QualitySRCNN


class OriginalSRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 9, padding=4)
        self.conv2 = nn.Conv2d(64, 32, 5, padding=2)
        self.conv3 = nn.Conv2d(32, 1, 5, padding=2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.conv3(self.relu(self.conv2(self.relu(self.conv1(x)))))


def load_our_model(weights_path, device):
    model = QualityGate(QualitySRCNN())
    for _ in range(3):
        model.base.blocks.append(QualityBlock())
    checkpoint = torch.load(weights_path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model.to(device).eval()


def load_original_model(weights_path, device):
    model = OriginalSRCNN()
    model.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True), strict=True)
    return model.to(device).eval()


def load_swinir_model(repo_path, weights_path, device):
    path = Path(repo_path) / 'models' / 'network_swinir.py'
    spec = importlib.util.spec_from_file_location('swinir_official_demo', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.SwinIR(upscale=3, in_chans=3, img_size=64, window_size=8,
                          img_range=1., depths=[6] * 6, embed_dim=180,
                          num_heads=[6] * 6, mlp_ratio=2, upsampler='pixelshuffle',
                          resi_connection='1conv')
    checkpoint = torch.load(weights_path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['params'], strict=True)
    return model.to(device).eval()


def ensemble8(fn, x):
    results = []
    for flip in (False, True):
        for k in range(4):
            transformed = torch.rot90(x, k, (-2, -1))
            if flip:
                transformed = torch.flip(transformed, (-1,))
            out = fn(transformed)
            if flip:
                out = torch.flip(out, (-1,))
            results.append(torch.rot90(out, -k, (-2, -1)))
    return torch.stack(results).mean(0)


def _swin_predict(model, x):
    h, w = x.shape[-2:]
    # Replication handles one-pixel inputs, where reflect padding is invalid.
    mode = 'reflect' if h > (-h) % 8 and w > (-w) % 8 else 'replicate'
    padded = F.pad(x, (0, (-w) % 8, 0, (-h) % 8), mode=mode)
    return model(padded)[..., :h * 3, :w * 3]


def restore_image(image, method, *, device, model=None, ensemble=False):
    """Return a 3x Bicubic image, a restored RGB image, and elapsed seconds.

    Input is treated as the low-resolution image; no ground truth is assumed.
    """
    image = image.convert('RGB')
    if image.width < 1 or image.height < 1:
        raise ValueError('이미지 크기가 올바르지 않습니다.')
    bicubic = image.resize((image.width * 3, image.height * 3), Image.Resampling.BICUBIC)
    started = time.perf_counter()
    if method == 'bicubic':
        return bicubic, bicubic.copy(), time.perf_counter() - started
    if model is None:
        raise ValueError('선택한 모델의 가중치를 먼저 불러와야 합니다.')
    device = torch.device(device)
    with torch.inference_mode():
        if method in ('original', 'ours'):
            rgb = np.asarray(bicubic, dtype=np.float32)
            y = 16.0 + (64.738 * rgb[..., 0] + 129.057 * rgb[..., 1] + 25.064 * rgb[..., 2]) / 256.0
            x = torch.from_numpy(y / 255.0)[None, None].to(device)
            out = (ensemble8(model, x) if ensemble else model(x)).clamp(0, 1)
            predicted = out[0, 0].cpu().numpy() * 255.0
            delta = (predicted - y)[..., None] * (256.0 / 219.0)
            output = np.clip(np.rint(rgb + delta), 0, 255).astype(np.uint8)
        elif method == 'swinir':
            rgb = np.asarray(image, dtype=np.float32) / 255.0
            x = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device)
            fn = lambda a: _swin_predict(model, a)
            out = (ensemble8(fn, x) if ensemble else fn(x)).clamp(0, 1)
            output = np.rint(out[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        else:
            raise ValueError('알 수 없는 복원 방식입니다.')
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return bicubic, Image.fromarray(output), time.perf_counter() - started
