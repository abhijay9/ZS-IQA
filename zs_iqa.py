"""ZS-IQA: training-free perceptual similarity from foundation model features."""
from collections import OrderedDict

import torch
import torch.nn.functional as F

from distances import DISTANCES, cos_maps, l2_maps
from models import get_model
from utils import get_indxs_sliding_window

WINDOW_SIZE = 224
FEATURE_MODELS = ('clip', 'dino', 'imagenet_vit')


def _vit_layers(model):
    """Transformer layers of a Hugging Face ViT/DINO model, for transformers 4 and 5."""
    model = getattr(model, 'vit', model)
    model = getattr(model, 'encoder', model)
    return model.layer if hasattr(model, 'layer') else model.layers


class ZS_IQA:
    """Distance between two images; lower means more similar.

    Args:
        model_name: Any name accepted by ``get_model``.
        device: Torch device.
        batch_size: Number of 224x224 windows encoded at once.
        cache_size: Bytes of reference features to keep, for calls with ``ref_key``.
    """

    def __init__(self, model_name, device, batch_size=32, cache_size=0):
        self.model_name = model_name
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.cache_used = 0
        self.model = get_model(model_name, device)
        self.is_feature_model = any(k in model_name for k in FEATURE_MODELS)
        self.is_embed = 'embed' in model_name
        # Layers of CNN backbones have different shapes and stay in a list.
        self.is_cnn = 'convnext' in model_name or 'rn50' in model_name
        # OpenAI CLIP runs in half precision on the GPU.
        half = 'clip' in model_name and 'openclip' not in model_name
        self.dtype = torch.float16 if half and self.device.type == 'cuda' else torch.float32
        self.feats = []
        if self.is_feature_model and not self.is_embed:
            self._register_hooks()

    def _register_hooks(self):
        name, model = self.model_name, self.model
        self.batch_first = True
        if 'clip' in name and 'vitb32' in name:
            layers = model.transformer.resblocks
            # OpenAI CLIP blocks work on (tokens, batch, channels).
            self.batch_first = getattr(model.transformer, 'batch_first', False)
        elif 'convnext' in name:
            layers = [block for stage in model.trunk.stages for block in stage.blocks]
        elif 'rn50' in name:
            layers = [model.avgpool, model.layer1, model.layer2, model.layer3, model.layer4]
        else:
            layers = _vit_layers(model)

        def hook(module, inputs, output):
            self.feats.append(output[0] if isinstance(output, tuple) else output)

        for layer in layers:
            layer.register_forward_hook(hook)

    def _encode(self, windows):
        """Return ``(B, L, T, C)`` features, or a list of ``(B, ...)`` layers for CNNs."""
        self.feats = []
        output = self.model(windows)
        if self.is_embed:
            return [output]
        feats, self.feats = self.feats, []
        if self.is_cnn:
            return feats
        if not self.batch_first:
            feats = [f.transpose(0, 1) for f in feats]
        # Half precision is not enough for the distances: SKLD and JSD become NaN.
        return torch.stack(feats, dim=1).float()

    def _windows(self, img):
        h, w = img.shape[-2:]
        size = WINDOW_SIZE
        return torch.cat([
            img[:, :, i:i + size, j:j + size]
            for i in get_indxs_sliding_window(length=h)
            for j in get_indxs_sliding_window(length=w)
        ])

    def _features(self, img, key=None):
        """Yield the features of each batch of windows, reusing cached ones."""
        if key is not None and key in self.cache:
            self.cache.move_to_end(key)
            yield from self.cache[key][0]
            return
        batches = []
        keep = key is not None and self.cache_size > 0
        size = 0
        for windows in self._windows(img).split(self.batch_size):
            feats = self._encode(windows)
            if keep:
                size += sum(f.numel() * f.element_size() for f in feats)
                keep = size <= self.cache_size
                batches = batches + [feats] if keep else []
            yield feats
        if keep:
            self.cache[key] = (batches, size)
            self.cache_used += size
            while self.cache_used > self.cache_size:
                self.cache_used -= self.cache.popitem(last=False)[1][1]

    def _distance(self, dis, ref, distance):
        if self.is_embed or self.is_cnn:
            if distance == 'l2':
                return l2_maps(dis, ref)
            if distance == 'cos':
                return cos_maps(dis, ref, ignore_invalid='rn50' in self.model_name and not self.is_embed)
            raise ValueError(f'{self.model_name} supports only the l2 and cos distances.')
        return DISTANCES[distance](dis, ref)

    @torch.no_grad()
    def get_score(self, ref, dis, distance='l2', ref_key=None):
        """Score one pair of ``(1, 3, H, W)`` images in ``[0, 1]``.

        ``ref_key`` identifies the reference image, so that its features can be
        reused for the next distorted versions of it.
        """
        if not self.is_feature_model:
            return self.model(dis.to(self.device), ref.to(self.device)).item()
        if distance not in DISTANCES:
            raise ValueError(f'Unknown distance {distance!r}; choose from {list(DISTANCES)}.')
        if ref.shape != dis.shape:
            raise ValueError(f'Image sizes differ: {tuple(ref.shape)} vs {tuple(dis.shape)}.')

        ref, dis = (x.to(self.device, self.dtype) for x in (ref, dis))
        if min(dis.shape[-2:]) < WINDOW_SIZE:
            scale = WINDOW_SIZE / min(dis.shape[-2:])
            size = [max(WINDOW_SIZE, round(s * scale)) for s in dis.shape[-2:]]
            ref, dis = (F.interpolate(x, size, mode='bilinear', align_corners=False) for x in (ref, dis))
        scores = [
            self._distance(d, r, distance)
            for r, d in zip(self._features(ref, ref_key), self._features(dis))
        ]
        return torch.cat(scores).double().mean().item()
