"""Run with ``python -m pytest`` from the repository root. No weights are downloaded."""
import os
import sys

import pytest
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import zs_iqa
from distances import DISTANCES
from utils import get_indxs_sliding_window


@pytest.mark.parametrize('name', list(DISTANCES))
def test_batched_distances_match_single_windows(name):
    torch.manual_seed(0)
    x, y = torch.randn(2, 3, 12, 50, 64)
    score = DISTANCES[name](x, y)
    single = torch.cat([DISTANCES[name](x[i:i + 1], y[i:i + 1]) for i in range(3)])
    torch.testing.assert_close(score, single)
    same = DISTANCES[name](x, x)
    assert torch.isfinite(same).all() and (same < 1e-2).all()


class Layer(nn.Module):
    def __init__(self, as_tuple):
        super().__init__()
        self.linear = nn.Linear(16, 16)
        self.as_tuple = as_tuple

    def forward(self, x):
        x = x + self.linear(x)
        return (x,) if self.as_tuple else x


class ViT(nn.Module):
    """Mimics the layer layout of transformers 4 (encoder.layer, tuples) and 5 (layers)."""

    def __init__(self, version):
        super().__init__()
        layers = nn.ModuleList([Layer(version == 4) for _ in range(12)])
        self.patch = nn.Conv2d(3, 16, 16, 16)
        if version == 4:
            self.encoder = nn.Module()
            self.encoder.layer = layers
        else:
            self.layers = layers

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        for layer in self.encoder.layer if hasattr(self, 'encoder') else self.layers:
            x = layer(x)
            x = x[0] if isinstance(x, tuple) else x
        return x


def make_metric(monkeypatch, version, **kwargs):
    torch.manual_seed(0)
    model = ViT(version)
    monkeypatch.setattr(zs_iqa, 'get_model', lambda name, device: model)
    return zs_iqa.ZS_IQA('dinov1', 'cpu', **kwargs)


def test_transformers_versions_batches_and_cache_agree(monkeypatch):
    ref, dis = torch.rand(2, 1, 3, 300, 500)
    score = make_metric(monkeypatch, 4).get_score(ref, dis)
    metric = make_metric(monkeypatch, 5, batch_size=2, cache_size=2 ** 30)
    for _ in range(2):
        assert metric.get_score(ref, dis, ref_key='a') == pytest.approx(score, rel=1e-5)
    assert len(metric.cache) == 1


def test_cache_stays_within_its_size(monkeypatch):
    ref = torch.rand(1, 3, 224, 224)
    metric = make_metric(monkeypatch, 5, cache_size=2 * 12 * 196 * 16 * 4)
    for key in 'abc':
        metric.get_score(ref, ref, ref_key=key)
    assert list(metric.cache) == ['b', 'c'] and metric.cache_used <= metric.cache_size


def test_small_images_and_errors(monkeypatch):
    metric = make_metric(monkeypatch, 5)
    ref, dis = torch.rand(2, 1, 3, 100, 150)
    assert metric.get_score(ref, dis) > 0
    with pytest.raises(ValueError, match='sizes differ'):
        metric.get_score(ref, dis[..., :120])
    with pytest.raises(ValueError, match='Unknown distance'):
        metric.get_score(ref, dis, distance='l1')


@pytest.mark.parametrize(('length', 'expected'), [(224, [0]), (424, [0, 200]), (512, [0, 200, 288])])
def test_sliding_window(length, expected):
    assert list(get_indxs_sliding_window(length)) == expected
