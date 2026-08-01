"""Tests for the model, the manifest, and the data layer."""

import csv
from collections import defaultdict

import pytest
import torch

from src.data.manifest import drop_thin_classes, load_classes, stratified_split
from src.models.hybrid_model import HybridCNNTransformer
from src.utils.config import load_config


@pytest.fixture(scope='module')
def config():
    return load_config('configs/default.yaml')


@pytest.fixture(scope='module')
def model():
    return HybridCNNTransformer(num_classes=54, pretrained=False)


class TestModel:
    def test_forward_shape(self, model):
        model.eval()
        with torch.no_grad():
            out = model(torch.randn(2, 3, 224, 224))
        assert out.shape == (2, 54)

    def test_token_grid_is_stride_16(self, model):
        """Stride 32 would give a 7x7 grid, too coarse for bacterial cells."""
        assert model.grid_size == 14

    def test_no_dead_parameters(self, model):
        """Every parameter must be reachable from the output.

        timm's features_only wrapper can keep backbone stages the forward pass
        never reaches; they inflate the checkpoint and the download for nothing.

        Reachability is tested as ``grad is None``, not as a zero gradient.
        Residual backbones zero-initialise the last norm gamma in each block, so
        whole branches legitimately have exactly zero gradient on the first step
        and would otherwise look dead when they are merely asleep.
        """
        model.train()
        model.zero_grad()
        model(torch.randn(1, 3, 224, 224)).sum().backward()

        unreachable = [
            name for name, p in model.named_parameters() if p.grad is None
        ]
        assert unreachable == [], f'parameters not reachable: {unreachable[:5]}'

    def test_fits_the_size_budget(self, model):
        """INT8 is roughly one byte per parameter; keep it deployable."""
        total = sum(p.numel() for p in model.parameters())
        assert total / 1e6 < 8.0, f'{total / 1e6:.2f}M parameters is too large'

    def test_freeze_backbone_toggles_gradients(self, model):
        model.freeze_backbone(True)
        assert not any(p.requires_grad for p in model.backbone.parameters())
        model.freeze_backbone(False)
        assert all(p.requires_grad for p in model.backbone.parameters())

    def test_param_groups_exclude_norms_from_decay(self, model):
        groups = model.param_groups(lr=1e-3, backbone_lr_mult=0.1)
        assert len(groups) == 4
        assert any(g['weight_decay'] == 0.0 for g in groups)
        # Backbone learns more slowly than the randomly initialised head.
        assert min(g['lr'] for g in groups) < max(g['lr'] for g in groups)

    def test_batch_independence(self, model):
        """Samples in a batch must not influence each other."""
        model.eval()
        x = torch.randn(4, 3, 224, 224)
        with torch.no_grad():
            batched = model(x)
            single = model(x[1:2])
        assert torch.allclose(batched[1], single[0], atol=1e-4)


class TestManifest:
    def test_stratified_split_keeps_every_class_in_train(self):
        samples = [(f'{c}/{i}.png', c) for c in 'ABC' for i in range(20)]
        assignments = stratified_split(samples, 0.7, 0.15, seed=42)

        by_split = defaultdict(set)
        for _, class_name, split in assignments:
            by_split[split].add(class_name)

        assert by_split['train'] == {'A', 'B', 'C'}
        assert by_split['val'] == {'A', 'B', 'C'}

    def test_small_classes_survive_the_split(self):
        """DiBaS has ~20 images per species; a global split can empty one out."""
        samples = [(f'tiny/{i}.png', 'tiny') for i in range(3)]
        splits = {s for _, _, s in stratified_split(samples, 0.7, 0.15, seed=1)}
        assert 'train' in splits

    def test_split_is_deterministic(self):
        samples = [(f'{c}/{i}.png', c) for c in 'AB' for i in range(10)]
        a = stratified_split(samples, 0.7, 0.15, seed=7)
        b = stratified_split(samples, 0.7, 0.15, seed=7)
        assert a == b

    def test_no_image_appears_in_two_splits(self):
        samples = [(f'{c}/{i}.png', c) for c in 'ABC' for i in range(20)]
        paths = [p for p, _, _ in stratified_split(samples, 0.7, 0.15, seed=42)]
        assert len(paths) == len(set(paths))


class TestThinClasses:
    """EMDS-7 holds classes with a single crop; they cannot be split at all."""

    @staticmethod
    def samples(**counts):
        return [(f'{c}/{i}.png', c) for c, n in counts.items() for i in range(n)]

    def test_drops_classes_below_the_threshold(self):
        kept, dropped = drop_thin_classes(
            self.samples(big=30, small=3), min_per_class=20)
        assert set(dropped) == {'small'}
        assert {c for _, c in kept} == {'big'}

    def test_keeps_a_class_exactly_at_the_threshold(self):
        kept, dropped = drop_thin_classes(self.samples(edge=20), min_per_class=20)
        assert dropped == {}
        assert len(kept) == 20

    def test_zero_threshold_keeps_everything(self):
        samples = self.samples(big=30, singleton=1)
        kept, dropped = drop_thin_classes(samples, min_per_class=0)
        assert kept == samples and dropped == {}

    def test_reports_what_it_dropped(self):
        # The count matters: it is how you tell "trimmed a long tail" from
        # "silently discarded half the dataset".
        _, dropped = drop_thin_classes(
            self.samples(a=30, b=2, c=1), min_per_class=20)
        assert dropped == {'b': 2, 'c': 1}

    def test_surviving_classes_can_be_split_three_ways(self):
        kept, _ = drop_thin_classes(
            self.samples(a=20, b=25, c=1), min_per_class=20)
        splits = defaultdict(set)
        for _, class_name, split in stratified_split(kept, 0.7, 0.15, seed=42):
            splits[split].add(class_name)
        assert splits['train'] == splits['val'] == splits['test'] == {'a', 'b'}


@pytest.fixture(scope='module')
def manifest_rows():
    try:
        with open('data/manifest.csv', newline='') as fh:
            return list(csv.DictReader(fh))
    except FileNotFoundError:
        pytest.skip('no manifest; run scripts/prepare_data.py')


class TestGeneratedData:
    """Guards on the manifest actually on disk, if one has been built."""

    def test_class_indices_match_the_class_list(self, manifest_rows):
        classes = load_classes('data/classes.json')
        for row in manifest_rows:
            assert classes[int(row['class_idx'])] == row['class_name']

    def test_no_leakage_between_splits(self, manifest_rows):
        by_split = defaultdict(set)
        for row in manifest_rows:
            by_split[row['split']].add(row['path'])
        assert not (by_split['train'] & by_split['test'])
        assert not (by_split['train'] & by_split['val'])
        assert not (by_split['val'] & by_split['test'])

    def test_every_class_is_represented_in_training(self, manifest_rows):
        classes = set(load_classes('data/classes.json'))
        trained = {r['class_name'] for r in manifest_rows if r['split'] == 'train'}
        assert classes - trained == set()
