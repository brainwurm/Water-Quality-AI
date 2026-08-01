import csv
from collections import Counter

import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from PIL import Image


class MicroorganismDataset(Dataset):
    """Microorganism images for one split, read from the unified manifest.

    Reading the manifest rather than walking directories keeps the class index
    identical across train/val/test and across the training, evaluation, and
    quantization entry points -- walking a split directory independently would
    renumber classes whenever a split happened to be missing one.
    """

    def __init__(self, manifest_path, classes, transform=None, split='train'):
        """
        Args:
            manifest_path (str): CSV written by src.data.manifest.build_manifest.
            classes (list[str]): ordered class names; index position is the label.
            transform (callable, optional): transform applied to the PIL image.
            split (str): 'train', 'val', or 'test'.
        """
        self.transform = transform
        self.split = split
        self.classes = list(classes)
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}

        self.samples = []
        with open(manifest_path, newline='') as fh:
            for row in csv.DictReader(fh):
                if row['split'] != split:
                    continue
                name = row['class_name']
                if name not in self.class_to_idx:
                    raise ValueError(
                        f'manifest class {name!r} is absent from classes.json; '
                        're-run scripts/prepare_data.py so both stay in sync'
                    )
                self.samples.append((row['path'], self.class_to_idx[name], row['source']))

        if not self.samples:
            raise ValueError(f'no samples for split {split!r} in {manifest_path}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, _ = self.samples[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label

    def class_counts(self):
        """Images per class index, length num_classes (zeros included)."""
        counts = Counter(label for _, label, _ in self.samples)
        return [counts.get(i, 0) for i in range(len(self.classes))]

    def class_weights(self):
        """Inverse-frequency weights for CrossEntropyLoss, mean-normalised.

        Classes absent from this split get weight 0 so they contribute no loss
        rather than an infinite one.
        """
        counts = self.class_counts()
        total = sum(counts)
        n_present = sum(1 for c in counts if c > 0)
        weights = [total / (n_present * c) if c > 0 else 0.0 for c in counts]
        return torch.tensor(weights, dtype=torch.float32)

    def balanced_sampler(self):
        """Sampler that draws each class with roughly equal probability."""
        counts = self.class_counts()
        sample_weights = [1.0 / counts[label] for _, label, _ in self.samples]
        return WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(self.samples),
            replacement=True,
        )
