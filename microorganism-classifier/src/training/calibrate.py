"""Temperature scaling for calibrated confidence.

A trained CNN-transformer is systematically overconfident: it will report 0.97
on inputs it gets right 0.70 of the time. That matters here more than it
usually does, because the risk tier is gated on a confidence threshold. An
uncalibrated 0.97 sails past a 0.55 gate and produces a confident verdict on
what was really a coin flip.

Temperature scaling fits a single scalar T on held-out data and divides the
logits by it. It cannot change which class wins, so accuracy is untouched --
it only corrects how sure the model claims to be.
"""

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.evaluation.metrics import expected_calibration_error


@torch.no_grad()
def collect_logits(model, loader, device):
    model.eval()
    logits, labels = [], []
    for images, targets in tqdm(loader, desc='collecting logits'):
        out = model(images.to(device, non_blocking=True))
        logits.append(out.float().cpu())
        labels.append(targets)
    return torch.cat(logits), torch.cat(labels)


def fit_temperature(logits, labels, max_iter=200):
    """Optimise a single temperature against NLL on the validation set."""
    log_temperature = nn.Parameter(torch.zeros(1))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.05, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        # Optimise in log space so temperature cannot go negative or hit zero.
        loss = criterion(logits / log_temperature.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.exp().item())


def calibrate(model, val_loader, device, energy_percentile=99.5):
    """Fit temperature and report calibration before and after.

    Args:
        energy_percentile: percentile of in-distribution validation energy used
            as the abstain cutoff. This directly sets the false-abstain rate on
            good input -- at the 95th percentile, one valid reading in twenty is
            refused, which users experience as the tool being broken. 99.5 keeps
            that near 1 in 200 while still catching genuinely unfamiliar images.
    """
    logits, labels = collect_logits(model, val_loader, device)

    probs_before = torch.softmax(logits, dim=1).numpy()
    ece_before = expected_calibration_error(probs_before, labels.numpy())

    temperature = fit_temperature(logits, labels)

    probs_after = torch.softmax(logits / temperature, dim=1).numpy()
    ece_after = expected_calibration_error(probs_after, labels.numpy())

    print(f'temperature      {temperature:.4f}')
    print(f'ECE before       {ece_before:.4f}')
    print(f'ECE after        {ece_after:.4f}')
    if temperature > 1.0:
        print('T > 1 means the model was overconfident and has been softened.')
    else:
        print('T < 1 means the model was underconfident and has been sharpened.')

    # Energy threshold for the abstain path, set from the in-distribution
    # validation set: anything with higher energy than almost all known-good
    # input is treated as out of distribution.
    energy = -torch.logsumexp(logits / temperature, dim=1).numpy()
    energy_threshold = float(np.percentile(energy, energy_percentile))
    false_abstain = float((energy > energy_threshold).mean())
    print(f'energy threshold {energy_threshold:.4f} '
          f'(p{energy_percentile} of val energy)')
    print(f'false abstain    {false_abstain:.2%} of valid validation images')

    return {
        'temperature': temperature,
        'ece_before': ece_before,
        'ece_after': ece_after,
        'energy_threshold': energy_threshold,
        'energy_percentile': energy_percentile,
        'false_abstain_rate': false_abstain,
    }
