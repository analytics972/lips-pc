"""
Robustness of learned vs. fixed measurement matrices to non-ideal acquisition
effects: readout noise (Gaussian, shot) and mask-fabrication defects (D -> D+N).

For each mode (learned=residual_dct, dct2d, hadamard2d, random) and M in
{8, 32, 128} on MNIST:
  1. Obtain the (M, D) measurement matrix (Phase 1 training for "learned",
     closed-form construction for the fixed modes) and train a classifier on
     its CLEAN measurements (Phase 2) -- same recipe/classifier as the rest
     of this project, so the clean-condition numbers are comparable to the
     paper's Table 1/2.
  2. With that trained matrix+classifier FROZEN (no retraining -- this
     simulates deploying an already-built/trained system under conditions it
     was never trained for, which is the realistic non-ideal scenario), sweep:
       a. Readout noise added to y = Dx AFTER acquisition:
          - Gaussian: fixed-variance noise, swept by target SNR (dB).
          - Shot: signal-dependent noise, y_noisy = y + level*sqrt(|y|)*eps
            (a lightweight proxy for photon-counting/shot noise; not a full
            physical photodetector model -- see paper discussion).
       b. Mask fabrication defects: the matrix itself is perturbed ONCE,
          D_noisy = D + N, N ~ Gaussian with std = alpha * std(D), alpha
          swept; measurements are then y = D_noisy @ x for every test image
          (same defective physical mask used throughout). Averaged over
          several independent defect draws per alpha.

Saves raw numbers to robustness_results/results.json and the two figures
(robustness_results/noise_robustness_readout.png, noise_robustness_defect.png
-- matching the paper's Fig. 9/10 exactly, including the Fig. 10 zoom
insets) via robustness_plots.py.
"""
import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import robustness_plots
from config import (
    DEVICE, DATASET, DIFFUSER_ARCH, DATA_DIR, BATCH_SIZE, NUM_CLASSES, FLAT_DIM,
    LABEL_SMOOTHING, MIXUP_ALPHA, GRADIENT_CLIP,
    PHASE2_LR, PHASE2_WARMUP_EPOCHS, PHASE2_WEIGHT_DECAY,
)
from models import ClassifierResNet
from diffusers import DiffuserFactory, compute_measurements
from pipeline import TrainingPipeline
from utils import get_dataset_and_transforms

MODES = ["learned", "dct2d", "hadamard2d", "random"]
M_VALUES = [8, 32, 128]
LEARNED_PHASE1_EPOCHS = 10  # explicit, independent of config.py's PHASE1_EPOCHS
PHASE2_EPOCHS = 8
GAUSSIAN_SNR_DB = [20, 10, 5, 0]          # None (clean) is evaluated separately
SHOT_NOISE_LEVELS = [0.05, 0.1, 0.2, 0.4]
MASK_DEFECT_ALPHAS = [0.05, 0.1, 0.2, 0.4]
MASK_DEFECT_TRIALS = 5
OUT_DIR = "robustness_results"
SEED = 0


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def train_phase2_classifier(matrix, train_loader, test_loader, epochs=PHASE2_EPOCHS):
    """Train a fresh ClassifierResNet on clean measurements from `matrix`.

    Mirrors pipeline.py::_phase2_train_fixed's recipe (SGD, warmup+cosine,
    mixup, label smoothing) but also returns the trained classifier itself,
    which the noise sweep below needs and the original function discards.
    """
    M = matrix.shape[0]
    classifier = ClassifierResNet(M, num_classes=NUM_CLASSES).to(DEVICE)
    optimizer = optim.SGD(classifier.parameters(), lr=PHASE2_LR, momentum=0.9,
                           weight_decay=PHASE2_WEIGHT_DECAY, nesterov=True)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs - PHASE2_WARMUP_EPOCHS), eta_min=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    test_meas, test_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            test_meas.append(compute_measurements(matrix, images).cpu())
            test_labels.append(labels)
    test_meas = torch.cat(test_meas).to(DEVICE)
    test_labels = torch.cat(test_labels).to(DEVICE)

    best_acc, best_state = 0.0, None
    for epoch in range(epochs):
        if epoch < PHASE2_WARMUP_EPOCHS:
            for pg in optimizer.param_groups:
                pg['lr'] = PHASE2_LR * (epoch + 1) / PHASE2_WARMUP_EPOCHS

        classifier.train()
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            with torch.no_grad():
                meas = compute_measurements(matrix, images)
            lam = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA))
            perm = torch.randperm(images.size(0), device=DEVICE)
            meas_mix = lam * meas + (1 - lam) * meas[perm]
            logits = classifier(meas_mix)
            loss = lam * criterion(logits, labels) + (1 - lam) * criterion(logits, labels[perm])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), GRADIENT_CLIP)
            optimizer.step()

        classifier.eval()
        with torch.no_grad():
            preds = classifier(test_meas).argmax(1)
            acc = (preds == test_labels).float().mean().item()
        if acc > best_acc:
            best_acc, best_state = acc, {k: v.clone() for k, v in classifier.state_dict().items()}
        print(f"    [Phase2] epoch {epoch+1}/{epochs}: val_acc={acc:.2%} best={best_acc:.2%}")

        if epoch >= PHASE2_WARMUP_EPOCHS:
            scheduler.step()

    classifier.load_state_dict(best_state)
    classifier.eval()
    return classifier, best_acc


@torch.no_grad()
def eval_accuracy(classifier, matrix, test_loader):
    correct, total = 0, 0
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        meas = compute_measurements(matrix, images)
        preds = classifier(meas).argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total


@torch.no_grad()
def eval_gaussian_readout_noise(classifier, matrix, test_loader, snr_db, signal_rms):
    sigma = signal_rms * (10 ** (-snr_db / 20.0))
    correct, total = 0, 0
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        meas = compute_measurements(matrix, images)
        meas_noisy = meas + sigma * torch.randn_like(meas)
        preds = classifier(meas_noisy).argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total


@torch.no_grad()
def eval_shot_readout_noise(classifier, matrix, test_loader, level):
    correct, total = 0, 0
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        meas = compute_measurements(matrix, images)
        meas_noisy = meas + level * torch.sqrt(meas.abs() + 1e-6) * torch.randn_like(meas)
        preds = classifier(meas_noisy).argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total


@torch.no_grad()
def eval_mask_defect(classifier, matrix, test_loader, alpha, n_trials=MASK_DEFECT_TRIALS):
    mat_std = matrix.std().item()
    accs = []
    for trial in range(n_trials):
        defect = torch.randn_like(matrix) * (alpha * mat_std)
        matrix_defective = matrix + defect
        correct, total = 0, 0
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            meas = compute_measurements(matrix_defective, images)
            preds = classifier(meas).argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        accs.append(correct / total)
    return float(np.mean(accs)), float(np.std(accs))


def main():
    assert DATASET == "mnist", (
        f"config.py DATASET={DATASET!r}, expected 'mnist' for this experiment -- "
        "edit config.py's DATASET line before running.")
    assert DIFFUSER_ARCH == "residual_dct", (
        f"config.py DIFFUSER_ARCH={DIFFUSER_ARCH!r}, expected 'residual_dct' (this "
        "paper's canonical MNIST 'learned' methodology) -- edit config.py's "
        "DIFFUSER_ARCH line before running.")

    set_seed(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    dataset_class, train_transform, test_transform = get_dataset_and_transforms(DATASET, DATA_DIR)
    train_dataset = dataset_class(DATA_DIR, train=True, download=True, transform=train_transform)
    test_dataset = dataset_class(DATA_DIR, train=False, download=True, transform=test_transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    results = {}
    for M in M_VALUES:
        results[M] = {}
        for mode in MODES:
            print(f"\n=== M={M}, mode={mode} ===")
            set_seed(SEED)
            if mode == "learned":
                pipeline = TrainingPipeline(M, device=DEVICE)
                # Explicit epochs, independent of config.py's PHASE1_EPOCHS (which
                # this project edits per-experiment and is not necessarily 10).
                diffuser = pipeline._learn_diffuser_nonlinear(
                    train_loader, test_loader, epochs=LEARNED_PHASE1_EPOCHS)
                matrix = diffuser.get_matrix().detach().clone()
            else:
                matrix = DiffuserFactory.create(mode, M, D=FLAT_DIM, device=DEVICE)

            classifier, clean_acc = train_phase2_classifier(matrix, train_loader, test_loader)
            print(f"  clean accuracy: {clean_acc:.2%}")

            with torch.no_grad():
                signal_rms = torch.cat(
                    [compute_measurements(matrix, images.to(DEVICE)) for images, _ in test_loader]
                ).pow(2).mean().sqrt().item()

            gaussian_curve = {"clean": clean_acc}
            for snr in GAUSSIAN_SNR_DB:
                acc = eval_gaussian_readout_noise(classifier, matrix, test_loader, snr, signal_rms)
                gaussian_curve[snr] = acc
                print(f"  gaussian readout SNR={snr}dB: acc={acc:.2%}")

            shot_curve = {"clean": clean_acc}
            for level in SHOT_NOISE_LEVELS:
                acc = eval_shot_readout_noise(classifier, matrix, test_loader, level)
                shot_curve[level] = acc
                print(f"  shot readout level={level}: acc={acc:.2%}")

            defect_curve = {"clean": [clean_acc, 0.0]}
            for alpha in MASK_DEFECT_ALPHAS:
                mean_acc, std_acc = eval_mask_defect(classifier, matrix, test_loader, alpha)
                defect_curve[alpha] = [mean_acc, std_acc]
                print(f"  mask defect alpha={alpha}: acc={mean_acc:.2%} +- {std_acc:.2%}")

            results[M][mode] = {
                "clean_acc": clean_acc,
                "gaussian_readout": gaussian_curve,
                "shot_readout": shot_curve,
                "mask_defect": defect_curve,
            }

            with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
                json.dump(results, f, indent=2)

    # Reload from disk so dict keys are strings throughout (M and sweep
    # values alike), matching exactly what a figures-only regen from this
    # same results.json would read.
    with open(os.path.join(OUT_DIR, "results.json")) as f:
        results_reloaded = json.load(f)
    robustness_plots.plot_all(
        {int(M): v for M, v in results_reloaded.items()}, OUT_DIR)


if __name__ == "__main__":
    main()
