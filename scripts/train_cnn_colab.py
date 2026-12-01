"""Skrip Training CNN (MobileNetV2) + Evaluasi Efek Filter pada Dataset Chest X-Ray.

Dirancang agar mudah dijalankan di Google Colab (GPU T4) maupun lokal.
Dataset yang direkomendasikan:
  Chest X-Ray Images (Pneumonia) — Paul Mooney (Kaggle).
  Verifikasi ketentuan lisensi, akses, patient leakage dan persyaratan atribusi
  pada halaman resmi SEBELUM digunakan; jangan menganggap otomatis CC BY 4.0.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.filters import apply_bilateral_filter, apply_clahe, apply_median_filter
from src.noise import apply_noise

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


class GrayXRayDataset(Dataset):
    """Dataset citra X-Ray grayscale dengan opsi injeksi derau dan filter klasik."""

    def __init__(
        self,
        split_dir: Path,
        transform=None,
        noise_type: str = "none",
        noise_level: float = 0.0,
        filter_mode: str = "none",
        seed: int = 42,
        max_per_class: int | None = None,
    ):
        self.samples: list[tuple[Path, int]] = []
        for idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = split_dir / cls_name
            if not cls_dir.exists():
                continue
            files = sorted(
                p for p in cls_dir.iterdir()
                if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
            )
            if max_per_class:
                files = files[:max_per_class]
            self.samples.extend((p, idx) for p in files)

        self.transform = transform
        self.noise_type = noise_type
        self.noise_level = noise_level
        self.filter_mode = filter_mode
        self.seed = seed

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Gagal membaca citra: {path}")

        if self.noise_type != "none":
            img = apply_noise(img, noise_type=self.noise_type, intensity=self.noise_level, seed=self.seed + idx)

        if self.filter_mode == "median":
            img, _ = apply_median_filter(img, ksize=5)
        elif self.filter_mode == "bilateral":
            img, _ = apply_bilateral_filter(img, diameter=9, sigma_color=75.0, sigma_space=75.0)
        elif self.filter_mode == "clahe":
            img, _ = apply_clahe(img, clip_limit=2.0, tile_grid_size=8)

        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if self.transform:
            tensor = self.transform(rgb)
        else:
            tensor = transforms.ToTensor()(rgb)
        return tensor, label


def build_model(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.25),
        nn.Linear(in_features, num_classes),
    )
    return model


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: str) -> dict:
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        y_pred.extend(preds.tolist())
        y_true.extend(y.numpy().tolist())

    return {
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "F1-Score": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "cm": confusion_matrix(y_true, y_pred, labels=[0, 1]),
    }


def train_and_evaluate(
    data_dir: Path,
    epochs: int = 6,
    batch_size: int = 32,
    lr: float = 3e-4,
    max_test_per_class: int | None = 150,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Perangkat training: {device.upper()}")

    train_tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=7),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    eval_tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    train_ds = GrayXRayDataset(data_dir / "train", transform=train_tf)
    if len(train_ds) == 0:
        raise RuntimeError(f"Tidak ditemukan citra training di {data_dir / 'train'}")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)

    model = build_model(num_classes=2, pretrained=True).to(device)
    labels = [lbl for _, lbl in train_ds.samples]
    n_norm = max(labels.count(0), 1)
    n_pneu = max(labels.count(1), 1)
    class_weights = torch.tensor([len(labels) / (2.0 * n_norm), len(labels) / (2.0 * n_pneu)], device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
        print(f"Epoch {epoch}/{epochs} - Loss: {total_loss / len(train_ds):.4f}")

    model_dir = ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_out = model_dir / "xray_mobilenetv2.pt"
    torch.save({"state_dict": model.state_dict(), "class_names": CLASS_NAMES}, model_out)
    print(f"Model tersimpan di: {model_out}")

    test_dir = data_dir / "test"
    scenarios = [
        ("Citra Asli (Tanpa Derau)", "none", 0.0, "none"),
        ("Gaussian (sigma=20) - Berderau", "gaussian", 20.0, "none"),
        ("Gaussian (sigma=20) - Median", "gaussian", 20.0, "median"),
        ("Gaussian (sigma=20) - Bilateral", "gaussian", 20.0, "bilateral"),
        ("Gaussian (sigma=20) - CLAHE", "gaussian", 20.0, "clahe"),
        ("Salt-and-Pepper (5%) - Berderau", "salt_pepper", 0.05, "none"),
        ("Salt-and-Pepper (5%) - Median", "salt_pepper", 0.05, "median"),
        ("Salt-and-Pepper (5%) - Bilateral", "salt_pepper", 0.05, "bilateral"),
        ("Salt-and-Pepper (5%) - CLAHE", "salt_pepper", 0.05, "clahe"),
    ]

    rows = []
    cms = {}
    for label_name, n_type, n_lvl, f_mode in scenarios:
        ds = GrayXRayDataset(
            test_dir, transform=eval_tf, noise_type=n_type,
            noise_level=n_lvl, filter_mode=f_mode, max_per_class=max_test_per_class,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
        res = evaluate_loader(model, loader, device)
        cms[label_name] = res.pop("cm")
        rows.append({"Kondisi Uji": label_name, **res})
        print(f"{label_name:38s} | Acc={res['Accuracy']:.4f} | F1={res['F1-Score']:.4f}")

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_eval = pd.DataFrame(rows)
    df_eval.to_csv(out_dir / "ai_evaluation_summary.csv", index=False)

    key_plots = [
        "Citra Asli (Tanpa Derau)",
        "Salt-and-Pepper (5%) - Berderau",
        "Salt-and-Pepper (5%) - Median",
        "Gaussian (sigma=20) - Bilateral",
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), dpi=150)
    for ax, title in zip(axes, key_plots):
        cm = cms[title]
        ax.imshow(cm, cmap="Blues")
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_xticks([0, 1], CLASS_NAMES, fontsize=8)
        ax.set_yticks([0, 1], CLASS_NAMES, fontsize=8)
        ax.set_xlabel("Prediksi", fontsize=8)
        ax.set_ylabel("Aktual", fontsize=8)
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "ai_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Ringkasan evaluasi AI tersimpan di: {out_dir / 'ai_evaluation_summary.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MobileNetV2 untuk XRay Clarity Lab")
    parser.add_argument("--data-dir", type=Path, required=True, help="Path folder chest_xray (berisi train/ & test/)")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    train_and_evaluate(args.data_dir, epochs=args.epochs, batch_size=args.batch_size)
