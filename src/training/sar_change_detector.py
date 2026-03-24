"""
SAR Satellite Change Detection — Desert-Optimized
Siamese U-Net for detecting changes in Sentinel-1 SAR imagery.
"""

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from loguru import logger
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

try:
    import segmentation_models_pytorch as smp
except ImportError:
    smp = None
    logger.warning("segmentation_models_pytorch not installed. Run: pip install segmentation-models-pytorch")


class SARChangeDataset(Dataset):
    """Dataset for SAR change detection image pairs."""

    def __init__(self, data_dir, image_size=256, augment=False):
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.augment = augment

        # Expected structure:
        # data_dir/
        #   before/  (SAR images at time T1)
        #   after/   (SAR images at time T2)
        #   masks/   (change masks: 0=no change, 1-4=change types)
        self.before_dir = self.data_dir / "before"
        self.after_dir = self.data_dir / "after"
        self.mask_dir = self.data_dir / "masks"

        if self.before_dir.exists():
            self.samples = sorted(self.before_dir.glob("*.png"))
        else:
            self.samples = []
            logger.warning(f"No data found in {self.before_dir}")

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])

        self.mask_transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        name = self.samples[idx].name

        before_img = Image.open(self.before_dir / name).convert("L")
        after_img = Image.open(self.after_dir / name).convert("L")
        mask = Image.open(self.mask_dir / name).convert("L")

        # Augmentation
        if self.augment and random.random() > 0.5:
            before_img = before_img.transpose(Image.FLIP_LEFT_RIGHT)
            after_img = after_img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        before_tensor = self.transform(before_img)
        after_tensor = self.transform(after_img)
        mask_tensor = self.mask_transform(mask).squeeze(0).long()

        # Stack before and after as 2-channel input
        input_tensor = torch.cat([before_tensor, after_tensor], dim=0)

        return input_tensor, mask_tensor


class SiameseUNet(nn.Module):
    """Siamese U-Net for change detection.

    Two U-Net encoders process before/after images separately,
    features are concatenated, and a shared decoder predicts changes.
    """

    def __init__(self, encoder_name="resnet34", num_classes=5):
        super().__init__()

        if smp is None:
            raise ImportError("Install segmentation-models-pytorch: pip install segmentation-models-pytorch")

        # Two separate encoders for before/after
        self.encoder_before = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=1,
            classes=32,  # intermediate features
        )

        self.encoder_after = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=1,
            classes=32,
        )

        # Fusion + classification head
        self.classifier = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, kernel_size=1),
        )

    def forward(self, x):
        # Split 2-channel input into before/after
        before = x[:, 0:1, :, :]
        after = x[:, 1:2, :, :]

        # Encode separately
        feat_before = self.encoder_before(before)
        feat_after = self.encoder_after(after)

        # Concatenate and classify
        fused = torch.cat([feat_before, feat_after], dim=1)
        output = self.classifier(fused)

        return output


class SimpleChangeUNet(nn.Module):
    """Simpler alternative: single U-Net with 2-channel input."""

    def __init__(self, encoder_name="resnet34", num_classes=5):
        super().__init__()

        if smp is None:
            raise ImportError("Install segmentation-models-pytorch")

        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=2,  # before + after stacked
            classes=num_classes,
        )

    def forward(self, x):
        return self.model(x)


class SARChangeTrainer:
    """Training pipeline for SAR change detection."""

    def __init__(self, config_path="configs/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.sar_cfg = self.config["sar_model"]
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

    def setup_model(self, use_siamese=False):
        """Initialize the model."""
        num_classes = self.sar_cfg["output_classes"]
        encoder = self.sar_cfg["encoder"]

        if use_siamese:
            self.model = SiameseUNet(encoder_name=encoder, num_classes=num_classes)
        else:
            self.model = SimpleChangeUNet(encoder_name=encoder, num_classes=num_classes)

        self.model.to(self.device)
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Model params: {total_params:,} total, {trainable:,} trainable")

        return self.model

    def train(self, data_dir, output_dir="models/sar_detector"):
        """Train the change detection model."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        cfg = self.sar_cfg["training"]

        # Datasets
        train_dataset = SARChangeDataset(
            data_dir=Path(data_dir) / "train",
            image_size=cfg["image_size"],
            augment=cfg["augment"],
        )
        val_dataset = SARChangeDataset(
            data_dir=Path(data_dir) / "val",
            image_size=cfg["image_size"],
            augment=False,
        )

        if len(train_dataset) == 0:
            logger.error("No training data found. See data preparation instructions.")
            return None

        train_loader = DataLoader(
            train_dataset, batch_size=cfg["batch_size"], shuffle=True, num_workers=2,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=cfg["batch_size"], shuffle=False, num_workers=2,
        )

        # Loss & optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg["learning_rate"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

        best_val_loss = float("inf")

        for epoch in range(cfg["epochs"]):
            # Train
            self.model.train()
            train_loss = 0
            for batch_idx, (inputs, masks) in enumerate(train_loader):
                inputs, masks = inputs.to(self.device), masks.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, masks)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            scheduler.step()
            avg_train = train_loss / max(len(train_loader), 1)

            # Validate
            self.model.eval()
            val_loss = 0
            with torch.no_grad():
                for inputs, masks in val_loader:
                    inputs, masks = inputs.to(self.device), masks.to(self.device)
                    outputs = self.model(inputs)
                    loss = criterion(outputs, masks)
                    val_loss += loss.item()

            avg_val = val_loss / max(len(val_loader), 1)
            logger.info(f"Epoch {epoch+1}/{cfg['epochs']} — Train: {avg_train:.4f}, Val: {avg_val:.4f}")

            # Save best
            if avg_val < best_val_loss:
                best_val_loss = avg_val
                torch.save(self.model.state_dict(), output_dir / "best_model.pt")
                logger.info(f"  Saved best model (val_loss: {avg_val:.4f})")

        logger.info(f"Training complete. Best val loss: {best_val_loss:.4f}")
        return best_val_loss

    def predict(self, before_image, after_image):
        """Predict change map from two images."""
        self.model.eval()

        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])

        if isinstance(before_image, (str, Path)):
            before_image = Image.open(before_image).convert("L")
        if isinstance(after_image, (str, Path)):
            after_image = Image.open(after_image).convert("L")

        before_tensor = transform(before_image)
        after_tensor = transform(after_image)
        input_tensor = torch.cat([before_tensor, after_tensor], dim=0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(input_tensor)

        pred = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()

        class_names = self.sar_cfg["classes"]
        change_summary = {}
        total_pixels = pred.size
        for cls_id, cls_name in enumerate(class_names):
            count = (pred == cls_id).sum()
            change_summary[cls_name] = round(count / total_pixels * 100, 2)

        return pred, change_summary


def generate_synthetic_sar_data(output_dir="data/satellite/synthetic", num_samples=100):
    """Generate synthetic SAR-like image pairs for testing the pipeline.

    In production, replace with real Sentinel-1 data from Copernicus.
    """
    output_dir = Path(output_dir)
    for split in ["train", "val"]:
        for subdir in ["before", "after", "masks"]:
            (output_dir / split / subdir).mkdir(parents=True, exist_ok=True)

    n_train = int(num_samples * 0.8)
    n_val = num_samples - n_train

    for split, n in [("train", n_train), ("val", n_val)]:
        for i in range(n):
            # Synthetic "before" — random noise simulating SAR
            before = np.random.randint(30, 180, (256, 256), dtype=np.uint8)
            # Add some structure
            cx, cy = random.randint(50, 200), random.randint(50, 200)
            before[cx-20:cx+20, cy-20:cy+20] += 50

            # "After" — same but with changes
            after = before.copy()
            # Simulate new construction (bright patch)
            nx, ny = random.randint(50, 200), random.randint(50, 200)
            size = random.randint(10, 30)
            after[nx-size:nx+size, ny-size:ny+size] = np.clip(
                after[nx-size:nx+size, ny-size:ny+size].astype(int) + 80, 0, 255
            ).astype(np.uint8)

            # Mask — mark the changed region
            mask = np.zeros((256, 256), dtype=np.uint8)
            change_type = random.randint(1, 4)
            mask[nx-size:nx+size, ny-size:ny+size] = change_type

            Image.fromarray(before).save(output_dir / split / "before" / f"{i:04d}.png")
            Image.fromarray(after).save(output_dir / split / "after" / f"{i:04d}.png")
            Image.fromarray(mask).save(output_dir / split / "masks" / f"{i:04d}.png")

    logger.info(f"Generated {num_samples} synthetic SAR pairs at {output_dir}")


if __name__ == "__main__":
    # Generate synthetic data and test pipeline
    generate_synthetic_sar_data()
