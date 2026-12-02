"""Five cardio-acoustic model architectures and ONNX export helpers."""

from pathlib import Path
from typing import Any

import numpy as np
import torch
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class CustomCNN2D(nn.Module):
    """Lightweight 2D CNN operating on (N, 1, n_mels, n_frames) Mel spectrograms."""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class ResNet18Transfer(nn.Module):
    """ResNet-18 transfer-learning backbone adapted for 1-channel Mel spectrograms."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        old_conv = backbone.conv1
        new_conv = nn.Conv2d(
            1,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        if pretrained:
            with torch.no_grad():
                new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        backbone.conv1 = new_conv
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class TransformerCNNHybrid(nn.Module):
    """CNN stem + TransformerEncoder capturing temporal S1/S2 heart-sound structure."""

    def __init__(
        self,
        embed_dim: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(32, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, None)),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=embed_dim * 2,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, 1, F, T) -> (B, C, 1, T') -> (B, T', C)
        feat = self.stem(x).squeeze(2).transpose(1, 2)
        encoded = self.transformer(feat)
        pooled = encoded.mean(dim=1)
        return self.head(pooled)


def build_tabular_models(seed: int = 42) -> dict[str, Any]:
    """Construct Decision Tree and RBF-SVM pipelines for 1D acoustic features."""
    return {
        "decision_tree": DecisionTreeClassifier(
            max_depth=10,
            class_weight="balanced",
            random_state=seed,
        ),
        "svm_rbf": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svc",
                    SVC(
                        kernel="rbf",
                        probability=True,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def build_deep_models(
    use_pretrained: bool = True,
) -> dict[str, nn.Module]:
    """Construct Custom 2D CNN, ResNet-18, and Transformer-CNN Hybrid models."""
    return {
        "custom_cnn": CustomCNN2D(num_classes=2),
        "resnet18_transfer": ResNet18Transfer(num_classes=2, pretrained=use_pretrained),
        "transformer_cnn_hybrid": TransformerCNNHybrid(num_classes=2),
    }


def export_model_to_onnx(
    model_name: str,
    model: Any,
    sample_input: np.ndarray,
    output_path: Path,
) -> None:
    """Export either a scikit-learn estimator or a PyTorch nn.Module to ONNX."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if model_name in {"decision_tree", "svm_rbf"}:
        initial_type = [("input", FloatTensorType([None, sample_input.shape[1]]))]
        onnx_model = convert_sklearn(
            model,
            initial_types=initial_type,
            options={id(model): {"zipmap": False}},
            target_opset=17,
        )
        output_path.write_bytes(onnx_model.SerializeToString())
        return

    model.eval()
    dummy = torch.from_numpy(sample_input[:1].astype(np.float32))
    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
    )
