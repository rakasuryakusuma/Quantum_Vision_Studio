"""
Hybrid Quantum-Classical Models for Image Segmentation and Object Detection.

Available Segmentation Architectures:
  - QuantumUNet: Classic U-Net with Quantum Spatial Bottleneck
  - QuantumResUNet: Residual U-Net with skip residual blocks + Quantum Spatial Bottleneck
  - QuantumDeepLabLite: Multi-scale dilated ASPP encoder + Quantum Spatial Bottleneck

Available Object Detection Architectures:
  - QuantumYOLO: Single-stage stride-8 grid detector with Quantum Neck
  - QuantumFPNDet: Feature Pyramid Network (multi-scale fusion) detector with Quantum Neck
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quantum_layers import AnsatzType, EncodingType, build_quantum_layer


SEGMENTATION_ARCHS = ["QuantumUNet", "QuantumResUNet", "QuantumDeepLabLite"]
DETECTION_ARCHS = ["QuantumYOLO", "QuantumFPNDet"]
ALL_ARCHS = SEGMENTATION_ARCHS + DETECTION_ARCHS


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResConvBlock(nn.Module):
    """Residual convolutional block for deeper hybrid quantum-classical U-Nets."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm2d(out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.conv(x) + self.shortcut(x))


class QuantumSpatialBottleneck(nn.Module):
    """
    Applies a Variational Quantum Circuit (VQC) across spatial tokens of a 2D feature map,
    with a residual classical skip connection for stable gradient flow.
    """

    def __init__(
        self,
        channels: int,
        n_qubits: int = 4,
        n_layers: int = 2,
        ansatz: AnsatzType = "StronglyEntangling",
        encoding: EncodingType = "Angle",
        backend: str = "auto",
        max_tokens: int = 64,
    ) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        self.max_tokens = max_tokens
        self.to_qubits = nn.Conv2d(channels, n_qubits, kernel_size=1)
        self.quantum_layer, self.active_backend = build_quantum_layer(
            n_qubits=n_qubits,
            n_layers=n_layers,
            ansatz=ansatz,
            encoding=encoding,
            backend=backend,
        )
        self.from_qubits = nn.Sequential(
            nn.Conv2d(n_qubits, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        if h * w > self.max_tokens:
            side = int(math.sqrt(self.max_tokens))
            q_in_map = F.adaptive_avg_pool2d(x, (side, side))
            qh, qw = side, side
        else:
            q_in_map = x
            qh, qw = h, w

        angles = math.pi * torch.tanh(self.to_qubits(q_in_map))
        tokens = angles.permute(0, 2, 3, 1).reshape(-1, self.n_qubits)

        q_out = self.quantum_layer(tokens)
        q_map = q_out.reshape(b, qh, qw, self.n_qubits).permute(0, 3, 1, 2).contiguous()

        if (qh, qw) != (h, w):
            q_map = F.interpolate(q_map, size=(h, w), mode="bilinear", align_corners=False)

        return x + self.from_qubits(q_map)


# ---------------------------------------------------------------------------
# Segmentation Models
# ---------------------------------------------------------------------------
class QuantumSegNet(nn.Module):
    """Hybrid Quantum-Classical U-Net (QuantumUNet) for Image Segmentation."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        base_channels: int = 24,
        n_qubits: int = 4,
        n_layers: int = 2,
        ansatz: AnsatzType = "StronglyEntangling",
        encoding: EncodingType = "Angle",
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes

        self.enc1 = ConvBlock(in_channels, base_channels)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)

        self.quantum_bottleneck = QuantumSpatialBottleneck(
            channels=base_channels * 4,
            n_qubits=n_qubits,
            n_layers=n_layers,
            ansatz=ansatz,
            encoding=encoding,
            backend=backend,
        )
        self.active_backend = self.quantum_bottleneck.active_backend

        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_channels * 2, base_channels)
        self.head = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))

        b = self.quantum_bottleneck(e3)

        d2 = self.up2(b)
        if d2.shape[-2:] != e2.shape[-2:]:
            d2 = F.interpolate(d2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.head(d1)


class QuantumResUNet(nn.Module):
    """Hybrid Quantum-Classical Residual U-Net with residual encoder/decoder blocks."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        base_channels: int = 24,
        n_qubits: int = 4,
        n_layers: int = 2,
        ansatz: AnsatzType = "StronglyEntangling",
        encoding: EncodingType = "Angle",
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes

        self.enc1 = ResConvBlock(in_channels, base_channels)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ResConvBlock(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ResConvBlock(base_channels * 2, base_channels * 4)

        self.quantum_bottleneck = QuantumSpatialBottleneck(
            channels=base_channels * 4,
            n_qubits=n_qubits,
            n_layers=n_layers,
            ansatz=ansatz,
            encoding=encoding,
            backend=backend,
        )
        self.active_backend = self.quantum_bottleneck.active_backend

        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = ResConvBlock(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = ResConvBlock(base_channels * 2, base_channels)
        self.head = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))

        b = self.quantum_bottleneck(e3)

        d2 = self.up2(b)
        if d2.shape[-2:] != e2.shape[-2:]:
            d2 = F.interpolate(d2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.head(d1)


class QuantumDeepLabLite(nn.Module):
    """Hybrid Quantum-Classical Multi-Scale Dilated (ASPP-Lite) Segmentation Network."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        base_channels: int = 24,
        n_qubits: int = 4,
        n_layers: int = 2,
        ansatz: AnsatzType = "StronglyEntangling",
        encoding: EncodingType = "Angle",
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        c = base_channels

        self.stem = nn.Sequential(
            ConvBlock(in_channels, c),
            nn.MaxPool2d(2),
            ConvBlock(c, c * 2),
            nn.MaxPool2d(2),
        )

        # Lightweight ASPP branches
        self.b1 = nn.Conv2d(c * 2, c, kernel_size=1, bias=False)
        self.b2 = nn.Conv2d(c * 2, c, kernel_size=3, padding=2, dilation=2, bias=False)
        self.b3 = nn.Conv2d(c * 2, c, kernel_size=3, padding=4, dilation=4, bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(c * 3, c * 3, kernel_size=1, bias=False),
            nn.BatchNorm2d(c * 3),
            nn.SiLU(inplace=True),
        )

        self.quantum_bottleneck = QuantumSpatialBottleneck(
            channels=c * 3,
            n_qubits=n_qubits,
            n_layers=n_layers,
            ansatz=ansatz,
            encoding=encoding,
            backend=backend,
        )
        self.active_backend = self.quantum_bottleneck.active_backend

        self.decoder = nn.Sequential(
            ConvBlock(c * 3, c * 2),
            nn.Conv2d(c * 2, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        feat = self.stem(x)
        aspp = self.fuse(torch.cat([self.b1(feat), self.b2(feat), self.b3(feat)], dim=1))
        q_feat = self.quantum_bottleneck(aspp)
        logits = self.decoder(q_feat)
        return F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# Object Detection Models
# ---------------------------------------------------------------------------
class QuantumDetNet(nn.Module):
    """
    Hybrid Quantum-Classical Single-Stage Grid Object Detector (QuantumYOLO).
    Downsamples input by 8x (e.g. 64x64 -> 8x8 grid).
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 3,
        base_channels: int = 24,
        n_qubits: int = 4,
        n_layers: int = 2,
        ansatz: AnsatzType = "QCNN",
        encoding: EncodingType = "Angle",
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes

        self.backbone = nn.Sequential(
            ConvBlock(in_channels, base_channels),
            nn.MaxPool2d(2),
            ConvBlock(base_channels, base_channels * 2),
            nn.MaxPool2d(2),
            ConvBlock(base_channels * 2, base_channels * 4),
            nn.MaxPool2d(2),
            ConvBlock(base_channels * 4, base_channels * 4),
        )

        self.quantum_neck = QuantumSpatialBottleneck(
            channels=base_channels * 4,
            n_qubits=n_qubits,
            n_layers=n_layers,
            ansatz=ansatz,
            encoding=encoding,
            backend=backend,
        )
        self.active_backend = self.quantum_neck.active_backend

        self.head = nn.Sequential(
            ConvBlock(base_channels * 4, base_channels * 2),
            nn.Conv2d(base_channels * 2, 5 + num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        q_feat = self.quantum_neck(feat)
        raw = self.head(q_feat)
        return raw.permute(0, 2, 3, 1).contiguous()

    @staticmethod
    def decode_predictions(
        preds: torch.Tensor,
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.45,
    ) -> List[List[Dict]]:
        return decode_grid_predictions(preds, conf_thresh=conf_thresh, iou_thresh=iou_thresh)


class QuantumFPNDet(nn.Module):
    """
    Hybrid Quantum-Classical Feature Pyramid Network Detector.
    Fuses /4 and /8 multi-scale features through a Quantum Neck for better small & large object detection.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 3,
        base_channels: int = 24,
        n_qubits: int = 4,
        n_layers: int = 2,
        ansatz: AnsatzType = "QCNN",
        encoding: EncodingType = "Angle",
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        c = base_channels

        self.stage1 = nn.Sequential(ConvBlock(in_channels, c), nn.MaxPool2d(2))  # /2
        self.stage2 = nn.Sequential(ResConvBlock(c, c * 2), nn.MaxPool2d(2))     # /4
        self.stage3 = nn.Sequential(ResConvBlock(c * 2, c * 4), nn.MaxPool2d(2)) # /8

        self.lat2 = nn.Conv2d(c * 2, c * 4, kernel_size=1, bias=False)
        self.quantum_neck = QuantumSpatialBottleneck(
            channels=c * 4,
            n_qubits=n_qubits,
            n_layers=n_layers,
            ansatz=ansatz,
            encoding=encoding,
            backend=backend,
        )
        self.active_backend = self.quantum_neck.active_backend

        self.head = nn.Sequential(
            ResConvBlock(c * 4, c * 2),
            nn.Conv2d(c * 2, 5 + num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f2_down = F.adaptive_avg_pool2d(self.lat2(f2), f3.shape[-2:])
        fused = f3 + f2_down
        q_feat = self.quantum_neck(fused)
        raw = self.head(q_feat)
        return raw.permute(0, 2, 3, 1).contiguous()

    @staticmethod
    def decode_predictions(
        preds: torch.Tensor,
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.45,
    ) -> List[List[Dict]]:
        return decode_grid_predictions(preds, conf_thresh=conf_thresh, iou_thresh=iou_thresh)


# ---------------------------------------------------------------------------
# Factory & Post-Processing
# ---------------------------------------------------------------------------
def create_model(
    task: str,
    arch: str | None = None,
    num_classes: int = 4,
    base_channels: int = 24,
    **quantum_kwargs,
) -> nn.Module:
    """Unified factory for all Hybrid Quantum Segmentation & Detection architectures."""
    if task == "segmentation":
        arch = arch or "QuantumUNet"
        if arch == "QuantumResUNet":
            return QuantumResUNet(num_classes=num_classes, base_channels=base_channels, **quantum_kwargs)
        if arch == "QuantumDeepLabLite":
            return QuantumDeepLabLite(num_classes=num_classes, base_channels=base_channels, **quantum_kwargs)
        return QuantumSegNet(num_classes=num_classes, base_channels=base_channels, **quantum_kwargs)

    arch = arch or "QuantumYOLO"
    if arch == "QuantumFPNDet":
        return QuantumFPNDet(num_classes=num_classes, base_channels=base_channels, **quantum_kwargs)
    return QuantumDetNet(num_classes=num_classes, base_channels=base_channels, **quantum_kwargs)


def decode_grid_predictions(
    preds: torch.Tensor,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.45,
) -> List[List[Dict]]:
    """Decode (B, Gh, Gw, 5 + C) grid predictions into normalized [x1, y1, x2, y2] boxes with NMS."""
    b, gh, gw, _ = preds.shape
    device = preds.device

    gy, gx = torch.meshgrid(
        torch.arange(gh, device=device, dtype=torch.float32),
        torch.arange(gw, device=device, dtype=torch.float32),
        indexing="ij",
    )

    obj_prob = torch.sigmoid(preds[..., 0])
    cx = (gx.unsqueeze(0) + torch.sigmoid(preds[..., 1])) / gw
    cy = (gy.unsqueeze(0) + torch.sigmoid(preds[..., 2])) / gh
    w = torch.sigmoid(preds[..., 3])
    h = torch.sigmoid(preds[..., 4])
    cls_probs = torch.softmax(preds[..., 5:], dim=-1)
    cls_conf, cls_ids = cls_probs.max(dim=-1)

    scores = obj_prob * cls_conf
    x1 = (cx - w / 2.0).clamp(0.0, 1.0)
    y1 = (cy - h / 2.0).clamp(0.0, 1.0)
    x2 = (cx + w / 2.0).clamp(0.0, 1.0)
    y2 = (cy + h / 2.0).clamp(0.0, 1.0)

    results: List[List[Dict]] = []
    for i in range(b):
        mask = scores[i] >= conf_thresh
        if not mask.any():
            results.append([])
            continue
        boxes_i = torch.stack([x1[i][mask], y1[i][mask], x2[i][mask], y2[i][mask]], dim=-1)
        scores_i = scores[i][mask]
        cls_i = cls_ids[i][mask]

        keep = _nms(boxes_i, scores_i, iou_thresh)
        dets = []
        for idx in keep.tolist():
            dets.append(
                {
                    "box": [float(v) for v in boxes_i[idx].tolist()],
                    "score": float(scores_i[idx].item()),
                    "class_id": int(cls_i[idx].item()),
                }
            )
        results.append(dets)
    return results


def _nms(boxes: torch.Tensor, scores: torch.Tensor, iou_thresh: float) -> torch.Tensor:
    """Pure-PyTorch Non-Maximum Suppression."""
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    order = scores.argsort(descending=True)

    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i.item())
        if order.numel() == 1:
            break
        rest = order[1:]
        xx1 = torch.maximum(x1[i], x1[rest])
        yy1 = torch.maximum(y1[i], y1[rest])
        xx2 = torch.minimum(x2[i], x2[rest])
        yy2 = torch.minimum(y2[i], y2[rest])

        inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
        union = areas[i] + areas[rest] - inter + 1e-6
        iou = inter / union
        order = rest[iou <= iou_thresh]

    return torch.tensor(keep, dtype=torch.long, device=boxes.device)
