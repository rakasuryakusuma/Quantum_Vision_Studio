"""
ComfyUI-style Node Graph Execution Engine for Quantum Vision Training & Inference.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, random_split

from .datasets import (
    CLASS_NAMES,
    SEG_CLASS_NAMES,
    CustomFolderDataset,
    SyntheticQuantumVisionDataset,
    detection_collate_fn,
)
from .models import ALL_ARCHS, QuantumDetNet, QuantumSegNet, create_model, decode_grid_predictions


WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = WORKSPACE_ROOT / "checkpoints"
UPLOADS_DIR = WORKSPACE_ROOT / "uploads"
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Node Schema Registry (drives the ComfyUI-style frontend)
# ---------------------------------------------------------------------------
NODE_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    "LoadDataset": {
        "type": "LoadDataset",
        "title": "Load Quantum Dataset",
        "category": "Data",
        "color": "#2563eb",
        "inputs": [],
        "outputs": [
            {"name": "dataset", "type": "DATASET"},
            {"name": "sample_image", "type": "IMAGE"},
        ],
        "params": {
            "source": {"type": "select", "options": ["synthetic_shapes", "custom_folder"], "default": "synthetic_shapes"},
            "task": {"type": "select", "options": ["segmentation", "detection"], "default": "segmentation"},
            "num_samples": {"type": "number", "default": 64, "min": 16, "max": 500, "step": 8},
            "image_size": {"type": "select", "options": ["64", "96", "128"], "default": "64"},
            "binary_seg": {"type": "boolean", "default": False},
            "folder_path": {"type": "text", "default": "./custom_data"},
        },
    },
    "QuantumCircuitConfig": {
        "type": "QuantumCircuitConfig",
        "title": "Quantum Circuit (VQC / QCNN)",
        "category": "Quantum",
        "color": "#7c3aed",
        "inputs": [],
        "outputs": [{"name": "quantum_config", "type": "QUANTUM_CONFIG"}],
        "params": {
            "n_qubits": {"type": "select", "options": ["4", "6", "8"], "default": "4"},
            "n_layers": {"type": "number", "default": 2, "min": 1, "max": 6, "step": 1},
            "ansatz": {"type": "select", "options": ["StronglyEntangling", "QCNN", "HardwareEfficient"], "default": "StronglyEntangling"},
            "encoding": {"type": "select", "options": ["Angle", "IQP"], "default": "Angle"},
            "backend": {"type": "select", "options": ["auto", "pennylane", "torch"], "default": "auto"},
        },
    },
    "BuildQuantumModel": {
        "type": "BuildQuantumModel",
        "title": "Build Hybrid Quantum Model",
        "category": "Model",
        "color": "#0d9488",
        "inputs": [{"name": "quantum_config", "type": "QUANTUM_CONFIG"}],
        "outputs": [{"name": "model", "type": "MODEL"}],
        "params": {
            "task": {"type": "select", "options": ["segmentation", "detection"], "default": "segmentation"},
            "architecture": {"type": "select", "options": ALL_ARCHS, "default": "QuantumUNet"},
            "num_classes": {"type": "number", "default": 4, "min": 2, "max": 20, "step": 1},
            "base_channels": {"type": "select", "options": ["16", "24", "32"], "default": "24"},
        },
    },
    "TrainQuantumModel": {
        "type": "TrainQuantumModel",
        "title": "Train Quantum Model",
        "category": "Training",
        "color": "#d97706",
        "inputs": [
            {"name": "model", "type": "MODEL"},
            {"name": "dataset", "type": "DATASET"},
        ],
        "outputs": [
            {"name": "trained_model", "type": "MODEL"},
            {"name": "preview_image", "type": "IMAGE"},
            {"name": "metrics", "type": "METRICS"},
        ],
        "params": {
            "epochs": {"type": "number", "default": 8, "min": 1, "max": 100, "step": 1},
            "batch_size": {"type": "select", "options": ["4", "8", "16"], "default": "8"},
            "learning_rate": {"type": "float", "default": 0.004, "min": 0.0001, "max": 0.05, "step": 0.0005},
            "checkpoint_name": {"type": "text", "default": "quantum_seg_model.pt"},
        },
    },
    "LoadCheckpoint": {
        "type": "LoadCheckpoint",
        "title": "Load Quantum Checkpoint",
        "category": "Model",
        "color": "#0d9488",
        "inputs": [],
        "outputs": [{"name": "model", "type": "MODEL"}],
        "params": {
            "checkpoint_name": {"type": "checkpoint_select", "default": "quantum_seg_model.pt"},
        },
    },
    "LoadImage": {
        "type": "LoadImage",
        "title": "Load Image",
        "category": "Data",
        "color": "#2563eb",
        "inputs": [],
        "outputs": [{"name": "image", "type": "IMAGE"}],
        "params": {
            "image_source": {"type": "image_upload", "default": "synthetic_sample"},
            "image_size": {"type": "select", "options": ["64", "96", "128"], "default": "64"},
        },
    },
    "QuantumInference": {
        "type": "QuantumInference",
        "title": "Quantum Inference",
        "category": "Inference",
        "color": "#db2777",
        "inputs": [
            {"name": "model", "type": "MODEL"},
            {"name": "image", "type": "IMAGE"},
        ],
        "outputs": [
            {"name": "result_image", "type": "IMAGE"},
            {"name": "metrics", "type": "METRICS"},
        ],
        "params": {
            "conf_threshold": {"type": "float", "default": 0.35, "min": 0.05, "max": 0.95, "step": 0.05},
            "iou_threshold": {"type": "float", "default": 0.45, "min": 0.1, "max": 0.9, "step": 0.05},
            "overlay_alpha": {"type": "float", "default": 0.50, "min": 0.1, "max": 0.9, "step": 0.05},
        },
    },
    "PreviewOutput": {
        "type": "PreviewOutput",
        "title": "Preview & Metrics Output",
        "category": "Output",
        "color": "#16a34a",
        "inputs": [
            {"name": "image", "type": "IMAGE"},
            {"name": "metrics", "type": "METRICS"},
        ],
        "outputs": [],
        "params": {},
    },
}


# ---------------------------------------------------------------------------
# Visualization & Loss Helpers
# ---------------------------------------------------------------------------
def tensor_to_base64_png(img_t: torch.Tensor, scale_to: int = 256) -> str:
    """Convert (3, H, W) float tensor [0,1] to base64 data URI PNG."""
    arr = (img_t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    pil = Image.fromarray(arr, mode="RGB").resize((scale_to, scale_to), Image.NEAREST)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_segmentation_overlay(
    img_t: torch.Tensor, mask_t: torch.Tensor, alpha: float = 0.5, scale_to: int = 256
) -> str:
    """Overlay predicted class mask onto RGB image."""
    palette = np.array(
        [
            [0, 0, 0],        # 0: background
            [235, 87, 87],    # 1: red
            [86, 204, 242],   # 2: cyan
            [111, 207, 151],  # 3: green
            [242, 201, 76],   # 4: yellow
        ],
        dtype=np.float32,
    )
    img_np = img_t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255.0
    mask_np = mask_t.detach().cpu().numpy()
    color_mask = palette[np.clip(mask_np, 0, len(palette) - 1)]

    fg = (mask_np > 0)[..., None]
    blended = np.where(fg, img_np * (1.0 - alpha) + color_mask * alpha, img_np)
    pil = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
    pil = pil.resize((scale_to, scale_to), Image.NEAREST)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_detections(
    img_t: torch.Tensor, detections: List[Dict], scale_to: int = 256
) -> str:
    """Draw bounding boxes and class labels onto an RGB image."""
    arr = (img_t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    pil = Image.fromarray(arr, mode="RGB").resize((scale_to, scale_to), Image.BILINEAR)
    draw = ImageDraw.Draw(pil)

    colors = ["#eb5757", "#56ccf2", "#6fcf97", "#f2c94c"]
    for det in detections:
        x1, y1, x2, y2 = [v * scale_to for v in det["box"]]
        cid = det["class_id"]
        score = det["score"]
        label = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else f"cls_{cid}"
        color = colors[cid % len(colors)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        draw.text((max(2, x1 + 2), max(2, y1 + 2)), f"{label} {score:.2f}", fill=color)

    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def compute_segmentation_loss_and_iou(logits: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Combined CrossEntropy + Soft Dice Loss and mean foreground IoU."""
    ce = F.cross_entropy(logits, targets)
    probs = torch.softmax(logits, dim=1)
    num_classes = logits.shape[1]
    targets_oh = F.one_hot(targets.clamp(0, num_classes - 1), num_classes=num_classes).permute(0, 3, 1, 2).float()

    inter = (probs[:, 1:] * targets_oh[:, 1:]).sum(dim=(0, 2, 3))
    union = (probs[:, 1:] + targets_oh[:, 1:]).sum(dim=(0, 2, 3))
    dice_loss = 1.0 - ((2.0 * inter + 1e-5) / (union + 1e-5)).mean()

    preds = logits.argmax(dim=1)
    ious = []
    for c in range(1, num_classes):
        p_c = preds == c
        t_c = targets == c
        u = (p_c | t_c).sum().item()
        if u > 0:
            ious.append((p_c & t_c).sum().item() / u)
    mean_iou = float(np.mean(ious)) if ious else 0.0
    return ce + 0.5 * dice_loss, mean_iou


def compute_detection_loss(preds: torch.Tensor, targets_list: List[torch.Tensor]) -> Tuple[torch.Tensor, float]:
    """Grid-based YOLO-style loss: objectness BCE + box SmoothL1 + class CrossEntropy."""
    b, gh, gw, _ = preds.shape
    device = preds.device

    obj_target = torch.zeros((b, gh, gw), device=device)
    box_target = torch.zeros((b, gh, gw, 4), device=device)
    cls_target = torch.zeros((b, gh, gw), dtype=torch.long, device=device)

    for i, boxes in enumerate(targets_list):
        for box in boxes:
            cid, cx, cy, bw, bh = box.tolist()
            gx = min(gw - 1, max(0, int(cx * gw)))
            gy = min(gh - 1, max(0, int(cy * gh)))
            obj_target[i, gy, gx] = 1.0
            box_target[i, gy, gx] = torch.tensor([cx * gw - gx, cy * gh - gy, bw, bh], device=device)
            cls_target[i, gy, gx] = int(cid)

    obj_logits = preds[..., 0]
    pos_weight = torch.tensor([4.0], device=device)
    loss_obj = F.binary_cross_entropy_with_logits(obj_logits, obj_target, pos_weight=pos_weight)

    pos_mask = obj_target > 0.5
    if pos_mask.any():
        pred_box = torch.sigmoid(preds[..., 1:5])[pos_mask]
        loss_box = F.smooth_l1_loss(pred_box, box_target[pos_mask])
        loss_cls = F.cross_entropy(preds[..., 5:][pos_mask], cls_target[pos_mask])
        with torch.no_grad():
            obj_acc = ((torch.sigmoid(obj_logits[pos_mask]) > 0.5).float().mean().item())
    else:
        loss_box = torch.tensor(0.0, device=device)
        loss_cls = torch.tensor(0.0, device=device)
        obj_acc = 0.0

    total_loss = loss_obj + 3.0 * loss_box + loss_cls
    return total_loss, float(obj_acc)


# ---------------------------------------------------------------------------
# Graph Executor
# ---------------------------------------------------------------------------
class WorkflowExecutor:
    def __init__(self) -> None:
        self.cancel_requested = False

    def request_cancel(self) -> None:
        self.cancel_requested = True

    @staticmethod
    def topological_sort(nodes: List[Dict], edges: List[Dict]) -> List[Dict]:
        node_map = {n["id"]: n for n in nodes}
        indegree = {n["id"]: 0 for n in nodes}
        adj = defaultdict(list)

        for edge in edges:
            src = edge["from_node"]
            dst = edge["to_node"]
            if src in node_map and dst in node_map:
                adj[src].append(dst)
                indegree[dst] += 1

        queue = deque([nid for nid, deg in indegree.items() if deg == 0])
        ordered = []
        while queue:
            nid = queue.popleft()
            ordered.append(node_map[nid])
            for nxt in adj[nid]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)

        if len(ordered) != len(nodes):
            raise ValueError("Workflow graph contains a cycle! Please remove circular connections.")
        return ordered

    async def execute(
        self,
        graph: Dict[str, Any],
        emit: Callable[[Dict[str, Any]], Awaitable[None]],
    ) -> Dict[str, Any]:
        self.cancel_requested = False
        nodes = graph.get("nodes", [])
        edges = graph.get("edges", [])
        ordered_nodes = self.topological_sort(nodes, edges)

        # Map (to_node, to_input) -> (from_node, from_output)
        input_links: Dict[Tuple[str, str], Tuple[str, str]] = {}
        for e in edges:
            input_links[(e["to_node"], e["to_input"])] = (e["from_node"], e["from_output"])

        outputs_cache: Dict[str, Dict[str, Any]] = {}
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        await emit({"type": "workflow_started", "total_nodes": len(ordered_nodes), "device": str(device)})

        for idx, node in enumerate(ordered_nodes):
            if self.cancel_requested:
                await emit({"type": "workflow_cancelled"})
                return {"status": "cancelled"}

            nid = node["id"]
            ntype = node["type"]
            params = node.get("params", {})

            def get_input(slot_name: str, default=None):
                link = input_links.get((nid, slot_name))
                if not link:
                    return default
                src_id, src_out = link
                return outputs_cache.get(src_id, {}).get(src_out, default)

            await emit({"type": "node_running", "node_id": nid, "node_type": ntype, "step": idx + 1})

            try:
                out = await self._run_node(nid, ntype, params, get_input, device, emit)
                outputs_cache[nid] = out
                await emit({"type": "node_completed", "node_id": nid, "node_type": ntype})
            except Exception as exc:
                await emit({"type": "node_error", "node_id": nid, "error": str(exc)})
                raise

        await emit({"type": "workflow_finished"})
        return {"status": "completed"}

    async def _run_node(
        self,
        nid: str,
        ntype: str,
        params: Dict[str, Any],
        get_input: Callable[[str, Any], Any],
        device: torch.device,
        emit: Callable[[Dict[str, Any]], Awaitable[None]],
    ) -> Dict[str, Any]:
        if ntype == "LoadDataset":
            source = params.get("source", "synthetic_shapes")
            task = params.get("task", "segmentation")
            num_samples = int(params.get("num_samples", 64))
            image_size = int(params.get("image_size", 64))
            binary_seg = bool(params.get("binary_seg", False))
            folder_path = params.get("folder_path", "./custom_data")

            if source == "custom_folder":
                ds = CustomFolderDataset(folder_path, image_size=image_size, task=task, binary_seg=binary_seg)
            else:
                ds = SyntheticQuantumVisionDataset(
                    num_samples=num_samples, image_size=image_size, task=task, binary_seg=binary_seg
                )

            sample_img = ds[0][0]
            preview_b64 = tensor_to_base64_png(sample_img)
            await emit({"type": "node_preview", "node_id": nid, "image": preview_b64, "info": f"{len(ds)} samples ({task})"})
            return {"dataset": {"ds": ds, "task": task, "image_size": image_size}, "sample_image": sample_img}

        if ntype == "QuantumCircuitConfig":
            cfg = {
                "n_qubits": int(params.get("n_qubits", 4)),
                "n_layers": int(params.get("n_layers", 2)),
                "ansatz": params.get("ansatz", "StronglyEntangling"),
                "encoding": params.get("encoding", "Angle"),
                "backend": params.get("backend", "auto"),
            }
            await emit({"type": "node_preview", "node_id": nid, "info": f"{cfg['n_qubits']}q / {cfg['n_layers']}L / {cfg['ansatz']}"})
            return {"quantum_config": cfg}

        if ntype == "BuildQuantumModel":
            qcfg = get_input("quantum_config") or {
                "n_qubits": 4,
                "n_layers": 2,
                "ansatz": "StronglyEntangling",
                "encoding": "Angle",
                "backend": "auto",
            }
            task = params.get("task", "segmentation")
            arch = params.get("architecture", "QuantumUNet" if task == "segmentation" else "QuantumYOLO")
            num_classes = int(params.get("num_classes", 4 if task == "segmentation" else 3))
            base_channels = int(params.get("base_channels", 24))

            model = create_model(
                task=task,
                arch=arch,
                num_classes=num_classes,
                base_channels=base_channels,
                **qcfg,
            ).to(device)

            n_params = sum(p.numel() for p in model.parameters())
            info = f"{arch} ({task}) | {model.active_backend} | {n_params:,} params"
            await emit({"type": "node_preview", "node_id": nid, "info": info})
            return {
                "model": {
                    "net": model,
                    "task": task,
                    "arch": arch,
                    "num_classes": num_classes,
                    "base_channels": base_channels,
                    "quantum_config": qcfg,
                }
            }

        if ntype == "TrainQuantumModel":
            model_bundle = get_input("model")
            ds_bundle = get_input("dataset")
            if model_bundle is None or ds_bundle is None:
                raise ValueError("TrainQuantumModel requires both 'model' and 'dataset' inputs connected.")

            net: nn.Module = model_bundle["net"]
            task = model_bundle["task"]
            ds = ds_bundle["ds"]

            epochs = int(params.get("epochs", 8))
            batch_size = int(params.get("batch_size", 8))
            lr = float(params.get("learning_rate", 0.004))
            ckpt_name = params.get("checkpoint_name", "quantum_model.pth")
            if not (ckpt_name.endswith(".pt") or ckpt_name.endswith(".pth")):
                ckpt_name += ".pth"

            val_len = max(1, int(0.2 * len(ds)))
            train_len = len(ds) - val_len
            train_ds, val_ds = random_split(ds, [train_len, val_len])

            collate = detection_collate_fn if task == "detection" else None
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

            optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
            history = []
            preview_b64 = ""

            for epoch in range(1, epochs + 1):
                if self.cancel_requested:
                    break
                net.train()
                train_loss = 0.0
                train_score = 0.0
                steps = 0

                for imgs, targets in train_loader:
                    imgs = imgs.to(device)
                    optimizer.zero_grad()
                    preds = net(imgs)
                    if task == "segmentation":
                        targets = targets.to(device)
                        loss, score = compute_segmentation_loss_and_iou(preds, targets)
                    else:
                        loss, score = compute_detection_loss(preds, targets)
                    loss.backward()
                    optimizer.step()

                    train_loss += loss.item()
                    train_score += score
                    steps += 1

                train_loss /= max(1, steps)
                train_score /= max(1, steps)

                # Validation
                net.eval()
                val_loss = 0.0
                val_score = 0.0
                v_steps = 0
                sample_img, sample_pred = None, None
                with torch.no_grad():
                    for imgs, targets in val_loader:
                        imgs = imgs.to(device)
                        preds = net(imgs)
                        if task == "segmentation":
                            targets = targets.to(device)
                            loss, score = compute_segmentation_loss_and_iou(preds, targets)
                        else:
                            loss, score = compute_detection_loss(preds, targets)
                        val_loss += loss.item()
                        val_score += score
                        v_steps += 1
                        if sample_img is None:
                            sample_img = imgs[0]
                            sample_pred = preds[0:1]

                val_loss /= max(1, v_steps)
                val_score /= max(1, v_steps)

                if sample_img is not None:
                    if task == "segmentation":
                        mask_pred = sample_pred[0].argmax(dim=0)
                        preview_b64 = render_segmentation_overlay(sample_img, mask_pred)
                    else:
                        dets = QuantumDetNet.decode_predictions(sample_pred, conf_thresh=0.3)[0]
                        preview_b64 = render_detections(sample_img, dets)

                metric_name = "mIoU" if task == "segmentation" else "ObjAcc"
                point = {
                    "epoch": epoch,
                    "epochs": epochs,
                    "train_loss": round(train_loss, 4),
                    "val_loss": round(val_loss, 4),
                    "val_score": round(val_score, 4),
                    "metric_name": metric_name,
                }
                history.append(point)
                await emit(
                    {
                        "type": "training_progress",
                        "node_id": nid,
                        "progress": point,
                        "preview_image": preview_b64,
                    }
                )
                # Yield control to event loop for WebSocket flush
                await asyncio_sleep_zero()

            # Save checkpoint
            ckpt_path = CHECKPOINTS_DIR / ckpt_name
            torch.save(
                {
                    "state_dict": net.state_dict(),
                    "task": task,
                    "arch": model_bundle.get("arch", "QuantumUNet" if task == "segmentation" else "QuantumYOLO"),
                    "num_classes": model_bundle["num_classes"],
                    "base_channels": model_bundle["base_channels"],
                    "quantum_config": model_bundle["quantum_config"],
                    "history": history,
                },
                ckpt_path,
            )

            return {
                "trained_model": model_bundle,
                "preview_image": preview_b64,
                "metrics": {"task": task, "history": history, "checkpoint": ckpt_name},
            }

        if ntype == "LoadCheckpoint":
            ckpt_name = params.get("checkpoint_name", "quantum_seg_model.pt")
            ckpt_path = CHECKPOINTS_DIR / ckpt_name
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint '{ckpt_name}' not found in {CHECKPOINTS_DIR}. Train or pretrain a model first!")
            data = torch.load(ckpt_path, map_location=device, weights_only=False)
            task = data["task"]
            arch = data.get("arch", "QuantumUNet" if task == "segmentation" else "QuantumYOLO")
            qcfg = data["quantum_config"]
            net = create_model(
                task=task,
                arch=arch,
                num_classes=data["num_classes"],
                base_channels=data["base_channels"],
                **qcfg,
            ).to(device)
            net.load_state_dict(data["state_dict"])
            net.eval()
            await emit({"type": "node_preview", "node_id": nid, "info": f"Loaded {ckpt_name} ({arch})"})
            return {
                "model": {
                    "net": net,
                    "task": task,
                    "arch": arch,
                    "num_classes": data["num_classes"],
                    "base_channels": data["base_channels"],
                    "quantum_config": qcfg,
                }
            }

        if ntype == "LoadImage":
            src = params.get("image_source", "synthetic_sample")
            image_size = int(params.get("image_size", 64))

            if src == "synthetic_sample" or not (UPLOADS_DIR / src).exists():
                ds = SyntheticQuantumVisionDataset(num_samples=1, image_size=image_size, seed=int(time.time()) % 10000)
                img_t = ds[0][0]
            else:
                pil = Image.open(UPLOADS_DIR / src).convert("RGB").resize((image_size, image_size), Image.BILINEAR)
                img_t = torch.from_numpy(np.array(pil, dtype=np.float32) / 255.0).permute(2, 0, 1)

            preview_b64 = tensor_to_base64_png(img_t)
            await emit({"type": "node_preview", "node_id": nid, "image": preview_b64})
            return {"image": img_t}

        if ntype == "QuantumInference":
            model_bundle = get_input("model")
            img_t = get_input("image")
            if model_bundle is None or img_t is None:
                raise ValueError("QuantumInference requires both 'model' and 'image' inputs connected.")

            net = model_bundle["net"]
            task = model_bundle["task"]
            net.eval()

            conf_th = float(params.get("conf_threshold", 0.35))
            iou_th = float(params.get("iou_threshold", 0.45))
            alpha = float(params.get("overlay_alpha", 0.5))

            t0 = time.perf_counter()
            with torch.no_grad():
                inp = img_t.unsqueeze(0).to(device)
                preds = net(inp)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if task == "segmentation":
                mask_pred = preds[0].argmax(dim=0)
                result_b64 = render_segmentation_overlay(img_t, mask_pred, alpha=alpha)
                unique_classes = mask_pred.unique().cpu().tolist()
                metrics = {
                    "task": "segmentation",
                    "inference_ms": round(elapsed_ms, 2),
                    "detected_classes": [SEG_CLASS_NAMES[c] if c < len(SEG_CLASS_NAMES) else str(c) for c in unique_classes if c > 0],
                }
            else:
                dets = QuantumDetNet.decode_predictions(preds, conf_thresh=conf_th, iou_thresh=iou_th)[0]
                result_b64 = render_detections(img_t, dets)
                metrics = {
                    "task": "detection",
                    "inference_ms": round(elapsed_ms, 2),
                    "num_detections": len(dets),
                    "detections": dets,
                }

            await emit({"type": "node_preview", "node_id": nid, "image": result_b64, "info": f"{elapsed_ms:.1f} ms"})
            return {"result_image": result_b64, "metrics": metrics}

        if ntype == "PreviewOutput":
            img = get_input("image")
            metrics = get_input("metrics")
            if isinstance(img, torch.Tensor):
                img_b64 = tensor_to_base64_png(img)
            else:
                img_b64 = img
            await emit({"type": "final_output", "node_id": nid, "image": img_b64, "metrics": metrics})
            return {}

        raise ValueError(f"Unknown node type: {ntype}")


async def asyncio_sleep_zero():
    import asyncio

    await asyncio.sleep(0)
