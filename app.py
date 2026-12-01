"""
QuantumVision ComfyUI-Style Studio — FastAPI Backend & WebSocket Server.
Run with: python app.py
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict

import torch
import uvicorn
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from quantum_vision.engine import (
    CHECKPOINTS_DIR,
    NODE_DEFINITIONS,
    UPLOADS_DIR,
    WorkflowExecutor,
)
from quantum_vision.quantum_layers import PENNYLANE_AVAILABLE


BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(title="QuantumVision ComfyStudio", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

executor = WorkflowExecutor()


WORKFLOW_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "seg_train": {
        "name": "Quantum Image Segmentation - Train & Eval",
        "nodes": [
            {
                "id": "n1",
                "type": "LoadDataset",
                "x": 60,
                "y": 70,
                "params": {
                    "source": "synthetic_shapes",
                    "task": "segmentation",
                    "num_samples": 64,
                    "image_size": "64",
                    "binary_seg": False,
                    "folder_path": "./custom_data",
                },
            },
            {
                "id": "n2",
                "type": "QuantumCircuitConfig",
                "x": 60,
                "y": 380,
                "params": {
                    "n_qubits": "4",
                    "n_layers": 2,
                    "ansatz": "StronglyEntangling",
                    "encoding": "Angle",
                    "backend": "auto",
                },
            },
            {
                "id": "n3",
                "type": "BuildQuantumModel",
                "x": 400,
                "y": 340,
                "params": {
                    "task": "segmentation",
                    "architecture": "QuantumUNet",
                    "num_classes": 4,
                    "base_channels": "24",
                },
            },
            {
                "id": "n4",
                "type": "TrainQuantumModel",
                "x": 740,
                "y": 140,
                "params": {
                    "epochs": 8,
                    "batch_size": "8",
                    "learning_rate": 0.004,
                    "checkpoint_name": "quantum_seg_model.pt",
                },
            },
            {
                "id": "n5",
                "type": "PreviewOutput",
                "x": 1100,
                "y": 160,
                "params": {},
            },
        ],
        "edges": [
            {"id": "e1", "from_node": "n2", "from_output": "quantum_config", "to_node": "n3", "to_input": "quantum_config"},
            {"id": "e2", "from_node": "n3", "from_output": "model", "to_node": "n4", "to_input": "model"},
            {"id": "e3", "from_node": "n1", "from_output": "dataset", "to_node": "n4", "to_input": "dataset"},
            {"id": "e4", "from_node": "n4", "from_output": "preview_image", "to_node": "n5", "to_input": "image"},
            {"id": "e5", "from_node": "n4", "from_output": "metrics", "to_node": "n5", "to_input": "metrics"},
        ],
    },
    "det_train": {
        "name": "Quantum Object Detection - Train & Eval",
        "nodes": [
            {
                "id": "n1",
                "type": "LoadDataset",
                "x": 60,
                "y": 70,
                "params": {
                    "source": "synthetic_shapes",
                    "task": "detection",
                    "num_samples": 64,
                    "image_size": "64",
                    "binary_seg": False,
                    "folder_path": "./custom_data",
                },
            },
            {
                "id": "n2",
                "type": "QuantumCircuitConfig",
                "x": 60,
                "y": 380,
                "params": {
                    "n_qubits": "4",
                    "n_layers": 2,
                    "ansatz": "QCNN",
                    "encoding": "Angle",
                    "backend": "auto",
                },
            },
            {
                "id": "n3",
                "type": "BuildQuantumModel",
                "x": 400,
                "y": 340,
                "params": {
                    "task": "detection",
                    "architecture": "QuantumYOLO",
                    "num_classes": 3,
                    "base_channels": "24",
                },
            },
            {
                "id": "n4",
                "type": "TrainQuantumModel",
                "x": 740,
                "y": 140,
                "params": {
                    "epochs": 10,
                    "batch_size": "8",
                    "learning_rate": 0.004,
                    "checkpoint_name": "quantum_det_model.pt",
                },
            },
            {
                "id": "n5",
                "type": "PreviewOutput",
                "x": 1100,
                "y": 160,
                "params": {},
            },
        ],
        "edges": [
            {"id": "e1", "from_node": "n2", "from_output": "quantum_config", "to_node": "n3", "to_input": "quantum_config"},
            {"id": "e2", "from_node": "n3", "from_output": "model", "to_node": "n4", "to_input": "model"},
            {"id": "e3", "from_node": "n1", "from_output": "dataset", "to_node": "n4", "to_input": "dataset"},
            {"id": "e4", "from_node": "n4", "from_output": "preview_image", "to_node": "n5", "to_input": "image"},
            {"id": "e5", "from_node": "n4", "from_output": "metrics", "to_node": "n5", "to_input": "metrics"},
        ],
    },
    "seg_infer": {
        "name": "Quantum Segmentation — Inference",
        "nodes": [
            {
                "id": "n1",
                "type": "LoadCheckpoint",
                "x": 80,
                "y": 100,
                "params": {"checkpoint_name": "quantum_seg_model.pt"},
            },
            {
                "id": "n2",
                "type": "LoadImage",
                "x": 80,
                "y": 300,
                "params": {"image_source": "synthetic_sample", "image_size": "64"},
            },
            {
                "id": "n3",
                "type": "QuantumInference",
                "x": 450,
                "y": 180,
                "params": {"conf_threshold": 0.35, "iou_threshold": 0.45, "overlay_alpha": 0.55},
            },
            {
                "id": "n4",
                "type": "PreviewOutput",
                "x": 820,
                "y": 180,
                "params": {},
            },
        ],
        "edges": [
            {"id": "e1", "from_node": "n1", "from_output": "model", "to_node": "n3", "to_input": "model"},
            {"id": "e2", "from_node": "n2", "from_output": "image", "to_node": "n3", "to_input": "image"},
            {"id": "e3", "from_node": "n3", "from_output": "result_image", "to_node": "n4", "to_input": "image"},
            {"id": "e4", "from_node": "n3", "from_output": "metrics", "to_node": "n4", "to_input": "metrics"},
        ],
    },
    "det_infer": {
        "name": "Quantum Object Detection — Inference",
        "nodes": [
            {
                "id": "n1",
                "type": "LoadCheckpoint",
                "x": 80,
                "y": 100,
                "params": {"checkpoint_name": "quantum_det_model.pt"},
            },
            {
                "id": "n2",
                "type": "LoadImage",
                "x": 80,
                "y": 300,
                "params": {"image_source": "synthetic_sample", "image_size": "64"},
            },
            {
                "id": "n3",
                "type": "QuantumInference",
                "x": 450,
                "y": 180,
                "params": {"conf_threshold": 0.30, "iou_threshold": 0.45, "overlay_alpha": 0.50},
            },
            {
                "id": "n4",
                "type": "PreviewOutput",
                "x": 820,
                "y": 180,
                "params": {},
            },
        ],
        "edges": [
            {"id": "e1", "from_node": "n1", "from_output": "model", "to_node": "n3", "to_input": "model"},
            {"id": "e2", "from_node": "n2", "from_output": "image", "to_node": "n3", "to_input": "image"},
            {"id": "e3", "from_node": "n3", "from_output": "result_image", "to_node": "n4", "to_input": "image"},
            {"id": "e4", "from_node": "n3", "from_output": "metrics", "to_node": "n4", "to_input": "metrics"},
        ],
    },
    "finetune_pretrained": {
        "name": "Fine-Tune Pretrained Hybrid Quantum Model",
        "nodes": [
            {
                "id": "n1",
                "type": "LoadCheckpoint",
                "x": 60,
                "y": 90,
                "params": {"checkpoint_name": "pretrained_QuantumUNet.pt"},
            },
            {
                "id": "n2",
                "type": "LoadDataset",
                "x": 60,
                "y": 290,
                "params": {
                    "source": "synthetic_shapes",
                    "task": "segmentation",
                    "num_samples": 64,
                    "image_size": "64",
                    "binary_seg": False,
                    "folder_path": "./custom_data",
                },
            },
            {
                "id": "n3",
                "type": "TrainQuantumModel",
                "x": 430,
                "y": 150,
                "params": {
                    "epochs": 5,
                    "batch_size": "8",
                    "learning_rate": 0.002,
                    "checkpoint_name": "finetuned_quantum_model.pt",
                },
            },
            {
                "id": "n4",
                "type": "PreviewOutput",
                "x": 800,
                "y": 160,
                "params": {},
            },
        ],
        "edges": [
            {"id": "e1", "from_node": "n1", "from_output": "model", "to_node": "n3", "to_input": "model"},
            {"id": "e2", "from_node": "n2", "from_output": "dataset", "to_node": "n3", "to_input": "dataset"},
            {"id": "e3", "from_node": "n3", "from_output": "preview_image", "to_node": "n4", "to_input": "image"},
            {"id": "e4", "from_node": "n3", "from_output": "metrics", "to_node": "n4", "to_input": "metrics"},
        ],
    },
}


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse((FRONTEND_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/info")
async def get_info():
    ckpts = sorted([p.name for p in CHECKPOINTS_DIR.iterdir() if p.is_file() and p.suffix in {".pt", ".pth"}])
    uploads = sorted([p.name for p in UPLOADS_DIR.iterdir() if p.is_file()])
    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else None
    return {
        "pennylane_available": PENNYLANE_AVAILABLE,
        "device": "cuda" if has_cuda else "cpu",
        "gpu_name": gpu_name,
        "checkpoints": ckpts,
        "uploads": uploads,
        "nodes": NODE_DEFINITIONS,
        "templates": WORKFLOW_TEMPLATES,
    }


@app.post("/api/upload")
async def upload_image(file: UploadFile = File(...)):
    dest = UPLOADS_DIR / file.filename
    content = await file.read()
    dest.write_bytes(content)
    return JSONResponse({"filename": file.filename})


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    running_task: asyncio.Task | None = None

    async def emit(payload: Dict[str, Any]):
        await ws.send_text(json.dumps(payload))

    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            action = msg.get("action")

            if action == "run_workflow":
                if running_task and not running_task.done():
                    await emit({"type": "error", "message": "A workflow is already running."})
                    continue
                graph = msg.get("graph", {})

                async def _runner():
                    try:
                        await executor.execute(graph, emit)
                    except Exception as exc:
                        await emit({"type": "error", "message": str(exc)})

                running_task = asyncio.create_task(_runner())

            elif action == "stop_workflow":
                executor.request_cancel()
                await emit({"type": "status", "message": "Stopping workflow..."})

    except WebSocketDisconnect:
        executor.request_cancel()


if __name__ == "__main__":
    print("Starting QuantumVision ComfyStudio at http://0.0.0.0:8000 (Local: http://127.0.0.1:8000)")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
