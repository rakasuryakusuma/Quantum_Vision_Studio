# ⚛️ QuantumVision ComfyStudio

**Hybrid Quantum-Classical Image Segmentation & Object Detection** with a **ComfyUI-style visual node workflow interface** — enabling no-code **training**, **fine-tuning**, and **inference** on local machines, dedicated GPU servers, or Google Colab Cloud GPUs.

---

## ✨ Key Features

- **ComfyUI-Style Visual Node Canvas**:
  - Interactive infinite canvas with pan & zoom, draggable node cards, and type-colored Bezier wires (`DATASET`, `QUANTUM_CONFIG`, `MODEL`, `IMAGE`, `METRICS`).
  - Inline parameter widgets directly inside each node (dropdowns, sliders/numbers, image upload, checkpoint selector).
  - **Save / Load Workflow JSON** and **5 Built-in Workflow Templates**.
- **5 Hybrid Quantum-Classical Architectures**:
  - **Image Segmentation**: `QuantumUNet` (`QuantumSegNet`), `QuantumResUNet`, `QuantumDeepLabLite`.
  - **Object Detection**: `QuantumYOLO` (`QuantumDetNet`), `QuantumFPNDet`.
- **Flexible Quantum Circuit Layer**:
  - **PennyLane** (`default.qubit` integrated with PyTorch autograd via `qml.qnn.TorchLayer`).
  - Automatic fallback to a pure-PyTorch **Differentiable Statevector Simulator** (`TorchStatevectorQuantumLayer`) when PennyLane is unavailable or when `torch` backend is selected.
  - Configurable `n_qubits` (`4`, `6`, `8`), `n_layers` (`1–6`), ansatz (`StronglyEntangling`, `QCNN`, `HardwareEfficient`), and feature encoding (`Angle`, `IQP`).
- **Real-Time Training & Inference Monitor**:
  - Live **Loss** and **mIoU / ObjAcc** charts streamed over WebSocket (`/ws`).
  - Instant segmentation mask overlays and bounding box previews with confidence scores.
- **Thin-Client & Remote GPU Support**:
  - Run locally, connect to an **Always-On Dedicated GPU PC** (via LAN or Tailscale), or connect to a **Google Colab Cloud GPU** via Cloudflare Tunnel.
- **Standalone Pre-Training Lab (`pretrain_lab/`)**:
  - Google Colab notebook for pre-training base hybrid quantum models on real datasets (**Oxford-IIIT Pet** & **COCO128**) with automatic `.pth` export to **Google Drive**.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    UI["Thin-Client Browser UI\n(frontend/: HTML5 + SVG Node Graph)"]
    API["FastAPI + WebSocket Server\n(app.py)"]
    ENG["WorkflowExecutor\n(quantum_vision/engine.py)"]
    MOD["Hybrid Quantum Models\n(QuantumUNet / ResUNet / DeepLabLite / YOLO / FPNDet)"]
    QC["Quantum Circuit Layer\n(PennyLane default.qubit / Torch Statevector)"]

    UI <-->|"REST /api/* & WS /ws\n(Local / LAN / Tailscale / Colab Tunnel)"| API
    API --> ENG
    ENG --> MOD
    MOD <--> QC
```

---

## 🧠 Supported Hybrid Quantum Architectures

| Architecture | Task | Description |
| :--- | :--- | :--- |
| `QuantumUNet` | Segmentation | Classic encoder-decoder U-Net with `QuantumSpatialBottleneck` and skip connections |
| `QuantumResUNet` | Segmentation | Residual U-Net with `ResConvBlock` + `QuantumSpatialBottleneck` |
| `QuantumDeepLabLite` | Segmentation | Multi-scale dilated ASPP encoder (dilation 1, 2, 4) + `QuantumSpatialBottleneck` |
| `QuantumYOLO` | Object Detection | Single-stage stride-8 grid detector with Quantum Neck + Pure-PyTorch NMS |
| `QuantumFPNDet` | Object Detection | Feature Pyramid Network (`/4` & `/8` multi-scale fusion) + Quantum Neck + NMS |

---

## 📁 Project Structure

```text
quantum_image_segmentation/
├── app.py                              # FastAPI + WebSocket server & workflow templates
├── requirements.txt                    # Python dependencies
├── run.bat                             # Quick Windows launcher
├── .gitignore                          # Excludes checkpoints, cache, datasets, & uploads
├── colab_gpu_backend.ipynb             # Google Colab remote GPU backend + Cloudflare Tunnel
├── quantum_vision_notebook.ipynb       # Companion Jupyter notebook for cell-by-cell runs
├── frontend/                           # ComfyUI-style visual node editor
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── quantum_vision/                     # Core Python package
│   ├── __init__.py
│   ├── quantum_layers.py               # PennyLane & TorchStatevectorQuantumLayer
│   ├── models.py                       # 5 Hybrid Quantum models + create_model() factory
│   ├── datasets.py                     # SyntheticQuantumVisionDataset & CustomFolderDataset
│   └── engine.py                       # WorkflowExecutor, losses, & visualization helpers
├── pretrain_lab/                       # Dedicated base-model pre-training lab
│   ├── pretrain_hybrid_quantum_colab.ipynb  # Colab pre-training -> auto-save .pth to Drive
│   ├── pretrain_all.py                 # CLI pre-training script for local GPU PC
│   └── README.md
├── checkpoints/                        # Saved .pth / .pt model checkpoints
└── uploads/                            # Images uploaded from the UI
```

---

## 🚀 Installation & Setup

1. **Clone or copy the repository**, then enter the project directory:
   ```bash
   cd quantum_image_segmentation
   ```
2. **Activate your Python environment** (Python 3.10+ recommended) and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. **Start the server**:
   ```bash
   python app.py
   ```
   *(Or double-click `run.bat` on Windows).*
4. **Open in your browser**:
   ```text
   http://127.0.0.1:8000
   ```

---

## 📖 Usage Guide

### 1. Training a Model from Scratch (No-Code Workflow)
1. Open `http://127.0.0.1:8000` in your browser.
2. In the top toolbar **Workflow** dropdown, select:
   - **Quantum Image Segmentation — Train & Eval**, or
   - **Quantum Object Detection — Train & Eval**.
3. Adjust parameters directly on the nodes:
   - **Load Quantum Dataset**: choose `synthetic_shapes` (zero-setup) or `custom_folder`, set `num_samples` and `image_size`.
   - **Quantum Circuit (VQC / QCNN)**: configure `n_qubits`, `n_layers`, `ansatz`, `encoding`, and `backend`.
   - **Build Hybrid Quantum Model**: pick an `architecture` (e.g., `QuantumResUNet` or `QuantumFPNDet`).
   - **Train Quantum Model**: set `epochs`, `batch_size`, `learning_rate`, and `checkpoint_name`.
4. Click **▶ Queue Prompt**. Watch the active node highlight in real time, monitor the live Loss & mIoU/ObjAcc chart on the right panel, and inspect epoch previews.

### 2. Fine-Tuning a Pre-Trained Hybrid Quantum Model
1. Place your `.pth` / `.pt` checkpoint inside `checkpoints/`.
2. Select the **Fine-Tune Pretrained Hybrid Quantum Model** template.
3. In **Load Quantum Checkpoint**, select your base `.pth` file from the dropdown.
4. Connect it to **Train Quantum Model** with your target dataset and click **▶ Queue Prompt**.

### 3. Running Inference
1. Select **Quantum Segmentation — Inference** or **Quantum Object Detection — Inference**.
2. In **Load Quantum Checkpoint**, pick your trained `.pth` / `.pt` file.
3. In **Load Image**, either use `synthetic_sample` or click **↑** to upload an image from your computer.
4. Adjust `conf_threshold`, `iou_threshold`, or `overlay_alpha` in **Quantum Inference**, then click **▶ Queue Prompt**.

### 4. Using a Remote GPU (Dedicated PC or Google Colab)
If your laptop does not have a GPU:
- **Option A — Always-On Dedicated GPU PC (Recommended)**:
  1. Run `python app.py` on your GPU PC (the server binds to `0.0.0.0:8000`; allow port `8000` in the firewall).
  2. From any laptop, either open `http://<GPU-PC-IP>:8000` directly in a browser (works over LAN or Tailscale VPN), or open the local UI, switch **Compute** to **`Remote GPU (PC / Colab)`**, enter the URL, and click **Connect** (saved automatically in `localStorage`).
- **Option B — Google Colab Cloud GPU**:
  1. Open [colab_gpu_backend.ipynb](colab_gpu_backend.ipynb) in Google Colab with **Runtime → Change runtime type → T4 GPU**.
  2. Run Cells 1–4 to start the server and generate a `https://xxxx.trycloudflare.com` tunnel URL.
  3. Open that URL directly in your browser, or paste it into **Compute → `Remote GPU (PC / Colab)`**.

### 5. Pre-Training Base Models (`pretrain_lab/`)
- **Via Google Colab + Google Drive**: Open [pretrain_lab/pretrain_hybrid_quantum_colab.ipynb](pretrain_lab/pretrain_hybrid_quantum_colab.ipynb). It mounts Google Drive (`/content/drive/MyDrive/QuantumVision_Pretrained/`), downloads **Oxford-IIIT Pet** (segmentation) or **COCO128** (detection), trains your chosen architecture, and saves `.pth` checkpoints directly to your Drive.
- **Via Local GPU CLI**:
  ```bash
  python pretrain_lab/pretrain_all.py --archs QuantumUNet QuantumResUNet QuantumYOLO --epochs 15 --samples 160
  ```

---

## 🧩 Node Reference

| Node | Category | Purpose |
| :--- | :--- | :--- |
| `LoadDataset` | Data | Loads `synthetic_shapes` or a local `custom_folder` dataset |
| `QuantumCircuitConfig` | Quantum | Configures `n_qubits`, `n_layers`, `ansatz`, `encoding`, and `backend` |
| `BuildQuantumModel` | Model | Instantiates one of the 5 Hybrid Quantum architectures |
| `TrainQuantumModel` | Training | Trains/fine-tunes the model, streams live metrics/previews, and saves `.pth` |
| `LoadCheckpoint` | Model | Loads `.pth` / `.pt` checkpoints from `checkpoints/` for inference or fine-tuning |
| `LoadImage` | Data | Selects a synthetic sample or uploads a custom image |
| `QuantumInference` | Inference | Runs segmentation overlay or object detection (bounding boxes + NMS) |
| `PreviewOutput` | Output | Displays the final rendered image and JSON metrics |

---

## 📂 Custom Dataset Format (`custom_folder`)

**For Image Segmentation:**
```text
custom_data/
├── images/
│   ├── img_001.jpg
│   └── img_002.png
└── masks/
    ├── img_001.png     # Grayscale mask (pixel value = class ID: 0, 1, 2, ...)
    └── img_002.png
```

**For Object Detection (YOLO Format):**
```text
custom_data/
├── images/
│   ├── img_001.jpg
│   └── img_002.jpg
└── labels/
    ├── img_001.txt     # Each line: <class_id> <cx> <cy> <w> <h> (normalized 0..1)
    └── img_002.txt
```

---

## 🏷️ Versioning

This project follows [Semantic Versioning](https://semver.org/) (`MAJOR.MINOR.PATCH`).

| Version | Date | Highlights |
| :--- | :--- | :--- |
| **v1.2.0** | 2026-12-01 | Added 5 Hybrid Quantum architectures (`QuantumUNet`, `QuantumResUNet`, `QuantumDeepLabLite`, `QuantumYOLO`, `QuantumFPNDet`), `pretrain_lab/` (Colab + Google Drive `.pth` export using Oxford-IIIT Pet & COCO128), dynamic checkpoint dropdown, and Fine-Tuning workflow template. |
| **v1.1.0** | 2026-12-01 | Added Remote Compute support: CORS & `0.0.0.0` host binding for Always-On GPU PCs (LAN/Tailscale), persistent remote URL in `localStorage`, and `colab_gpu_backend.ipynb` with Cloudflare Tunnel. |
| **v1.0.0** | 2026-12-01 | Initial release of QuantumVision ComfyStudio: ComfyUI-style visual node editor, PennyLane + PyTorch Statevector quantum layers, `QuantumSegNet` & `QuantumDetNet`, live WebSocket training monitor, and companion Jupyter notebook. |

---

## 📄 License

This project (`Quantum_Vision_Studio`) is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
