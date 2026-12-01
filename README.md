<div align="center">

# 🎯 GA3CE: Unconstrained 3D Gaze Estimation with Gaze-Aware 3D Context Encoding

### High-Fidelity CVPR 2025 Replication & Real-Time Multi-Person 3D Gaze System

[![Paper](https://img.shields.io/badge/Paper-CVPR%202025-b31b1b.svg?style=for-the-badge)](https://openaccess.thecvf.com/content/CVPR2025/html/Kawana_GA3CE_Unconstrained_3D_Gaze_Estimation_with_Gaze-Aware_3D_Context_Encoding_CVPR_2025_paper.html)
[![Project Page](https://img.shields.io/badge/Official-Project%20Page-0969da.svg?style=for-the-badge)](https://woven-visionai.github.io/ga3ce-project/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0%20%2B%20CUDA%2012.4-EE4C2C.svg?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.9-3776AB.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-9%2F9%20Passing-2ea44f.svg?style=for-the-badge)](tests/)
[![Live Demo](https://img.shields.io/badge/Webcam%20Demo-30%20FPS%20Multi--Person-8957e5.svg?style=for-the-badge)](#4-live-webcam-3d-gaze-demo)

*Estimating 3D gaze direction in unconstrained environments — even at far distances, extreme head angles, and occluded eyes — by fusing 3D human pose, metric scene depth, and 3D object context in an egocentric Transformer.*

</div>

---

> [!IMPORTANT]
> **Project Status & Research Transparency**
> This repository is an active, modular replication of **GA3CE (CVPR 2025)** paired with a **real-time multi-person webcam application**.
> - ✅ **Completed & Verified:** Multi-model perception pipeline (`MeTRAbs` + `ZoeDepth` + `MobileSAM`), pinhole 3D backprojection, cyclotorsion egocentric normalization ($R_{\text{cyclo}}$), exact paper-spec $D^3$ Fourier encoding, Gaze-Biased Transformer, inverse 3D gaze reconstruction ($g = R_{\text{cyclo}}^T g' + v$), 3D ray rendering, 9/9 unit tests, and a real-time 30 FPS multi-person webcam demo.
> - 🔬 **Pending Academic Training:** The GA3CE Transformer weights in this repo are initialized for architectural verification and inference; full 20-epoch training and MAE evaluation on the 882K-frame GAFA / 72K-frame GFIE benchmarks are documented in [Further Improvements](#-further-improvements--roadmap).

---

## 📑 Table of Contents

- [1. Why GA3CE? (Problem & Core Insight)](#-1-why-ga3ce-problem--core-insight)
- [2. Basic Flow & Detailed System Architecture](#-2-basic-flow--detailed-system-architecture)
- [3. What We Built & Mathematical Methodology](#-3-what-we-built--mathematical-methodology)
- [4. Live Webcam 3D Gaze Demo](#-4-live-webcam-3d-gaze-demo)
- [5. Multi-Environment Setup](#-5-multi-environment-setup)
- [6. How to Run (Step-by-Step Guide)](#-6-how-to-run-step-by-step-guide)
- [7. Repository Structure & Module Inventory](#-7-repository-structure--module-inventory)
- [8. Benchmarks & Baseline Reference](#-8-benchmarks--baseline-reference)
- [9. Real-World Use Cases](#-9-real-world-use-cases)
- [10. Further Improvements & Roadmap](#-10-further-improvements--roadmap)

---

## 🧠 1. Why GA3CE? (Problem & Core Insight)

Traditional appearance-based gaze trackers require high-resolution, frontal facial crops where pupils and iris reflections are clearly visible. They break down immediately when:
1. **Subjects are far from the camera** (eye regions shrink to a few blurry pixels).
2. **Head angles are extreme** (profile views, looking over the shoulder, downward glances, or backward-facing postures).
3. **Eyes are occluded** (glasses glare, hats, motion blur, or low light).

**GA3CE solves this using two complementary physical cues:**
- **Full-Body 3D Biomechanics:** Shoulder tilt, torso twist, and skull geometry strongly constrain where a person can look even when the face is barely visible.
- **3D Surrounding Object Context:** People rarely stare into empty space — they look at surrounding 3D objects (screens, furniture, people, doors). Knowing where objects sit in 3D space relative to the subject's head allows cross-attention with a **gaze-cone bias** to refine the final 3D gaze ray.

---

## 🔄 2. Basic Flow & Detailed System Architecture

### Basic High-Level Flow

```mermaid
flowchart LR
    A["📷 RGB Frame / Image"] --> B["🧍 3D Pose + 🌊 Depth + 🎯 Masks"]
    B --> C["📐 3D Backprojection &<br/>Cyclotorsion Normalization"]
    C --> D["〰️ D³ Fourier<br/>Positional Encoding"]
    D --> E["🤖 Gaze-Biased<br/>Transformer"]
    E --> F["🧭 3D Gaze Vector (g)<br/>& Live Ray Overlay"]

    style A fill:#1f6feb,stroke:#58a6ff,color:#ffffff
    style B fill:#6e40c9,stroke:#a371f7,color:#ffffff
    style C fill:#0e8a16,stroke:#3fb950,color:#ffffff
    style D fill:#d97706,stroke:#f59e0b,color:#ffffff
    style E fill:#b60205,stroke:#f85149,color:#ffffff
    style F fill:#0969da,stroke:#79c0ff,color:#ffffff
```

### Detailed End-to-End Architecture & Tensor Flow

```mermaid
flowchart TD
    subgraph IN["Stage 1: Multi-Modal Perception"]
        IMG["Input RGB Image (W x H)"]
        P1["MeTRAbs (smpl+head_30)<br/>3D Pose: (N_subj, 30, 3) & 2D Pose"]
        P2["ZoeDepth (Metric)<br/>Depth Map D: (H, W)"]
        P3["MobileSAM (Segment Everything)<br/>Instance Masks M_i: (N_obj, H, W)"]

        IMG --> P1
        IMG --> P2
        IMG --> P3
    end

    subgraph GEO["Stage 2: 3D Geometry & Egocentric Alignment"]
        BP["Pinhole 3D Backprojection<br/>P_cam = [(u-cx)Z/fx, (v-cy)Z/fy, Z]"]
        HEAD["Head Center t_pose (joints 24-29)<br/>Scale s = 1 / ||P_24 - P_28||"]
        CYCLO["Cyclotorsion Rotation R_cyclo in SO(3)<br/>Aligns view vector v -> [0, 0, 1] with zero roll"]

        P2 --> BP
        P3 --> BP
        P1 --> HEAD
        HEAD --> CYCLO

        P_OBJ["Subject-Relative Objects<br/>P'_obj = s * R_cyclo * (P_cam - t_pose)"]
        P_POSE["Normalized Pose (15 joints)<br/>P'_pose = s * R_cyclo * (P_pose - t_pose)"]

        BP --> P_OBJ
        CYCLO --> P_OBJ
        P1 --> P_POSE
        CYCLO --> P_POSE
    end

    subgraph ENC["Stage 3: D³ Fourier Positional Encoding"]
        D3_OBJ["D³ Object Encoding<br/>dir(128D) + dist(128D) -> (B, N_obj, 256)"]
        D3_POSE["D³ Pose Encoding<br/>15 joints x [dir(6D) + dist(4D)] = 150D"]
        VIEW_ENC["View Prior Encoding<br/>gamma_view(v') -> 106D"]

        P_OBJ --> D3_OBJ
        P_POSE --> D3_POSE

        SUBJ_TOK["Subject Token E_subject<br/>E_view (+) E_pose -> (B, 1, 256)"]
        D3_POSE --> SUBJ_TOK
        VIEW_ENC --> SUBJ_TOK
    end

    subgraph TRANS["Stage 4: Gaze-Aware 3D Transformer"]
        ENC_L["Object Encoder (3 Layers, 2 Heads, FFN 512)<br/>Self-Attention over E_object"]
        BIAS["Gaze-Cone Attention Bias<br/>B_i = cos(v, P'_obj,i)"]
        DEC_L["Gaze Decoder (3 Layers, 2 Heads, FFN 512)<br/>Cross-Attention: Q=E_subject, K/V=F_object"]
        MLP["Residual Gaze Head<br/>MLP(256 -> 512 -> ReLU -> 3)"]

        D3_OBJ --> ENC_L
        ENC_L --> DEC_L
        SUBJ_TOK --> DEC_L
        BIAS --> DEC_L
        DEC_L --> MLP
        MLP --> G_EGO["Residual Egocentric Gaze g' in R^3"]
    end

    subgraph OUT["Stage 5: Camera-Space Reconstruction & Rendering"]
        INV["Inverse Cyclotorsion Transform<br/>g = R_cyclo^T * g' + v;  g = g / ||g||"]
        PROJ["3D-to-2D Pinhole Projection<br/>P_end = t_head + alpha * g -> (u_end, v_end)"]

        G_EGO --> INV
        CYCLO --> INV
        INV --> PROJ
    end
```

---

## 🛠 3. What We Built & Mathematical Methodology

### Pretrained Backbones vs. Custom Engineered Modules

> [!NOTE]
> Following the official GA3CE paper (Section 3.1 & 3.4), heavy perception backbones (`MeTRAbs`, `MobileSAM`, `ZoeDepth`, and `f_view`) are kept frozen while all 3D geometry, coordinate transformations, $D^3$ encoding, transformer fusion, and live tracking modules are implemented directly in this repository.

| Layer / Component | Type | Origin / Role | Implementation File |
|---|---|---|---|
| **3D Human Pose (`MeTRAbs`)** | Frozen Pretrained | `smpl+head_30` 3D & 2D keypoints (`https://bit.ly/metrabs_l`) | [`scripts/run_metrabs.py`](scripts/run_metrabs.py) |
| **Metric Depth (`ZoeDepth`)** | Frozen Pretrained | Dense monocular depth map $D \in \mathbb{R}^{H \times W}$ | [`preprocessing/depth/run_zoedepth.py`](preprocessing/depth/run_zoedepth.py) |
| **Scene Segmentation (`MobileSAM`)** | Frozen Pretrained | Single-shot candidate region masks (`mobile_sam.pt`) | [`scripts/run_object_segmentation.py`](scripts/run_object_segmentation.py) |
| **View Direction Prior ($f_{\text{view}}$)** | Pretrained / Geometric | GAFA `HBNet` weights + anatomical 3D skull normal estimator | [`ga3ce/models/view_estimator.py`](ga3ce/models/view_estimator.py), [`ga3ce/models/robust_view_estimator.py`](ga3ce/models/robust_view_estimator.py) |
| **3D Backprojection & Context** | **Custom Built** | Pinhole projection $(u,v,z) \to (X,Y,Z)$ & subject-relative alignment | [`preprocessing/backprojection/depth_backprojection.py`](preprocessing/backprojection/depth_backprojection.py), [`scripts/build_3d_context.py`](scripts/build_3d_context.py) |
| **Pose & Cyclotorsion Normalization** | **Custom Built** | Head centering, reciprocal head-width scaling, roll-free $R_{\text{cyclo}}$ | [`preprocessing/pose/pose_normalization.py`](preprocessing/pose/pose_normalization.py) |
| **Exact $D^3$ Positional Encoding** | **Custom Built** | Direction-Distance-Decomposed Fourier bands matching CVPR 2025 specs | [`ga3ce/positional_encoding/exact_d3_encoding.py`](ga3ce/positional_encoding/exact_d3_encoding.py), [`ga3ce/features/feature_builder.py`](ga3ce/features/feature_builder.py) |
| **GA3CE Transformer & Gaze Recovery** | **Custom Built** | 3-layer encoder/decoder, cosine gaze-cone bias, $g = R_{\text{cyclo}}^T g' + v$ | [`ga3ce/transformer/gaze_transformer.py`](ga3ce/transformer/gaze_transformer.py), [`ga3ce/models/ga3ce_model.py`](ga3ce/models/ga3ce_model.py) |
| **3D Ray Renderer & Live Tracker** | **Custom Built** | 3D-to-2D arrow projection, hybrid far/close + iris tracking, EMA filter | [`ga3ce/visualization/gaze_renderer.py`](ga3ce/visualization/gaze_renderer.py), [`scripts/demo_webcam_ga3ce.py`](scripts/demo_webcam_ga3ce.py) |

---

### Core Mathematical Formulations Implemented

1. **Pinhole 3D Backprojection:**
   $$X = \frac{(u - c_x) \cdot Z}{f_x}, \quad Y = \frac{(v - c_y) \cdot Z}{f_y}, \quad Z = \text{median\_depth}(M_i)$$

2. **Analytical Cyclotorsion Rotation ($R_{\text{cyclo}}$):**
   Aligns view direction $v = [v_x, v_y, v_z]^T$ to $+Z$ without introducing artificial $Z$-axis roll ($\psi = 0$):
   $$\phi = \text{atan2}(-v_x, v_z), \quad \theta = \text{atan2}(v_y, v_z\cos\phi - v_x\sin\phi), \quad R_{\text{cyclo}} = R_x(\theta) R_y(\phi)$$

3. **Egocentric Context Transformation:**
   $$t_{\text{pose}} = \frac{1}{6}\sum_{k=24}^{29} P_k, \quad s = \frac{1}{\|P_{24} - P_{28}\|}, \quad P'_{\text{pose}} = s R_{\text{cyclo}}(P_{\text{pose}} - t_{\text{pose}}), \quad P'_{\text{obj}} = s R_{\text{cyclo}}(P_{\text{obj}}^{\text{cam}} - t_{\text{pose}})$$

4. **$D^3$ (Direction-Distance-Decomposed) Encoding (Supp. B.1 Specs):**
   $$\tilde{\gamma}(p) = \gamma_{\text{dir}}\left(\frac{p}{\|p\|}\right) \oplus \gamma_{\text{dist}}(\|p\|)$$
   - **Pose:** $C_{\text{dir}} = 6 + C_{\text{dist}} = 4 \implies 10\text{D/joint} \times 15\text{ joints} = 150\text{D}$
   - **View Prior:** $C_{\text{gaze}} = 106\text{D} \implies E_{\text{subject}} = E_{\text{view}} \oplus E_{\text{pose}} \in \mathbb{R}^{256}$
   - **Objects:** $C_{\text{dir}} = 128 + C_{\text{dist}} = 128 \implies E_{\text{object}} \in \mathbb{R}^{N_{\text{obj}} \times 256}$

5. **Gaze-Cone Cross-Attention & Camera-Space Recovery:**
   $$B_i = \frac{v \cdot p'_i}{\|v\|\|p'_i\|}, \quad \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + B\right)V, \quad g = \frac{R_{\text{cyclo}}^T g' + v}{\|R_{\text{cyclo}}^T g' + v\|}$$

*For full derivations, see [`docs/PIPELINE_AND_MATH.md`](docs/PIPELINE_AND_MATH.md).*

---

## 🎥 4. Live Webcam 3D Gaze Demo

Beyond the static paper pipeline, this project includes a **real-time interactive webcam demo** ([`scripts/demo_webcam_ga3ce.py`](scripts/demo_webcam_ga3ce.py)) accelerated on CUDA:

| Feature | Implementation | Benefit |
|---|---|---|
| **Hybrid Far / Close Tracking** | [`HybridFarCloseTracker`](ga3ce/tracking/hybrid_tracker.py) | Seamlessly switches from close-range `FaceMesh` (iris tracking) to long-range full-body `MediaPipe Pose` beyond `1.5m` so tracking never drops across the room. |
| **Sideways Eyeball Glance** | Iris Landmarks `468` & `473` | Detects pupil shift relative to eye corners (`33/133`, `263/362`) so the 3D gaze ray turns even when your head stays still. |
| **Multi-Person Tracking** | Up to 4 subjects simultaneously | Renders color-coded bounding boxes and 3D gaze rays (Green, Cyan, Orange, Magenta) for multiple people in frame. |
| **Anti-Jitter Smoothing** | [`TemporalGazeFilter`](ga3ce/tracking/temporal_filter.py) (EMA $\alpha = 0.35$) | Eliminates frame-to-frame micro-flicker for a rock-solid 3D gaze ray. |
| **Live Metric Distance Badge** | Inter-ocular / shoulder pinhole scaling | Displays real-time camera distance (`P1 | Dist: 0.72m`, `2.15m`, etc.) above each subject's bounding box. |

---

## ⚙️ 5. Multi-Environment Setup

Because `MeTRAbs` (TensorFlow 2.12), `ZoeDepth` (PyTorch 1.13.1), and the main `GA3CE` pipeline (PyTorch 2.6.0 + CUDA 12.4) require incompatible deep learning stack versions, they are cleanly isolated into three Conda environments:

| Environment | Conda File | Python | Core Frameworks | Used For |
|---|---|---|---|---|
| **`ga3ce`** *(Main)* | [`environment/main.yml`](environment/main.yml) | `3.10` | PyTorch `2.6.0` + CUDA `12.4`, OpenCV, NumPy, SciPy, MobileSAM, MediaPipe | 3D backprojection, $D^3$ encoding, GA3CE Transformer, visualization, tests, webcam demo |
| **`ga3ce_metrabs`** | [`environment/metrabs.yml`](environment/metrabs.yml) | `3.9` | TensorFlow `2.12.0`, TensorFlow Hub, TF-Addons, TF-Graphics | Running `MeTRAbs` (`smpl+head_30`) 3D pose extraction |
| **`zoedepth`** | [`environment/zoedepth.yml`](environment/zoedepth.yml) | `3.9` | PyTorch `1.13.1`, torchvision `0.14.1`, CUDA `11.7` | Running `ZoeDepth` monocular metric depth estimation |

<details>
<summary><b>📦 Click to expand installation commands for all environments</b></summary>

```powershell
# 1. Clone the repository
git clone https://github.com/jay7205/GA3CE-replication.git
cd GA3CE-replication

# 2. Create the main GA3CE environment
conda env create -f environment/main.yml
conda activate ga3ce
pip install mediapipe timm efficientnet-pytorch pypdf

# 3. (Optional - for offline multi-model perception regeneration)
conda env create -f environment/metrabs.yml
conda env create -f environment/zoedepth.yml
```

> [!TIP]
> Pretrained weights (`MobileSAM/weights/mobile_sam.pt`, ZoeDepth weights, and sibling GAFA weights `../dynamic-3d-gaze-from-afar/models/weights/gazenet_GAFA.pth`) are excluded from Git via `.gitignore` and must be placed locally if re-running raw perception scripts.

</details>

---

## 🚀 6. How to Run (Step-by-Step Guide)

### Option A: Launch the Live 3D Gaze Webcam Demo
```powershell
conda activate ga3ce
python scripts/demo_webcam_ga3ce.py
```
- Press **`q`** inside the OpenCV window to quit cleanly.
- **Recommended test posture:** Good front lighting (avoid bright windows directly behind you), sit at desk (`0.5m–1.0m`) to test eyeball iris tracking, then stand and walk back (`1.5m–3.0m+`) to test long-range full-body tracking.

### Option B: Run the Full Single-Frame Pipeline & Visualization
```powershell
conda activate ga3ce

# 1. Backproject object masks & align 3D coordinates relative to subjects
python scripts/build_3d_context.py

# 2. Validate shapes, finiteness, and intermediate integration artifacts
python scripts/validate_single_frame.py

# 3. Build D3 object (256D) and subject (256D) tokens
python scripts/prepare_features.py

# 4. Run full GA3CE inference + inverse cyclotorsion gaze recovery
python scripts/run_inference_single_frame.py

# 5. Project 3D gaze rays onto the image and save visualization
python scripts/visualize_gaze_prediction.py
```
- Visual output saved to: `outputs/gaze_prediction_visualization.jpg`
- Inspect any saved `.npz` file cleanly in your terminal:
  ```powershell
  python scripts/inspect_npz.py data/intermediate/single_frame_predictions.npz
  ```

### Option C: Regenerate Raw Perception Outputs (Optional)
```powershell
# MeTRAbs pose extraction (requires ga3ce_metrabs env)
conda activate ga3ce_metrabs
python scripts/run_metrabs.py

# ZoeDepth metric depth estimation (requires zoedepth env)
conda activate zoedepth
python preprocessing/depth/run_zoedepth.py

# MobileSAM region segmentation (requires ga3ce env)
conda activate ga3ce
python scripts/run_object_segmentation.py
```

### Option D: Run the Automated Unit Test Suite
```powershell
conda activate ga3ce
python tests/test_backprojection.py
python tests/test_pose_pipeline.py
python tests/test_relative_3d_positioning.py
python tests/test_d3_encoding.py
python tests/test_feature_builder.py
python tests/test_gaze_transformer.py
python tests/test_full_forward_pipeline.py
python tests/test_view_estimator.py
python tests/test_gaze_renderer.py
```
*All 9 unit test suites pass with exit code `0`.*

---

## 📂 7. Repository Structure & Module Inventory

```text
GA3CE-replication/
├── docs/
│   ├── PIPELINE_AND_MATH.md             # End-to-end flowchart & mathematical derivations
│   ├── GA3CE Project Progress Report.md # Detailed engineering progress report
│   ├── implementation_notes.md          # Component & convention notes
│   └── replication_specification.md     # Paper architecture specs
├── environment/
│   ├── main.yml                         # Main PyTorch 2.6 + CUDA 12.4 env
│   ├── metrabs.yml                      # TensorFlow 2.12 MeTRAbs env
│   └── zoedepth.yml                     # PyTorch 1.13 ZoeDepth env
├── ga3ce/
│   ├── features/
│   │   └── feature_builder.py           # Constructs E_subject (256D) & E_object (256D)
│   ├── models/
│   │   ├── ga3ce_model.py               # Unified GA3CE end-to-end forward & inverse recovery
│   │   ├── robust_view_estimator.py     # Anatomical 3D cranial view prior from keypoints
│   │   └── view_estimator.py            # Wrapper for pretrained GAFA HBNet weights
│   ├── positional_encoding/
│   │   ├── d3_encoding.py               # Configurable D3 Fourier encoder
│   │   └── exact_d3_encoding.py         # Paper-exact D3 dimensions (150D pose, 106D view, 256D obj)
│   ├── tracking/
│   │   ├── hybrid_tracker.py            # Close iris + far full-body hybrid 3D tracker
│   │   ├── accurate_tracker.py          # Iris-refined FaceMesh tracker
│   │   ├── multi_person_tracker.py      # Multi-subject FaceMesh tracker
│   │   ├── realtime_tracker.py          # Real-time MediaPipe Pose tracker
│   │   └── temporal_filter.py           # Exponential Moving Average (EMA) anti-jitter filter
│   ├── transformer/
│   │   └── gaze_transformer.py          # 3-layer Encoder, GazeBiasedCrossAttention Decoder, MLP head
│   └── visualization/
│       └── gaze_renderer.py             # Pinhole 3D-to-2D gaze ray & distance badge renderer
├── preprocessing/
│   ├── backprojection/
│   │   └── depth_backprojection.py      # Intrinsics validation & pixel-to-3D backprojection
│   ├── depth/
│   │   └── run_zoedepth.py              # ZoeDepth metric depth inference
│   └── pose/
│       ├── pose_normalization.py        # Head centering, scale, and cyclotorsion R_cyclo
│       └── head_crop.py                 # 2D head bounding-box cropper from keypoints 24-29
├── scripts/
│   ├── demo_webcam_ga3ce.py             # Real-time 30 FPS multi-person webcam application
│   ├── run_metrabs.py                   # MeTRAbs pose inference
│   ├── visualize_metrabs.py             # Pose overlay visualization
│   ├── run_object_segmentation.py       # MobileSAM region mask generator
│   ├── extract_object_context.py        # Region-level depth statistics extractor
│   ├── build_3d_context.py              # Camera-frame & subject-relative 3D object builder
│   ├── validate_single_frame.py         # Integration & shape sanity validator
│   ├── prepare_features.py              # Generates transformer-ready D3 tensors
│   ├── run_inference_single_frame.py    # Executes full GA3CE forward pass on single frame
│   ├── visualize_gaze_prediction.py     # Renders 3D gaze rays onto test image
│   └── inspect_npz.py                   # CLI utility to inspect any .npz archive
├── tests/                               # 9 automated unit & integration tests
├── paper/                               # GA3CE CVPR 2025 paper & supplementary PDFs
├── PROJECT_CONTEXT.md                   # Project specification & baseline metrics
└── README.md
```

---

## 📊 8. Benchmarks & Baseline Reference

> [!WARNING]
> Do not confuse published paper numbers or verified GAFA baseline numbers with untrained GA3CE weights. The table below clearly separates verified local measurements from published paper benchmarks.

| Method | Dataset | Setting | 3D MAE ↓ | Verification Status |
|---|---|---|---:|---|
| **GAFA Baseline** *(Pretrained)* | GAFA | Front / Back / All | `20.699°` / `23.212°` / **`21.690°`** | ✅ **Verified Locally** (RTX 4060 sibling baseline) |
| **GA3CE** *(Published Paper)* | GAFA | Single-Frame (`SSD`) | **`19.9°`** | 📄 Published CVPR 2025 benchmark |
| **GA3CE** *(Published Paper)* | GFIE | Single-Frame (`SD`) | **`11.1°`** *(12.3° w/ ZoeDepth)* | 📄 Published CVPR 2025 benchmark |
| **GA3CE** *(Published Paper)* | CAD-120 | Cross-Dataset (`GFIE → CAD-120`) | **`25.2°`** *(15.8° w/ GFM)* | 📄 Published CVPR 2025 benchmark |
| **Our GA3CE Replication** | Single-Frame + Webcam | End-to-End Inference & Live Demo | *Pending training* | ✅ **Architecture, Math, Tests & Live Demo Verified** |

---

## 🌍 9. Real-World Use Cases

- **Human-Robot Interaction (HRI):** Enabling service or collaborative robots to infer where a human across a room is looking without wearable eye-tracking glasses.
- **Retail & Smart Environment Analytics:** Understanding customer visual attention toward shelves, displays, or exhibits from wide-angle room cameras.
- **Assistive Technology & Smart Homes:** Hands-free attention-aware interfaces that detect which appliance, monitor, or person a user is focusing on.
- **Social Scene & Sports Understanding:** Modeling joint attention and interpersonal gaze interactions (e.g., two people looking at each other or a shared object).
- **Driver / Operator Monitoring:** Combining coarse head pose and iris deflection when lighting or seating distance varies.

---

## 🔭 10. Further Improvements & Roadmap

1. **Full Dataset Training Loop (`train.py`):**
   - Implement PyTorch data loaders for **GFIE** (batch size `32`) and **GAFA** (batch size `64`) with angular error loss $\mathcal{L} = \arccos(g^T g_{\text{GT}})$, AdamW (`lr=0.0014`, `weight_decay=0.1`), 4-epoch warmup + cosine schedule over 20 epochs, and gradient clipping (`0.1`).
2. **Formal Quantitative Evaluation (`eval.py`):**
   - Compute 3D MAE and 2D MAE across the full GAFA and GFIE test splits to directly benchmark trained weights against the `21.690°` GAFA baseline and `19.9°` / `11.1°` published GA3CE targets.
3. **Real-Time Keyframe Object Caching in Webcam Mode:**
   - Run `MobileSAM` + `ZoeDepth` asynchronously on periodic keyframes (e.g., every 15–30 frames) so the live demo uses real segmented 3D scene objects instead of synthetic radial spatial anchors while preserving 30 FPS smoothness.
4. **Known Camera Calibration:**
   - Replace the default pinhole intrinsics estimate ($f = \max(H, W)$) with checkerboard-calibrated webcam intrinsics `K` and dataset ground-truth camera matrices.
5. **Semantic Object Features (Future Extension noted in Paper Sec. 3.1):**
   - Fuse category-agnostic visual embeddings (such as **CLIP** features) alongside 3D geometric $D^3$ coordinates so the transformer distinguishes *what* an object is, not only *where* it sits.

---

<div align="center">

**Built & Verified on Windows 11 • NVIDIA RTX 4060 Laptop GPU • PyTorch 2.6 + CUDA 12.4**

*Replication of Kawana et al., "GA3CE: Unconstrained 3D Gaze Estimation with Gaze-Aware 3D Context Encoding", CVPR 2025.*

</div>
