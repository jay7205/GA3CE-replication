# GA3CE Replication: Unconstrained 3D Gaze Estimation with Gaze-Aware 3D Context Encoding

Implementation and real-time extension of **GA3CE: Unconstrained 3D Gaze Estimation with Gaze-Aware 3D Context Encoding (CVPR 2025, Kawana et al.)**.

- **Paper:** [CVPR 2025 OpenAccess](https://openaccess.thecvf.com/content/CVPR2025/html/Kawana_GA3CE_Unconstrained_3D_Gaze_Estimation_with_Gaze-Aware_3D_Context_Encoding_CVPR_2025_paper.html)
- **Official Project Page:** [woven-visionai.github.io/ga3ce-project](https://woven-visionai.github.io/ga3ce-project/)
- **Reference Baseline:** [GAFA (Dynamic 3D Gaze from Afar)](https://github.com/kyotovision-public/dynamic-3d-gaze-from-afar)

> [!IMPORTANT]
> **Implementation Scope & Status**
> - **Implemented and Verified:** Multi-model perception pipeline (`MeTRAbs`, `ZoeDepth`, `MobileSAM`), pinhole 3D backprojection, cyclotorsion egocentric normalization ($R_{\text{cyclo}}$), paper-specified $D^3$ positional encoding, Gaze-Biased Transformer, inverse camera-space gaze reconstruction ($g = R_{\text{cyclo}}^T g' + v$), 3D-to-2D ray rendering, 9 unit tests, and a real-time multi-person webcam demo.
> - **Not Yet Completed:** Full 20-epoch training and quantitative Mean Angular Error (MAE) benchmarking on the GAFA (882K frames) and GFIE (72K frames) datasets. The transformer weights in this repository are currently untrained/initialized for architectural validation and inference testing.

---

## Table of Contents

1. [Overview and Motivation](#1-overview-and-motivation)
2. [Project Flow and Architecture](#2-project-flow-and-architecture)
3. [Methodology and Mathematical Formulation](#3-methodology-and-mathematical-formulation)
4. [Real-Time Webcam Demo](#4-real-time-webcam-demo)
5. [Environment Setup](#5-environment-setup)
6. [Usage and Execution Guide](#6-usage-and-execution-guide)
7. [Repository Structure](#7-repository-structure)
8. [Benchmarks and Baseline Comparison](#8-benchmarks-and-baseline-comparison)
9. [Use Cases](#9-use-cases)
10. [Limitations and Further Improvements](#10-limitations-and-further-improvements)

---

## 1. Overview and Motivation

Standard appearance-based gaze estimation models rely on high-resolution, near-frontal eye crops. Their accuracy degrades rapidly when:

- **Subjects are far from the camera**, reducing eye regions to a few pixels.
- **Head orientation is unconstrained**, including profile views, downward tilts, and backward-facing postures.
- **Facial features are occluded** by glasses, motion blur, or lighting conditions.

GA3CE addresses these cases by combining **3D human body pose** with **3D scene object geometry** inside an egocentric coordinate system:

1. **3D Body and Head Structure:** Upper-body posture, shoulder orientation, and cranial keypoints constrain viewing direction even when pupils are not visible.
2. **3D Scene Context:** Surrounding objects act as candidate gaze targets. Projecting segmented image regions into 3D space relative to the subject lets the transformer attend to context objects aligned with the coarse viewing cone.

---

## 2. Project Flow and Architecture

### Basic Pipeline Flow

```mermaid
flowchart LR
    A["RGB Image / Frame"] --> B["Perception<br/>MeTRAbs + ZoeDepth + MobileSAM"]
    B --> C["3D Backprojection &<br/>Cyclotorsion Normalization"]
    C --> D["D³ Positional<br/>Encoding"]
    D --> E["Gaze-Biased<br/>Transformer"]
    E --> F["3D Gaze Vector (g) &<br/>2D Ray Projection"]

    style A fill:#1f6feb,stroke:#58a6ff,color:#ffffff
    style B fill:#444d56,stroke:#8b949e,color:#ffffff
    style C fill:#0e8a16,stroke:#3fb950,color:#ffffff
    style D fill:#9a6700,stroke:#d29922,color:#ffffff
    style E fill:#b60205,stroke:#f85149,color:#ffffff
    style F fill:#0969da,stroke:#79c0ff,color:#ffffff
```

### Detailed System Architecture

```mermaid
flowchart TD
    subgraph IN["Stage 1: Perception"]
        IMG["RGB Image (W x H)"]
        P1["MeTRAbs (smpl+head_30)<br/>poses3d: (N, 30, 3), poses2d: (N, 30, 2)"]
        P2["ZoeDepth<br/>Depth Map D: (H, W)"]
        P3["MobileSAM<br/>Masks M_i: (N_obj, H, W)"]

        IMG --> P1
        IMG --> P2
        IMG --> P3
    end

    subgraph GEO["Stage 2: 3D Geometry & Egocentric Alignment"]
        BP["Pinhole Backprojection<br/>P_cam = [(u-cx)Z/fx, (v-cy)Z/fy, Z]"]
        HEAD["Head Origin t_pose (joints 24-29)<br/>Scale s = 1 / ||P_24 - P_28||"]
        CYCLO["Cyclotorsion Matrix R_cyclo in SO(3)<br/>Aligns view vector v to +Z axis"]

        P2 --> BP
        P3 --> BP
        P1 --> HEAD
        HEAD --> CYCLO

        P_OBJ["Relative 3D Objects<br/>P'_obj = s * R_cyclo * (P_cam - t_pose)"]
        P_POSE["Normalized Pose (15 joints)<br/>P'_pose = s * R_cyclo * (P_pose - t_pose)"]

        BP --> P_OBJ
        CYCLO --> P_OBJ
        P1 --> P_POSE
        CYCLO --> P_POSE
    end

    subgraph ENC["Stage 3: D³ Positional Encoding"]
        D3_OBJ["D³ Object Encoding<br/>dir(128D) + dist(128D) -> (B, N_obj, 256)"]
        D3_POSE["D³ Pose Encoding<br/>15 joints x [dir(6D) + dist(4D)] = 150D"]
        VIEW_ENC["View Prior Encoding<br/>gamma_view(v') -> 106D"]

        P_OBJ --> D3_OBJ
        P_POSE --> D3_POSE

        SUBJ_TOK["Subject Token E_subject<br/>E_view (+) E_pose -> (B, 1, 256)"]
        D3_POSE --> SUBJ_TOK
        VIEW_ENC --> SUBJ_TOK
    end

    subgraph TRANS["Stage 4: Gaze-Biased Transformer"]
        ENC_L["Object Encoder (3 layers, 2 heads, FFN 512)<br/>Self-attention over E_object"]
        BIAS["Gaze-Cone Bias<br/>B_i = cos(v, P'_obj,i)"]
        DEC_L["Gaze Decoder (3 layers, 2 heads, FFN 512)<br/>Cross-attention: Q=E_subject, K/V=F_object"]
        MLP["Residual Gaze Head<br/>MLP(256 -> 512 -> ReLU -> 3)"]

        D3_OBJ --> ENC_L
        ENC_L --> DEC_L
        SUBJ_TOK --> DEC_L
        BIAS --> DEC_L
        DEC_L --> MLP
        MLP --> G_EGO["Egocentric Residual Gaze g' in R^3"]
    end

    subgraph OUT["Stage 5: Reconstruction & Rendering"]
        INV["Inverse Rotation<br/>g = R_cyclo^T * g' + v;  g = g / ||g||"]
        PROJ["Pinhole Ray Projection<br/>P_end = t_head + alpha * g -> (u_end, v_end)"]

        G_EGO --> INV
        CYCLO --> INV
        INV --> PROJ
    end
```

---

## 3. Methodology and Mathematical Formulation

### Component Attribution

Following Section 3.1 and Section 3.4 of the paper, pretrained perception models are kept frozen while all geometry transformations, positional encodings, transformer layers, and tracking logic are implemented in this repository.

| Component | Source | Role | File(s) |
|---|---|---|---|
| **3D Human Pose** | Pretrained `MeTRAbs` (`smpl+head_30`) | Extracts 30 3D/2D joints and bounding boxes | [`scripts/run_metrabs.py`](scripts/run_metrabs.py) |
| **Monocular Depth** | Pretrained `ZoeDepth` | Estimates dense depth map $D \in \mathbb{R}^{H \times W}$ | [`preprocessing/depth/run_zoedepth.py`](preprocessing/depth/run_zoedepth.py) |
| **Object Segmentation** | Pretrained `MobileSAM` | Generates candidate region masks (`mobile_sam.pt`) | [`scripts/run_object_segmentation.py`](scripts/run_object_segmentation.py) |
| **View Prior ($f_{\text{view}}$)** | Pretrained `GAFA` / 3D skull normal | Computes initial coarse direction $v \in \mathbb{S}^2$ | [`ga3ce/models/view_estimator.py`](ga3ce/models/view_estimator.py), [`ga3ce/models/robust_view_estimator.py`](ga3ce/models/robust_view_estimator.py) |
| **3D Backprojection** | Custom | Pinhole projection and subject-relative object alignment | [`preprocessing/backprojection/depth_backprojection.py`](preprocessing/backprojection/depth_backprojection.py), [`scripts/build_3d_context.py`](scripts/build_3d_context.py) |
| **Pose Normalization** | Custom | Joint selection (15 joints), scaling, and cyclotorsion matrix | [`preprocessing/pose/pose_normalization.py`](preprocessing/pose/pose_normalization.py) |
| **$D^3$ Encoding** | Custom | Direction/distance Fourier decomposition and token assembly | [`ga3ce/positional_encoding/exact_d3_encoding.py`](ga3ce/positional_encoding/exact_d3_encoding.py), [`ga3ce/features/feature_builder.py`](ga3ce/features/feature_builder.py) |
| **GA3CE Transformer** | Custom | 3-layer encoder/decoder, gaze-cone bias, and gaze reconstruction | [`ga3ce/transformer/gaze_transformer.py`](ga3ce/transformer/gaze_transformer.py), [`ga3ce/models/ga3ce_model.py`](ga3ce/models/ga3ce_model.py) |
| **Visualization & Live Tracking** | Custom | 3D-to-2D arrow projection, hybrid tracker, EMA temporal filter | [`ga3ce/visualization/gaze_renderer.py`](ga3ce/visualization/gaze_renderer.py), [`scripts/demo_webcam_ga3ce.py`](scripts/demo_webcam_ga3ce.py) |

### Key Equations Implemented

1. **Pinhole Camera Backprojection:**
   Given representative mask pixel $(u, v)$ (median mask location), median valid depth $Z$, and intrinsics $K$:
   $$X = \frac{(u - c_x) \cdot Z}{f_x}, \quad Y = \frac{(v - c_y) \cdot Z}{f_y}, \quad Z = \text{median}(D[M_i])$$

2. **Cyclotorsion Rotation ($R_{\text{cyclo}}$):**
   Rotates the coordinate frame to align view vector $v = [v_x, v_y, v_z]^T$ with $[0, 0, 1]^T$ while keeping $Z$-axis roll $\psi = 0$ (Supplementary Section A.4):
   $$\phi = \text{atan2}(-v_x, v_z), \quad \theta = \text{atan2}(v_y, v_z \cos\phi - v_x \sin\phi), \quad R_{\text{cyclo}} = R_x(\theta) R_y(\phi)$$

3. **Subject-Centric Normalization:**
   Using head keypoints $\{24, \dots, 29\}$ for $t_{\text{pose}}$ and head width $\|P_{24} - P_{28}\|$ for scale $s$:
   $$P'_{\text{pose}} = s \cdot R_{\text{cyclo}}(P_{\text{pose}} - t_{\text{pose}}), \quad P'_{\text{object}} = s \cdot R_{\text{cyclo}}(P_{\text{obj}}^{\text{cam}} - t_{\text{pose}})$$

4. **$D^3$ Positional Encoding (Supplementary Section B.1):**
   $$\tilde{\gamma}(p) = \gamma_{\text{dir}}\left(\frac{p}{\|p\|}\right) \oplus \gamma_{\text{dist}}(\|p\|)$$
   - **Pose ($P'_{\text{pose}}$):** $C_{\text{dir}} = 6, C_{\text{dist}} = 4 \implies 10\text{D per joint} \times 15\text{ joints} = 150\text{D}$
   - **View Prior ($v'$):** $C_{\text{gaze}} = 106\text{D} \implies E_{\text{subject}} = E_{\text{view}} \oplus E_{\text{pose}} \in \mathbb{R}^{256}$
   - **Objects ($P'_{\text{object}}$):** $C_{\text{dir}} = 128, C_{\text{dist}} = 128 \implies E_{\text{object}} \in \mathbb{R}^{N_{\text{obj}} \times 256}$

5. **Gaze-Cone Cross-Attention & Camera-Space Recovery:**
   $$B_i = \frac{v \cdot p'_i}{\|v\|\|p'_i\|}, \quad \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + B\right) V, \quad g = \frac{R_{\text{cyclo}}^T g' + v}{\|R_{\text{cyclo}}^T g' + v\|}$$

Full mathematical details are documented in [`docs/PIPELINE_AND_MATH.md`](docs/PIPELINE_AND_MATH.md).

---

## 4. Real-Time Webcam Demo

The live demo in [`scripts/demo_webcam_ga3ce.py`](scripts/demo_webcam_ga3ce.py) adapts the pipeline for interactive webcam inference on CUDA:

| Module | Behavior | Purpose |
|---|---|---|
| [`HybridFarCloseTracker`](ga3ce/tracking/hybrid_tracker.py) | Runs `MediaPipe FaceMesh` at close range (`< 1.5 m`) and falls back to full-body `MediaPipe Pose` at long range (`>= 1.5 m`) | Maintains tracking both at a desk and across a room |
| Iris Offset Estimation | Uses refined iris landmarks (`468`, `473`) relative to eye corners (`33/133`, `263/362`) | Captures sideways eye glances when the head stays stationary |
| Multi-Person Support | Tracks up to 4 subjects per frame with distinct overlay colors | Supports multi-user scenes in real time |
| [`TemporalGazeFilter`](ga3ce/tracking/temporal_filter.py) | Exponential Moving Average ($\alpha = 0.35$) on output unit vectors | Reduces frame-to-frame prediction jitter |
| [`gaze_renderer.py`](ga3ce/visualization/gaze_renderer.py) | Projects 3D gaze rays and prints metric depth (`Dist: X.XXm`) above each bounding box | Visualizes 3D direction and distance in real time |

> [!NOTE]
> Because running `MobileSAM` and `ZoeDepth` per frame would drop webcam throughput well below real time, the live demo currently supplies synthetic radial 3D anchor points to the transformer rather than live segmented scene objects.

---

## 5. Environment Setup

The perception backbones require incompatible TensorFlow and PyTorch versions, so the project isolates dependencies across three Conda environments defined in `environment/`:

| Environment | Spec File | Python | Key Dependencies | Purpose |
|---|---|---|---|---|
| `ga3ce` | [`environment/main.yml`](environment/main.yml) | `3.10` | PyTorch `2.6.0` + CUDA `12.4`, OpenCV, NumPy, SciPy | Core GA3CE pipeline, $D^3$, transformer, visualization, tests, webcam demo |
| `ga3ce_metrabs` | [`environment/metrabs.yml`](environment/metrabs.yml) | `3.9` | TensorFlow `2.12.0`, TF Hub, TF-Addons, TF-Graphics | Offline `MeTRAbs` 3D pose extraction |
| `zoedepth` | [`environment/zoedepth.yml`](environment/zoedepth.yml) | `3.9` | PyTorch `1.13.1`, torchvision `0.14.1`, CUDA `11.7` | Offline `ZoeDepth` depth map generation |

<details>
<summary><b>Installation Commands</b></summary>

```powershell
# Clone repository
git clone https://github.com/jay7205/GA3CE-replication.git
cd GA3CE-replication

# Create primary environment
conda env create -f environment/main.yml
conda activate ga3ce
pip install mediapipe timm efficientnet-pytorch pypdf

# Optional: create perception-only environments
conda env create -f environment/metrabs.yml
conda env create -f environment/zoedepth.yml
```

> [!TIP]
> Pretrained checkpoints and external dependency repos (`metrabs/`, `MobileSAM/`, `zoedepth/`, `*.pt`, `*.pth`, `*.ckpt`) are ignored by `.gitignore` and must be placed locally if you re-run raw perception stages. The GAFA appearance prior expects `../dynamic-3d-gaze-from-afar/models/weights/gazenet_GAFA.pth` when using [`view_estimator.py`](ga3ce/models/view_estimator.py).

</details>

---

## 6. Usage and Execution Guide

### 1. Live Webcam 3D Gaze Demo

```powershell
conda activate ga3ce
python scripts/demo_webcam_ga3ce.py
```

- Press **`q`** in the OpenCV window to exit.
- **Operating tips:** Use front-facing lighting (avoid bright windows directly behind you). Close-range desk distances (`0.5 m - 1.0 m`) use iris + facial tracking; standing distances (`1.5 m - 3.5 m`) automatically switch to full-body tracking.

### 2. Single-Frame End-to-End Pipeline

Run from the `(ga3ce)` environment using cached perception files in `data/intermediate/`:

```powershell
conda activate ga3ce

# 1. Backproject object masks and transform into subject-relative 3D space
python scripts/build_3d_context.py

# 2. Validate shapes, finiteness, and intermediate consistency
python scripts/validate_single_frame.py

# 3. Generate D3 object (256D) and subject (256D) features
python scripts/prepare_features.py

# 4. Run GA3CE forward pass and reconstruct camera-space 3D gaze vectors
python scripts/run_inference_single_frame.py

# 5. Project 3D gaze arrows onto the image and save output
python scripts/visualize_gaze_prediction.py
```

Output image is saved to `outputs/gaze_prediction_visualization.jpg`. To inspect any `.npz` intermediate artifact in the terminal:

```powershell
python scripts/inspect_npz.py data/intermediate/single_frame_predictions.npz
```

### 3. Regenerating Raw Perception Outputs (Optional)

```powershell
# Pose extraction (ga3ce_metrabs environment)
conda activate ga3ce_metrabs
python scripts/run_metrabs.py

# Depth estimation (zoedepth environment)
conda activate zoedepth
python preprocessing/depth/run_zoedepth.py

# Object region segmentation (ga3ce environment)
conda activate ga3ce
python scripts/run_object_segmentation.py
```

### 4. Automated Unit Tests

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

---

## 7. Repository Structure

```text
GA3CE-replication/
├── docs/
│   ├── PIPELINE_AND_MATH.md             # End-to-end flowchart and math derivations
│   ├── GA3CE Project Progress Report.md # Engineering progress log
│   ├── implementation_notes.md          # Implementation notes
│   └── replication_specification.md     # Paper architecture specifications
├── environment/
│   ├── main.yml                         # Main PyTorch 2.6 + CUDA 12.4 environment
│   ├── metrabs.yml                      # TensorFlow 2.12 MeTRAbs environment
│   └── zoedepth.yml                     # PyTorch 1.13 ZoeDepth environment
├── ga3ce/
│   ├── features/
│   │   └── feature_builder.py           # Constructs E_subject (256D) and E_object (256D)
│   ├── models/
│   │   ├── ga3ce_model.py               # Unified GA3CE model and inverse gaze recovery
│   │   ├── robust_view_estimator.py     # 3D cranial orientation prior from keypoints
│   │   └── view_estimator.py            # Pretrained GAFA HBNet wrapper
│   ├── positional_encoding/
│   │   ├── d3_encoding.py               # Configurable D3 Fourier encoder
│   │   └── exact_d3_encoding.py         # Paper-exact D3 dimensions (150D pose, 106D view, 256D obj)
│   ├── tracking/
│   │   ├── hybrid_tracker.py            # Hybrid close-iris + far-body tracker
│   │   ├── accurate_tracker.py          # Iris-refined FaceMesh tracker
│   │   ├── multi_person_tracker.py      # Multi-subject FaceMesh tracker
│   │   ├── realtime_tracker.py          # Real-time MediaPipe Pose tracker
│   │   └── temporal_filter.py           # EMA temporal smoother
│   ├── transformer/
│   │   └── gaze_transformer.py          # 3-layer encoder, gaze-biased cross-attention decoder, MLP head
│   └── visualization/
│       └── gaze_renderer.py             # Pinhole 3D-to-2D ray and distance overlay renderer
├── preprocessing/
│   ├── backprojection/
│   │   └── depth_backprojection.py      # Intrinsics validation and pixel-to-3D backprojection
│   ├── depth/
│   │   └── run_zoedepth.py              # ZoeDepth inference script
│   └── pose/
│       ├── pose_normalization.py        # Head centering, scale, and R_cyclo calculation
│       └── head_crop.py                 # 2D head bounding-box cropper from keypoints 24-29
├── scripts/
│   ├── demo_webcam_ga3ce.py             # Real-time multi-person webcam application
│   ├── run_metrabs.py                   # MeTRAbs inference script
│   ├── visualize_metrabs.py             # Pose overlay visualization
│   ├── run_object_segmentation.py       # MobileSAM region mask generator
│   ├── extract_object_context.py        # Region depth statistics extractor
│   ├── build_3d_context.py              # Camera-frame and subject-relative 3D builder
│   ├── validate_single_frame.py         # Integration and shape sanity validator
│   ├── prepare_features.py              # D3 tensor preparation script
│   ├── run_inference_single_frame.py    # Full single-frame forward inference
│   ├── visualize_gaze_prediction.py     # Renders 3D gaze rays onto test image
│   └── inspect_npz.py                   # CLI utility to inspect .npz archives
├── tests/                               # 9 component and integration tests
├── paper/                               # GA3CE CVPR 2025 paper and supplementary PDFs
├── PROJECT_CONTEXT.md                   # Paper hyperparameters and baseline context
└── README.md
```

---

## 8. Benchmarks and Baseline Comparison

> [!WARNING]
> Published paper results and verified baseline numbers are reported separately from this repository's current implementation state. Do not interpret architectural validation outputs as trained benchmark accuracy.

| Method | Dataset | Setting | 3D MAE ↓ | Verification Status |
|---|---|---|---:|---|
| **GAFA Baseline** *(Pretrained)* | GAFA | Front / Back / All | `20.699°` / `23.212°` / `21.690°` | Verified locally on RTX 4060 (`../dynamic-3d-gaze-from-afar`) |
| **GA3CE** *(Published Paper)* | GAFA | Single-Frame (`SSD`) | `19.9°` | Published CVPR 2025 result |
| **GA3CE** *(Published Paper)* | GFIE | Single-Frame (`SD`) | `11.1°` (`12.3°` w/ ZoeDepth) | Published CVPR 2025 result |
| **GA3CE** *(Published Paper)* | CAD-120 | Cross-Dataset (`GFIE -> CAD-120`) | `25.2°` (`15.8°` w/ GFM) | Published CVPR 2025 result |
| **This Repository** | Single Frame + Webcam | Inference & Real-Time Tracking | *Untrained* | Architecture, geometry, 9/9 unit tests, and live demo verified |

---

## 9. Use Cases

- **Human-Robot Interaction (HRI):** Estimating human visual attention across a room without wearable eye-tracking hardware.
- **Retail and Spatial Analytics:** Analyzing where shoppers or visitors look relative to shelves, displays, and physical objects from wide-angle cameras.
- **Assistive Interfaces:** Hands-free attention-aware systems for smart rooms and multi-display setups.
- **Social Interaction Analysis:** Detecting mutual or joint attention between multiple people in unconstrained scenes.
- **Driver and Operator Monitoring:** Combining coarse head orientation and eye deflection across varying seating distances and angles.

---

## 10. Limitations and Further Improvements

1. **Dataset Training Pipeline (`train.py`):**
   - Implement PyTorch dataloaders for **GFIE** (batch size `32`, max `168` objects) and **GAFA** (batch size `64`, max `278` objects) using angular loss $\mathcal{L} = \arccos(g^T g_{\text{GT}})$, AdamW (`lr = 0.0014`, `weight_decay = 0.1`), 4-epoch warmup with cosine decay over 20 epochs, and gradient clipping (`0.1`).
2. **Quantitative Evaluation (`eval.py`):**
   - Evaluate trained GA3CE checkpoints on the GAFA and GFIE test splits to measure 3D and 2D MAE directly against the `21.690°` GAFA baseline and published `19.9°` / `11.1°` targets.
3. **Asynchronous Object Caching in Webcam Mode:**
   - Run `MobileSAM` and `ZoeDepth` on periodic keyframes in a background worker thread so live webcam inference attends to real 3D scene objects instead of synthetic radial anchors.
4. **Camera Calibration:**
   - Replace the default pinhole approximation ($f = \max(H, W)$) in [`scripts/build_3d_context.py`](scripts/build_3d_context.py) and [`scripts/demo_webcam_ga3ce.py`](scripts/demo_webcam_ga3ce.py) with checkerboard-calibrated webcam intrinsics and dataset-provided camera matrices.
5. **Semantic Object Features (Paper Section 3.1):**
   - Concatenate visual-semantic embeddings (e.g., CLIP features) with 3D geometric $D^3$ embeddings so the transformer accounts for object identity alongside 3D position.

---

## References

- Kawana, Y., et al. *GA3CE: Unconstrained 3D Gaze Estimation with Gaze-Aware 3D Context Encoding.* CVPR 2025.
- Nonaka, S., Nobuhara, S., & Nishino, K. *Dynamic 3D Gaze from Afar: Deep Gaze Estimation from Temporal Eye-Head-Body Coordination.* CVPR 2022.
- Sarandi, I., et al. *MeTRAbs: Metric-Scale Truncation-Robust Heatmaps for Absolute 3D Human Pose Estimation.* IEEE TBIOM 2021.
- Bhat, S. F., et al. *ZoeDepth: Zero-shot Transfer by Combining Relative and Metric Depth.* arXiv 2023.
- Zhang, C., et al. *Faster Segment Anything: Towards Lightweight SAM for Mobile Applications (MobileSAM).* arXiv 2023.
