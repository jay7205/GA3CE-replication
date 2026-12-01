# GA3CE: Complete Architecture & Mathematical Pipeline

This document provides the end-to-end flowchart, mathematical formulations, and engineering architecture for our reproduction of **GA3CE: Unconstrained 3D Gaze Estimation with Gaze-Aware 3D Context Encoding (CVPR 2025)**.

---

## 1. High-Level System Flowchart

The system processes raw image/video inputs through three parallel perception backbones, transforms them into an egocentric 3D coordinate space, encodes them with $D^3$ Fourier positional encoding, processes them via a Gaze-Biased Transformer, and reconstructs the metric 3D gaze vector.

```mermaid
flowchart TD
    subgraph IN["Stage 1: Multi-Modal Perception"]
        IMG["RGB Image / Video Frame"]
        P1["MeTRAbs 3D Pose<br/>(smpl+head_30)"]
        P2["ZoeDepth<br/>(Metric Depth Map D)"]
        P3["MobileSAM<br/>(Candidate Instance Masks M_i)"]
        
        IMG --> P1
        IMG --> P2
        IMG --> P3
    end

    subgraph GEO["Stage 2: 3D Geometry & Egocentric Normalization"]
        BP["3D Pinhole Backprojection<br/>(u, v, z) -> P_cam in R^3"]
        CYCLO["Cyclotorsion Rotation<br/>R_cyclo in SO(3)"]
        HEAD["Head Reference Center<br/>t_pose in R^3, Scale s"]
        
        P2 --> BP
        P3 --> BP
        P1 --> HEAD
        HEAD --> CYCLO
        
        P_OBJ["Relative 3D Objects<br/>P'_obj = s*R_cyclo*(P_cam - t_pose)"]
        P_POSE["Normalized Pose Keypoints<br/>P'_pose = s*R_cyclo*(P_pose - t_pose)"]
        
        BP --> P_OBJ
        CYCLO --> P_OBJ
        P1 --> P_POSE
        CYCLO --> P_POSE
    end

    subgraph ENC["Stage 3: D³ Positional Encoding"]
        D3_OBJ["D³ Object Encoding<br/>gamma~(P'_obj) in R^256"]
        D3_POSE["D³ Pose Encoding<br/>15 x 10 = 150D"]
        VIEW_ENC["View Prior Encoding<br/>gamma(v') in R^106"]
        
        P_OBJ --> D3_OBJ
        P_POSE --> D3_POSE
        
        SUBJ_TOK["Subject Token E_subject<br/>E_view (+) E_pose in R^256"]
        D3_POSE --> SUBJ_TOK
        VIEW_ENC --> SUBJ_TOK
    end

    subgraph TRANS["Stage 4: Gaze-Aware Transformer"]
        ENC_L["Transformer Encoder (3 Layers)<br/>Self-Attention on Object Tokens"]
        BIAS["Gaze-Cone Attention Bias<br/>B_i = cos(v, P'_obj)"]
        DEC_L["Transformer Decoder (3 Layers)<br/>Cross-Attention (Query: Subject, Keys: Objects)"]
        HEAD_MLP["Residual Gaze Head<br/>MLP(512, ReLU, 3)"]
        
        D3_OBJ --> ENC_L
        ENC_L --> DEC_L
        SUBJ_TOK --> DEC_L
        BIAS --> DEC_L
        DEC_L --> HEAD_MLP
        HEAD_MLP --> G_EGO["Residual Egocentric Gaze<br/>g' in R^3"]
    end

    subgraph OUT["Stage 5: 3D Vector Reconstruction & Live Display"]
        INV["Inverse Cyclotorsion Reconstruction<br/>g = R_cyclo^T * g' + v<br/>g <- g / ||g||"]
        RENDER["Visual 3D Ray Projector<br/>u, v = K * (P_head + alpha*g)"]
        DISP["Live Display / Visual Output<br/>Green 3D Ray + Distance Badge"]
        
        G_EGO --> INV
        CYCLO --> INV
        INV --> RENDER
        RENDER --> DISP
    end
```

---

## 2. Stage-by-Stage Mathematical Formulations

### Stage 1: Pinhole Camera Backprojection
Given representative pixel coordinates $(u_i, v_i)$ for object mask $M_i$, valid median depth $Z_i$, and camera intrinsics $K$:
$$K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$$

The 3D metric camera coordinates $P_{\text{obj}, i}^{\text{cam}} = [X_i, Y_i, Z_i]^T$ are computed as:
$$X_i = \frac{(u_i - c_x) \cdot Z_i}{f_x}, \quad Y_i = \frac{(v_i - c_y) \cdot Z_i}{f_y}, \quad Z_i = Z_i$$

---

### Stage 2: Head Reference & Egocentric Normalization
From MeTRAbs 30 joints, head keypoints $\mathcal{H} = \{24, 25, 26, 27, 28, 29\}$ define the cranium center and scale:
$$t_{\text{pose}} = \frac{1}{|\mathcal{H}|} \sum_{k \in \mathcal{H}} P_k, \quad s = \frac{1}{\|P_{24} - P_{28}\|}$$

To eliminate perspective distortion and tilt without inducing artificial roll (torsion), the cyclotorsion rotation $R_{\text{cyclo}} = R_x(\theta) R_y(\phi)$ aligns viewing direction $v = [v_x, v_y, v_z]^T$ with the positive $Z$-axis:
$$\phi = \text{atan2}(-v_x, v_z)$$
$$\theta = \text{atan2}(v_y, v_z \cos\phi - v_x \sin\phi)$$

Both pose keypoints and scene objects are mapped into subject-centric egocentric space:
$$P'_{\text{pose}} = s \cdot R_{\text{cyclo}} (P_{\text{pose}} - t_{\text{pose}})$$
$$P'_{\text{object}} = s \cdot R_{\text{cyclo}} (P_{\text{obj}}^{\text{cam}} - t_{\text{pose}})$$

---

### Stage 3: $D^3$ Fourier Positional Encoding
Decomposes any 3D spatial coordinate $p$ into normalized direction $\frac{p}{\|p\|} \in \mathbb{S}^2$ and scalar distance $\|p\| \in \mathbb{R}$:
$$\tilde{\gamma}(p) = \gamma_{\text{dir}}\left(\frac{p}{\|p\|}\right) \oplus \gamma_{\text{dist}}(\|p\|)$$

Using Fourier sinusoidal frequencies $\gamma(x) = [\sin(2^k \pi x), \cos(2^k \pi x)]$:
1. **Pose Embedding**: 
   $$C_{\text{dir}} = 6 \ (1 \text{ band}), \ C_{\text{dist}} = 4 \ (2 \text{ bands}) \implies C_{\text{keypoint}} = 10\text{D}$$
   Across 15 keypoints: $E_{\text{pose}} \in \mathbb{R}^{15 \times 10} = \mathbb{R}^{150}$.
2. **View Direction Embedding**: 
   $$E_{\text{view}} \in \mathbb{R}^{106}$$
3. **Subject Token**: 
   $$E_{\text{subject}} = E_{\text{view}} \oplus E_{\text{pose}} \in \mathbb{R}^{106 + 150} = \mathbb{R}^{256}$$
4. **Object Token**: 
   $$C_{\text{dir}} = 128, \ C_{\text{dist}} = 128 \implies E_{\text{object}} \in \mathbb{R}^{N_{\text{obj}} \times 256}$$

---

### Stage 4: Gaze-Biased Transformer
- **Query ($Q$)**: Subject embedding $E_{\text{subject}} \in \mathbb{R}^{B \times 1 \times 256}$.
- **Keys ($K$) & Values ($V$)**: Encoded object representations $F_{\text{object}} \in \mathbb{R}^{B \times N_{\text{obj}} \times 256}$.
- **Gaze-Cone Attention Bias ($B$)**: Computes cosine similarity between subject view vector $v$ and each object position $p_i'$:
  $$B_i = \frac{v \cdot p_i'}{\|v\| \|p_i'\|}$$
  $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + B\right) V$$

The decoder output is projected by the residual MLP head to produce egocentric residual gaze $g' \in \mathbb{R}^3$.

---

### Stage 5: Final Camera-Space Gaze Reconstruction & Ray Projection
The final 3D gaze vector in the camera frame is reconstructed by inverting the egocentric rotation and adding the directional prior:
$$g = R_{\text{cyclo}}^T g' + v, \quad g \leftarrow \frac{g}{\|g\|}$$

To draw the gaze ray visually on the image frame:
$$P_{\text{target}} = t_{\text{head}} + \alpha \cdot g$$
$$u_{\text{target}} = \frac{f_x \cdot X_{\text{target}}}{Z_{\text{target}}} + c_x, \quad v_{\text{target}} = \frac{f_y \cdot Y_{\text{target}}}{Z_{\text{target}}} + c_y$$
cv2 draws the arrow from $(u_{\text{head}}, v_{\text{head}})$ to $(u_{\text{target}}, v_{\text{target}})$.
