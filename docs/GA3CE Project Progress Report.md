# GA3CE Replication — Project Progress Report

## 1. Project Overview

| Item | Details |
|---|---|
| Project Title | GA3CE: Unconstrained 3D Gaze Estimation with Gaze-Aware 3D Context Encoding |
| Reference | CVPR 2025 research paper |
| Project Objective | Develop a system that estimates 3D gaze direction using human pose and surrounding 3D scene context. |
| Implementation Approach | Integrate pretrained vision models, construct spatial representations, and implement the gaze-aware transformer architecture. |
| Programming Framework | Python, PyTorch, TensorFlow, NumPy, OpenCV |
| Development Environment | Windows, Conda, NVIDIA RTX 4060 Laptop GPU |
| Version Control | Git and GitHub |
| Current Status | Perception pipeline implemented; complete gaze-estimation pipeline remains under development. |

## 2. Implementation Progress

| No. | Component                           | Technology / Method                    | Work Completed                                                                                                             | Status                                                                          | Evidence / Output                                      |
| --: | ----------------------------------- | -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- | ------------------------------------------------------ |
|   1 | Project structure                   | Python project architecture            | Created directories for models, preprocessing, scripts, tests, documentation, and environments.                            | Completed                                                                       | Project repository                                     |
|   2 | Human pose estimation               | MeTRAbs                                | Loaded a pretrained model and generated 2D and 3D pose predictions.                                                        | Implemented and tested                                                          | `data/intermediate/metrabs_output.npz`                 |
|   3 | Depth estimation                    | ZoeDepth                               | Generated a dense monocular depth map from the test image.                                                                 | Implemented and tested                                                          | `data/intermediate/depth_output.npz`                   |
|   4 | Object segmentation                 | MobileSAM                              | Generated 70 candidate segmentation regions for the test image.                                                            | Implemented and tested                                                          | `data/intermediate/object_masks.npz`                   |
|   5 | Pose normalization                  | Custom Python utilities                | Implemented pose normalization, selected-joint extraction, scale calculation, and a cyclotorsion-related rotation utility. | Implemented; further geometric verification required                            | `preprocessing/pose/pose_normalization.py`             |
|   6 | Depth backprojection utilities      | NumPy and camera projection equations  | Implemented functions for backprojecting image pixels using depth and camera intrinsics.                                   | Implemented; camera calibration and conventions remain to be verified           | `preprocessing/backprojection/depth_backprojection.py` |
|   7 | Object-context extraction           | Segmentation masks and estimated depth | Extracted representative pixels and region-level depth information.                                                        | Implemented and tested on the sample image                                      | `data/intermediate/object_context.npz`                 |
|   8 | Preliminary 3D context preparation  | Pixel coordinates and depth estimates  | Combined region identifiers, representative pixels, and depth estimates into an intermediate representation.               | Completed as an intermediate stage; calibrated 3D positions not yet established | `data/intermediate/object_context_3d.npz`              |
|   9 | D³ positional encoding              | Custom PyTorch implementation          | Implemented configurable encoding for point direction and distance.                                                        | Implemented; exact paper-specific frequency configuration remains unverified    | `ga3ce/positional_encoding/d3_encoding.py`             |
|  10 | Gaze-aware transformer              | PyTorch                                | Implemented transformer components, gaze-biased cross-attention, padding masks, and a residual gaze-output head.           | Implemented; tests pass with synthetic inputs; not trained                      | `ga3ce/transformer/gaze_transformer.py`                |
|  11 | Component testing                   | Pytest                                 | Created tests for pose processing, backprojection, positional encoding, and transformer behavior.                          | Current tests pass                                                              | `tests/`                                               |
|  12 | Single-frame integration validation | NumPy and Python                       | Loaded saved perception outputs, checked array shapes and numerical validity, and saved prepared intermediate inputs.      | Validation passed                                                               | `scripts/validate_single_frame.py`                     |
|  13 | Documentation and version control   | Markdown, Git, GitHub                  | Added initial source code, tests, documentation, and environment specifications to a separate GitHub repository.           | Initial upload completed                                                        | GitHub repository                                      |

## 3. Current Experimental Results

| Experiment | Observed Result | Interpretation |
|---|---|---|
| Human pose estimation | 2 people detected | MeTRAbs generated pose predictions for both people in the test image. |
| Original 3D pose array | `(2, 30, 3)` | Two people, 30 predicted joints per person, and three coordinates per joint. |
| Normalized pose array | `(2, 15, 3)` | Fifteen selected joints retained per person after normalization. |
| Depth estimation | `(1920, 1080)` | A depth estimate is available for each pixel in the 1080 × 1920 input image. |
| Object segmentation | 70 candidate regions | MobileSAM generated 70 segmentation proposals; these are not necessarily 70 distinct semantic objects. |
| Object-context extraction | 70 regions processed | Representative image coordinates and depth estimates were extracted for the regions. |
| Integration validation | Passed | Saved outputs were loaded and passed the implemented dimension and numerical-validity checks. |
| Positional-encoding tests | Passed | Tested tensor shapes and gradient flow using synthetic inputs. |
| Transformer tests | Passed | Tested output shapes, finite values, padding masks, and gradient flow using synthetic inputs. |
| Actual gaze prediction | Not yet demonstrated | The transformer is not yet integrated with the complete real feature pipeline or trained to produce meaningful predictions. |

## 4. Remaining Work

| No. | Task | Work Required | Priority | Completion Criteria |
|---:|---|---|---|---|
| 1 | Verify coordinate systems | Establish consistent conventions for human pose, depth, object positions, and camera coordinates. | Critical | Coordinate transformations are documented and validated. |
| 2 | Verify camera geometry | Establish suitable camera intrinsics and verify the depth convention used for backprojection. | Critical | Synthetic and real-data geometric checks pass. |
| 3 | Verify D³ configuration | Confirm the positional-encoding frequencies and configuration against the paper or supplementary material. | Critical | Configuration is supported by a verifiable source. |
| 4 | Construct 3D object context | Convert region-level image and depth information into consistent 3D features. | Critical | Valid 3D object-context features are generated. |
| 5 | Integrate model features | Connect real pose, view, and object-context features to the transformer. | Critical | The model accepts real pipeline features with validated shapes and coordinate conventions. |
| 6 | Complete gaze reconstruction | Implement and verify the final transformation from model output to a 3D gaze direction. | Critical | Output is a finite, correctly interpreted 3D gaze vector. |
| 7 | Obtain or train model weights | Establish an appropriate trained checkpoint or implement a documented training procedure. | Critical | Model produces meaningful predictions on appropriate inputs. |
| 8 | Evaluate predictions | Compare gaze predictions with suitable ground-truth data and appropriate metrics. | High | Quantitative evaluation results are reported. |
| 9 | Develop webcam inference | Process live camera frames and display the estimated 3D gaze direction. | High | A working end-to-end webcam demonstration is available. |
| 10 | Performance evaluation | Measure inference latency, throughput, and GPU utilization. | Medium | Runtime measurements and limitations are documented. |
| 11 | Final documentation | Document installation, dependencies, execution, evaluation, and limitations. | High | Another user can reproduce the verified pipeline stages. |

## 5. Current Limitations

| Area | Current Limitation |
|---|---|
| Depth | ZoeDepth produces estimated monocular depth; the current output has not been established as calibrated ground-truth distance. |
| 3D object positions | Current object-context outputs contain representative pixels and depth estimates; calibrated 3D positions have not yet been established. |
| Positional encoding | The implementation is configurable, but the exact paper-specific frequency configuration remains unverified. |
| Transformer | The architecture is implemented and component tests pass, but it is not yet trained or validated as a complete gaze estimator. |
| Gaze reconstruction | Final 3D gaze-vector reconstruction has not been completed and validated. |
| Webcam inference | A complete real-time gaze-estimation demonstration is not yet available. |
| Research evaluation | Quantitative gaze-estimation results against ground truth have not yet been established. |

## 6. Overall Project Assessment

| Category | Assessment |
|---|---|
| Perception pipeline | Implemented and tested on a sample image |
| Preliminary spatial processing | Implemented; geometric verification remains |
| Positional encoding and transformer | Implemented; component tests pass |
| End-to-end gaze estimation | Incomplete |
| Trained prediction capability | Not yet established |
| Webcam demonstration | Pending |
| Quantitative evaluation | Pending |
| Next Milestone | Complete the 3D geometry and feature integration, then implement and validate final gaze prediction |

**Progress assessment:** The perception pipeline and preliminary model components are implemented. The next phase focuses on integrating consistent 3D features with the gaze-aware transformer and completing the final gaze-estimation process. A single overall completion percentage has not yet been measured against a formal milestone plan.