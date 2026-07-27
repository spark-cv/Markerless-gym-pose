# Markerless 3D Pose Estimation for Sensorless Fitness Equipment

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-red)
![TensorRT](https://img.shields.io/badge/TensorRT-11-green)
![ONNX Runtime](https://img.shields.io/badge/ONNX-Runtime-orange)
![Local LLM](https://img.shields.io/badge/LLM-Ollama%20Qwen2.5-purple)

Replacing laser-sensor hardware on gym machines with **multi-camera 3D human pose
estimation**, so that machines *without* embedded sensors can be supported.
This repo contains a full research/PoC pipeline: multi-view capture → 3D skeleton
reconstruction → model benchmarking → real-time path → automatic exercise
segmentation & recognition.

> Built on top of Meta's [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body)
> (`Fast-SAM-3D-Body`). This README documents the additions/engineering built on top of it.

<p align="center">
  <img src="assets/skeleton_animation.gif" width="55%"><br>
  <em>Full workout reconstructed as a 3D skeleton — skeleton-only, no imagery (privacy-safe).</em>
</p>

<p align="center">
  <img src="assets/skeleton_3d_poses.png" width="92%"><br>
  <em>Sample multi-view-fused 3D poses across the session.</em>
</p>

---

## 1. Motivation

Existing product supports only machines with an Android board + laser distance
sensor. Goal: reproduce the same functionality (occupancy / rep / range-of-motion
signals) on **sensorless machines** using cameras. The gym environment (occlusion by
equipment, seated postures, 5–8 m camera distance) drives every design decision below.

### Background — where this came from

This project is a direct follow-on from an earlier
**[biomechanics research internship](https://github.com/spark-cv/lifestep-internship)**,
where I worked with the *instrumented* version of the same problem: Qualisys optical motion
capture and force plates.

That setup produces excellent data, but only under conditions the equipment dictates —
reflective markers taped to the subject, a calibrated lab volume, and a force plate the
subject has to step on. Part of my work there was surveying measurement systems, and
**markerless analysis kept appearing as the direction the field was moving** precisely
because it removes those constraints.

A gym is the environment where those constraints bite hardest: you cannot mark up every
member, and you cannot put a force plate under every machine. So when 3D human-pose models
became strong enough to be worth testing, the obvious question was whether *calibrated
cameras alone* could recover enough of the same signal to replace the sensor hardware.
That question is this repository.

Three things carried over concretely:

| From the internship | Reused here |
|---|---|
| Multi-camera calibration, world-coordinate fusion, marker-skeleton reconstruction | The same geometry, but with pose-model keypoints instead of physical markers |
| Gait-cycle detection from noisy joint-angle signals — where spectral/phase methods beat hand-tuned thresholds | Exercise-repetition segmentation, which is the same problem with a different periodic movement |
| 3D skeleton visualization | A Matplotlib pitfall — each axis scaled independently, silently distorting the figures — surfaced **here** first; the fix (`set_box_aspect([1,1,1])`) was then back-ported to re-make the internship visualizations |

---

## 2. System Overview

```
3 calibrated cameras (cam104 / cam105 / cam106)
   → lens undistortion (intrinsics-corrected frames)
   → person detection (YOLO11-pose)
   → 2D / 3D pose estimation  (SAM 3D Body  |  RTMPose  |  BodyPose3DNet)
   → world-coordinate fusion  (triangulation / pelvis-aligned merge)
   → skeleton series (per-frame 3D)
   → exercise segmentation + recognition
```

Two operating modes:

| Mode | Model | Use case | Speed |
|------|-------|----------|-------|
| **Precision (offline)** | SAM 3D Body (body path) | analysis, ground-truth reference | ~0.6 FPS |
| **Real-time** | RTMPose ×3-cam triangulation | live occupancy / posture | ~13.6 FPS |

---

## My Contributions (vs. the SAM 3D Body base)

**Base (not mine):** Meta's SAM 3D Body model and its single-image mesh/pose inference
(`sam_3d_body/`). Everything below is built on top of it.

- **Multi-camera 3D reconstruction** — calibrated 3-camera capture, undistortion, and
  world-coordinate fusion (pelvis-aligned shape merge + score-weighted triangulated root).
- **Debugging & root-cause fixes** — traced and fixed a full-path IK bug that corrupted
  mesh depth (verified on Meta's *own* demo sample → switched to the body path); a silent
  undistortion-intrinsics bug; and MHR70 keypoint-index errors.
- **TensorRT 11 acceleration** — ported the DINOv3 backbone + YOLO detector to TensorRT 11
  (strongly-typed FP16); 2.5× backbone speedup; benchmarked end-to-end.
- **Model benchmarking framework** (`pose_compare/`) — designed a multi-view-triangulation
  *pseudo-ground-truth* and compared SAM 3D Body vs. NVIDIA BodyPose3DNet vs. RTMPose
  (MPJPE / PA-MPJPE / multi-view consistency / reprojection error).
- **Real-time pipeline** — RTMPose × 3-camera score-weighted triangulation with reprojection
  outlier rejection, validity gating, and detector box-tracking (~13.6 FPS).
- **Exercise recognition** (`exercise_recog/`) — unsupervised temporal segmentation
  (limb-activity + pelvis-speed + One-Euro filtering), sit-down detection via pelvis height,
  a **few-shot label-based classifier** that *abstains* ("unclassified") instead of guessing,
  and a hybrid local-LLM (Ollama) coaching layer.

*Engineering judgment I want to highlight:* root-causing bugs instead of patching symptoms;
choosing to report **"exercising (unclassified)"** over a confident-but-wrong label; and
diagnosing **data noise** — not the algorithm — as the true accuracy limiter.

---

## 3. Components

### 3.1 Multi-view 3D reconstruction
- `undistort_multi_cam.py` — lens undistortion. **Uses `newCameraMatrix = original K`**
  (not `getOptimalNewCameraMatrix`, which silently changes the effective intrinsics to
  an anisotropic matrix and breaks triangulation).
- `batch_keypoints_series.py` — batched SAM inference over a frame range (model loaded once).
- `merge_skeleton_series.py` — per-frame fusion: align each camera's skeleton to the
  pelvis (shape), merge by mean/median, then place the pelvis via **score-weighted
  triangulation**. This prevents monocular depth error from distorting the merged pose.
- `triangulate_skeleton.py` — DLT triangulation from 2D keypoints.

### 3.2 TensorRT acceleration
- `convert_backbone_tensorrt.py`, `convert_yolo_pose_trt.py`, `build_tensorrt.sh`
- Ported to **TensorRT 11** (removed `EXPLICIT_BATCH` / `BuilderFlag.FP16`;
  uses strongly-typed networks with FP16 ONNX).
- DINOv3 backbone: **160 ms → 64 ms (2.5×)**, output error mean 0.0014.
- Full 3-cam frame: **2338 ms → 1713 ms** (0.43 → 0.58 FPS). Bottleneck shifted from
  backbone to the FP32 decoder.

### 3.3 Model comparison (`pose_compare/`)
Benchmarks three pose estimators against a **multi-view-triangulation pseudo-GT**
(geometrically constrained, validated by ~7 px reprojection error).

- `run_rtmpose_batch.py`, `triangulate_rtmpose_series.py` — RTMPose path (score-weighted
  DLT + reprojection-based outlier rejection + validity gating + detector box tracking).
- `evaluate_vs_gt.py` — MPJPE / PA-MPJPE / root-relative error on 13 common joints.
- `evaluate_consistency.py` — multi-view agreement.
- `bodypose3d_infer.py` — NVIDIA TAO BodyPose3DNet ONNX wrapper (documents the two
  non-obvious preprocessing requirements: **3:4 aspect-preserving crop** and
  **transposed K⁻¹**).

### 3.4 Exercise recognition (`exercise_recog/`)
Unsupervised temporal segmentation + few-shot classification + optional local-LLM coaching.

- `features.py` — joint-angle time series, range-of-motion, rep counting.
- `segment.py` — bout detection: limb-activity + pelvis-speed gating, "vigorous-activity
  overrides walking-gate" rule, **sit-down detection via pelvis height (Z)** to trim
  pre-exercise stretching, One-Euro filtering.
- `one_euro.py` — One-Euro adaptive low-pass filter for jitter suppression.
- `label_classifier.py` + `labels.json` — **few-shot label-based classifier**: stores the
  normalized joint-ROM "signature" of user-labeled exercises and classifies new bouts by
  nearest signature; falls back to *"Exercising (unclassified)"* when uncertain (no wrong
  guesses).
- `llm_feedback.py`, `run.py` — hybrid: fast rule/label classifier + local LLM
  (Ollama `qwen2.5:7b`) for natural-language form feedback, gated by confidence.
- `make_segment_video.py`, `window.py` — overlay video / sliding-window timeline.

---

## 4. Key Results

<p align="center">
  <img src="assets/model_comparison.png" width="95%">
</p>

### Pose accuracy (vs triangulation pseudo-GT, 13 common joints, mm)
| Model | Absolute MPJPE | Root-rel MPJPE | PA-MPJPE (shape) |
|-------|----------------|----------------|------------------|
| SAM 3D Body (body path) | 279 | 64 | **41** |
| BodyPose3DNet (perf) | 1275 | 217 | 129 |

### Multi-view consistency (mean pairwise skeleton distance, mm)
| Model | mean | note |
|-------|------|------|
| SAM 3D Body | **411** | best monocular |
| BodyPose3DNet | 2253 | weak under occlusion |
| RTMPose ×3-cam triangulation | geometric — reprojection ~7 px | adopted for real-time |

### Real-time (RTX 3060, RTMPose balanced, 3-cam, I/O excluded)
- Per-image pose: 5.9 ms (pose) + amortized detection → **13.6 FPS**
- Bone-length stability ±20–35 mm (SAM ±15 mm)

### Exercise recognition (39 s clip)

<p align="center">
  <img src="assets/exercise_segmentation.png" width="88%"><br>
  <em>Automatic bout segmentation: pelvis trajectory (top) and limb-activity signal (bottom); green = detected exercise.</em>
</p>

- 8 exercise bouts auto-segmented, stretching trimmed via pelvis-Z
- Few-shot classification: Pec Deck Fly / Row / Push-up correctly labeled;
  noisy bouts marked *unclassified* rather than mislabeled.

---

## 5. Engineering Notes / Findings

- **SAM full-path IK bug:** the `inference_type="full"` post-process fuses hand
  parameters and re-runs MHR without updating `cam_t`, shrinking/mis-projecting the mesh
  and corrupting depth (verified on Meta's own sample). Use `inference_type="body"`.
- **Background removal ≠ better 3D:** helped BodyPose3DNet's *position* (crop-based
  depth) but not its *pose shape*; hurt SAM (holistic ViT, OOD black background).
- **Data noise is the real limiter:** triangulation jitter (esp. pelvis position) caps
  what any rep/period-detection method can extract; algorithms are validated but need
  cleaner capture or 2D-based rep detection.
- **Honest classification:** the few-shot classifier refuses to guess when signature
  confidence is low — better to report *"exercising"* than a wrong exercise name.

---

## 6. Setup

```bash
conda activate fast_sam_3d_body          # torch 2.5.1+cu124, torchvision 0.20.1+cu124
pip install -r requirements.txt          # project-specific deps (rtmlib, onnxruntime-gpu, ...)
# TensorRT engines (optional, faster SAM/YOLO)
bash build_tensorrt.sh

# Local LLM for coaching (optional)
curl -fsSL https://ollama.com/install.sh | sh
ollama serve & ; ollama pull qwen2.5:7b
```

## 7. Usage

```bash
# 3D skeleton series (SAM, precise)
USE_TRT_BACKBONE=1 python batch_keypoints_series.py --start 1 --end 1184 \
    --output_dir ./output/sam_full --inference_type body
python merge_skeleton_series.py ./output/sam_full

# Real-time path (RTMPose + triangulation)
cd pose_compare
python run_rtmpose_batch.py --mode balanced --det_freq 5 --out_name rtmpose_v2
python triangulate_rtmpose_series.py --run_name rtmpose_v2

# Exercise segmentation + recognition
cd ../exercise_recog
python segment.py sam_full --plot          # detect + classify bouts
python make_segment_video.py sam_full --out demo.mp4
```

## 8. Limitations & Future Work
- Rep counting is still coarse (noise-sensitive).
- Classification needs more labeled exercises for a larger library.
- Real-time deployment: 20 FPS reachable via detector-TRT + 3-cam batched inference.
- Multi-person / machine-ROI matching not yet implemented (single-person assumption).

---

## Repo layout
```
Fast-SAM-3D-Body/
├── batch_keypoints_series.py     # SAM batched inference
├── merge_skeleton_series.py      # multi-view fusion
├── triangulate_skeleton.py
├── undistort_multi_cam.py
├── cam_intrinsics.py
├── convert_*_tensorrt.py         # TRT conversion
├── pose_compare/                 # model benchmarking (SAM / RTMPose / BodyPose3DNet)
└── exercise_recog/               # segmentation + few-shot classification + LLM coaching
```
