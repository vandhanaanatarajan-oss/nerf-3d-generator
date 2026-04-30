# 🌐 NeRF-Based 3D Scene Generator
### ECS7022P Computational Creativity — Vandhana Natarajan Chitra

A from-scratch implementation of **Neural Radiance Fields (NeRF)** that learns to synthesise novel 3D views of a synthetic scene — complete with an interactive creator UI, procedural L-system scenes, and animated GIF exports.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vandhanaanatarajan-oss/nerf-3d-generator/blob/main/nerf_3d_generator.ipynb)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Pipeline](#pipeline)
- [Model Architecture](#model-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Outputs](#outputs)
- [Results](#results)
- [Key Parameters](#key-parameters)
- [References](#references)

---

## Overview

This project builds a complete NeRF pipeline from the ground up in PyTorch, trained entirely on a **procedurally generated synthetic scene** — no external dataset required. It demonstrates:

- Custom ray-casting renderer as a synthetic data source
- Positional encoding + 8-layer MLP with skip connections
- Volume rendering via differentiable alpha compositing
- Novel view synthesis evaluated with PSNR & SSIM
- Procedural L-system scene generation
- Interactive GIF creator with ipywidgets

---

## Project Structure

```
nerf-3d-generator/
│
├── nerf_3d_generator_.ipynb     # Full pipeline notebook
├── README.md                    # This file
├── .gitignore
│
└── outputs/                     # Generated after running notebook
    ├── orbit.gif                # 360° orbit animation
    ├── spiral.gif               # Spiral flythrough
    ├── lsystem_orbit.gif        # Procedural plant orbit
    ├── depth_output.png         # RGB + depth map visualisation
    ├── comparison.png           # GT vs NeRF vs error maps
    ├── training_curves.png      # Loss & PSNR over training
    ├── eval_metrics.png         # Per-view PSNR & SSIM bars
    └── lsystem.png              # L-system multi-view render
```

---

## Pipeline

```
Synthetic Ray-caster
(spheres + ground plane)
        │
        ▼
 Training Dataset
 (80 views, random poses)
        │
        ▼
  Ray Generation
  (get_rays → sample_pts)
        │
        ▼
  NeRF MLP Forward
  (PosEnc → 8-layer net → σ, RGB)
        │
        ▼
  Volume Rendering
  (alpha compositing)
        │
        ▼
  MSE Loss ← Ground Truth Pixels
        │
        ▼
  Adam + Cosine LR (5 000 iters)
        │
        ▼
  Evaluation (PSNR, SSIM)
  + GIF / Depth Map Outputs
```

---

## Model Architecture

### Positional Encoding (`PosEnc`)
Maps low-dimensional coordinates to a high-frequency representation:

```
x → [x, sin(2⁰πx), cos(2⁰πx), ..., sin(2^(L-1)πx), cos(2^(L-1)πx)]
```
- `L=10` for position (3D → 63D)
- `L=4` for view direction (3D → 27D)

### NeRF MLP
```
Input: 3D position (63D after encoding) + view direction (27D after encoding)

Layer 0–3  → Linear(63, 256) → ReLU   ×4
Layer 4    → Linear(256+63, 256) → ReLU   ← skip connection
Layer 5–7  → Linear(256, 256) → ReLU   ×3
              ├─ sigma_out → Linear(256, 1) → Softplus  →  density σ
              └─ feat_out  → Linear(256, 256)
                   └─ colour_net → Linear(256+27, 128) → ReLU
                        └─ rgb_out → Linear(128, 3) → Sigmoid  →  RGB

Total parameters: ~593,000
```

### Volume Rendering
Integrates density and colour along each ray using the standard NeRF quadrature:

```
C(r) = Σ Tᵢ (1 − exp(−σᵢδᵢ)) cᵢ
where Tᵢ = exp(−Σⱼ<ᵢ σⱼδⱼ)
```

---

## Installation

> ☁️ Designed for **Google Colab** with a GPU runtime. No dataset download needed.

### Requirements

```bash
pip install imageio imageio-ffmpeg scikit-image torch torchvision ipywidgets
```

All dependencies are installed automatically in the first notebook cell.

### Google Colab (Recommended)

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. **File → Upload Notebook** → select `nerf_3d_generator_.ipynb`
3. **Runtime → Change runtime type → T4 GPU**
4. **Runtime → Run all**

The scene is generated procedurally — no external files needed.

---

## Usage

Run cells in sequence:

| Step | Section | Description |
|------|---------|-------------|
| 1 | Build Synthetic Scene | Ray-casts 3 coloured spheres + ground plane; generates 80 train / 20 val / 20 test views |
| 2 | NeRF Model | Defines `PosEnc` + `NeRF` MLP + volume rendering helpers |
| 3 | Training | 5 000 Adam steps on random ray batches; logs val PSNR every 500 iters |
| 4 | Evaluation | PSNR & SSIM on 20 test views; GT vs NeRF vs error grid |
| 5 | Generate Artefacts | Renders `orbit.gif`, `spiral.gif`, depth maps |
| 6 | Creator UI | ipywidgets panel — pick colours, camera path, FPS; download custom GIFs |
| 7 | L-system | Procedural plant scene via L-system → sphere primitives |

### Interactive Creator UI (Step 6)

The notebook ships a no-code GUI that lets you:

| Control | Options |
|---------|---------|
| 🎨 Sphere colours | Colour picker for all 3 spheres |
| 🎥 Camera path | Orbit / Spiral / Zoom |
| ⚙️ Elevation & radius | Sliders |
| 🎞️ FPS & frame count | Sliders (4–20 fps, 12–48 frames) |
| 🤖 Renderer | Fast ray-caster **or** trained NeRF |
| ⬇️ Download | Saves `my_artefact.gif` to local machine |

---

## Outputs

| File | Description |
|------|-------------|
| `orbit.gif` | 36-frame 360° orbit at elevation 60° |
| `spiral.gif` | 48-frame spiralling flythrough |
| `lsystem_orbit.gif` | Orbit around a procedural L-system plant |
| `depth_output.png` | RGB, depth map (plasma), and depth-tinted render |
| `comparison.png` | Ground truth / NeRF render / absolute error — 5 views |
| `training_curves.png` | MSE loss (log scale) + validation PSNR curve |
| `eval_metrics.png` | Per-view PSNR & SSIM bar charts on test set |
| `lsystem.png` | L-system scene from 3 camera angles |

---

## Results

| Metric | Value |
|--------|-------|
| Test PSNR | — dB |
| Test SSIM | — |
| Model parameters | ~593,000 |
| Training views | 80 |
| Validation views | 20 |
| Test views | 20 |
| Training iterations | 5,000 |

> Run the notebook to populate PSNR / SSIM values. Expected range on this scene: **25–32 dB** PSNR.

---

## Key Parameters

```python
# Rendering
H, W, FOCAL   = 64, 64, 55.0   # Image resolution & focal length

# NeRF encoding
L_POS         = 10              # Positional encoding frequencies (xyz)
L_DIR         = 4               # Positional encoding frequencies (direction)
WIDTH         = 256             # MLP hidden layer width

# Ray sampling
NEAR, FAR     = 1.5, 4.5        # Near/far bounds along ray
N_SAMPLES     = 64              # Points sampled per ray

# Training
ITERS         = 5000
LR            = 5e-4            # Adam learning rate
BATCH         = 512             # Rays per gradient step
SEED          = 0               # Global reproducibility seed
```

---

## References

- Mildenhall et al. (2020). *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis.* ECCV 2020. [[arXiv:2003.08934]](https://arxiv.org/abs/2003.08934)
- Tancik et al. (2020). *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains.* NeurIPS 2020. [[arXiv:2006.10739]](https://arxiv.org/abs/2006.10739)
- Lindenmayer, A. (1968). *Mathematical models for cellular interaction in development.* Journal of Theoretical Biology, 18(3), 280–299.
- PyTorch: [pytorch.org](https://pytorch.org)
- imageio: [imageio.readthedocs.io](https://imageio.readthedocs.io)

---

## Author

**Vandhana Natarajan Chitra**  
ECS7022P — Computational Creativity  
Queen Mary University of London
