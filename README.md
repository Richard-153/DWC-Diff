# DWC-Diff

This repository provides the research code for **DWC-Diff**, a dual-wavelet conditioned diffusion framework for blind-pixel compensation in infrared focal plane arrays (IRFPAs). The method combines latent diffusion with wavelet-domain conditioning and pixel-domain refinement to suppress defective sensor responses while preserving local thermal structures and radiometric continuity.

The implementation contains four main components:

1. **Forward high-frequency injection** extracts one-level Haar wavelet detail components from the degraded observation and injects them into the conditional diffusion process.
2. **Conditional latent diffusion** restores the infrared image using concatenated latent and wavelet conditions.
3. **Pixel-domain refinement** recovers local structures and high-frequency details after latent decoding.
4. **Feedback wavelet projection** optionally corrects the sampling trajectory during the final DDIM steps.

This release is intended for academic reference, code inspection, and independent re-implementation of the method described in the accompanying manuscript.

## Repository Structure

```text
DWC-Diff-main/
|-- DWC-Diff/
|   |-- configs.yml              # Data paths, model settings, and train/eval options
|   |-- dataset.py               # Paired infrared-image dataset and data loaders
|   |-- train_diffusion.py       # Training and in-training validation
|   |-- eval_diffusion.py        # Restoration and PSNR evaluation
|   |-- models/
|   |   |-- ddm.py               # Diffusion process, losses, sampling, and checkpoints
|   |   |-- unet.py              # Conditional diffusion UNet
|   |   |-- vae.py               # Wrapper for the official Stable Diffusion VAE
|   |   |-- refiner_unet.py      # Pixel-domain wavelet refiner
|   |   `-- restoration.py       # End-to-end restoration interface
|   `-- utils/
|       |-- config_utils.py       # YAML configuration loader
|       |-- logging.py            # Image and checkpoint I/O
|       |-- metrics.py            # PSNR/SSIM utility functions
|       |-- model_utils.py        # Model and DataParallel helpers
|       |-- optimize.py           # Optimizer construction
|       `-- sampling.py           # DDIM and Haar-wavelet operations
`-- README.md
```

## Environment

A CUDA-enabled GPU is strongly recommended. The code can select CPU automatically, but latent-diffusion training and evaluation on CPU are generally impractical.

Main dependencies:

- Python 3.9 or later
- PyTorch
- torchvision
- NumPy
- Pillow
- PyYAML
- OpenCV Python
- diffusers
- transformers
- accelerate
- safetensors

Install a PyTorch build compatible with your CUDA driver first. The remaining packages can then be installed with:

```bash
pip install numpy pillow pyyaml opencv-python diffusers transformers accelerate safetensors
```

The default configuration uses the official Stable Diffusion VAE `stabilityai/sd-vae-ft-mse`. On first use, `diffusers` downloads this model from Hugging Face unless `vae.sd_official_path` points to a local model directory.

## Data Format

The current data loader requires **paired input and target images**. Each configured split directory must contain an `input/` folder and a `target/` folder:

```text
DATA_ROOT/
|-- train/
|   |-- input/       # Infrared images containing blind-pixel degradation
|   `-- target/      # Corresponding clean reference images
`-- test/
    |-- input/       # Degraded images used for validation or evaluation
    `-- target/      # Paired clean references
```

Set the configuration paths to the split directories themselves:

```yaml
data:
    train_data_dir: /path/to/DATA_ROOT/train
    test_data_dir: /path/to/DATA_ROOT/test
```

### Pairing Rules

Images are paired strictly by filename stem rather than directory order. For example, the following files form a valid pair even if their extensions differ:

```text
train/input/scene_001.png
train/target/scene_001.jpg
```

Important requirements:

- Every input stem must have exactly one corresponding target stem.
- Missing input or target files cause the loader to stop with a pairing error.
- Duplicate stems trigger a warning, and only the first occurrence is retained.
- Keep non-image files out of `input/` and `target/`; every directory entry is passed to Pillow for image decoding.
- Common Pillow-readable formats such as `.png`, `.jpg`, `.jpeg`, and `.bmp` are suitable.
- Input and target images in each pair must have the same spatial dimensions.

The training scripts currently use whole-image loading. Images are not resized. Variable-size samples are dynamically padded to a model-compatible size within each batch and cropped back to their original dimensions when outputs are saved.

Although infrared images may originate as single-channel data, the current full-image pipeline converts both input and target images to RGB and represents each sample as six channels: three conditional-image channels followed by three target-image channels. Pixel values are converted to `[0, 1]` tensors.

### Validation and Evaluation Data

`train_diffusion.py` currently calls the loader with `use_test_as_val=True`, so `data.test_data_dir` is used for in-training validation. `eval_diffusion.py` also reads `data.test_data_dir`.

The current evaluation path is paired: a `target/` image is required even when only restored images are needed. With `evaluation.compute_psnr: true`, the script additionally reports per-image and average PSNR.

## Configuration

Run the scripts from the inner source directory:

```bash
cd DWC-Diff-main/DWC-Diff
```

Before training or evaluation, edit `configs.yml`. The most important fields are:

> **Required:** The checked-in `configs.yml` contains author-local absolute data paths. Replace `data.train_data_dir` and `data.test_data_dir` before running either script.

```yaml
data:
    train_data_dir: /path/to/DATA_ROOT/train
    test_data_dir: /path/to/DATA_ROOT/test
    test_save_dir: ./result/
    val_save_dir: ./validation/
    channels: 3
    num_workers: 4

training:
    batch_size: 1
    n_epochs: 100
    n_iters: 2000000
    snapshot_freq: 1000
    validation_freq: 10000
    resume: ./hf_blend
    seed: 61

sampling:
    batch_size: 1
    sampling_timesteps: 50
    eta: 0.0

vae:
    sd_official_path: stabilityai/sd-vae-ft-mse
    scaling_factor: 0.18215
```

`training.resume` is a **checkpoint base path without the `.pth.tar` suffix**. For example:

```yaml
training:
    resume: ./checkpoints/dwc_diff
```

Training and evaluation will then save or load:

```text
./checkpoints/dwc_diff.pth.tar
```

Create the parent checkpoint directory before training if it does not already exist.

For a locally stored VAE, replace `vae.sd_official_path` with its directory:

```yaml
vae:
    sd_official_path: /path/to/local/sd-vae-ft-mse
```

For routine evaluation, the optional conditioning diagnostic can be disabled to avoid generating extra diagnostic images:

```yaml
sampling:
    condition_sensitivity_test: false
```

## Training

After preparing the paired dataset and updating `configs.yml`, run:

```bash
python train_diffusion.py --config configs.yml
```

The training script:

- trains the conditional diffusion UNet and the optional pixel refiner jointly;
- keeps the official VAE frozen;
- maintains an exponential moving average (EMA) model when enabled;
- validates at `training.validation_freq` intervals;
- saves a checkpoint at step 1 and then every `training.snapshot_freq` steps;
- stops after either `training.n_epochs` or `training.n_iters` is reached.

Validation images and PSNR summaries are written to:

```text
validation/step_<step>/
```

The checkpoint contains the diffusion UNet, optimizer state, optional refiner, and optional EMA weights.

If the file specified by `training.resume` already exists, training resumes from that checkpoint. To start a new run, use a checkpoint base path that does not yet exist.

## Evaluation

Set `training.resume` to the base path of a compatible checkpoint and configure `data.test_data_dir` and `data.test_save_dir`. Then run:

```bash
python eval_diffusion.py --config configs.yml
```

Restored images are saved under:

```text
result/
```

With the default evaluation settings, the script preserves input filenames, crops dynamically padded outputs back to their original sizes, prints per-image PSNR, and reports the average RGB PSNR over the evaluation set.

The architecture-related options in `configs.yml` must match the options used to create the checkpoint. In particular, changing latent/pixel mode, wavelet-conditioning switches, model channels, or refiner settings can make strict checkpoint loading fail.

## Data and Model Availability

Due to laboratory data management, confidentiality, and security regulations, the paired infrared datasets, private real-sensor images, pretrained DWC-Diff weights, and training checkpoints used in the manuscript cannot be publicly released. This repository is therefore provided as a **code-only research release**.

The third-party Stable Diffusion VAE referenced by the default configuration is not distributed in this repository and remains subject to its original license and access terms.

## Maintenance Policy

This repository is released as archival research code accompanying the manuscript. The code is provided as-is for academic use. We may not be able to provide ongoing maintenance, environment debugging, dataset access, or pretrained-weight access.

Issues and pull requests may be reviewed when time permits, but no regular maintenance schedule is planned.

## Contact

For essential questions about this code release, please contact:

```text
yebidaxiong2025@163.com
```
