# No TPU Left Behind: Retrofitting Side-Channel Protection into Edge TPUs

This repository contains the artifacts for the paper titled "No TPU Left Behind: Retrofitting Side-Channel Protection into Edge TPUs," submitted to th 40th Annual Conference on Neural Information Processing Systems (NeurIPS 2026). The artifacts provided here allow for independent verification of our main experimental results on training, deploying, and evaluating side-channel defenses on Google Coral Edge TPU devices.

This paper presents the first defense against side-channel-based parameter extraction retrofitted to Edge TPUs without changes to hardware or ISA. The defense shuffles model parameters at every inference using a novel training strategy that generates multiple dissimilar parameter versions per layer, enforced by a divergence regularization term. Leakage reduction is evaluated with Test Vector Leakage Assessment (TVLA).

---

## 1. Training

### Scripts
| Script | Description |
|--------|-------------|
| `tpu_training_scripts/baseline_representative_models.py` | Trains a standard (undefended) MLP or CNN on MNIST / CIFAR-10 / CIFAR-100. Produces a TFLite model suitable for Edge TPU compilation. Used to establish the accuracy baseline. |
| `tpu_training_scripts/defense_representative_models.py` | Trains an MLP or CNN with the stochastic multi-path defense. Each layer is trained to produce `N` dissimilar parameter versions; divergence between versions is enforced by `lambda_div`. At inference the TPU randomly selects one version per layer, shuffling the power signature. |
| `tpu_training_scripts/baseline_EfficientNet.py` | Trains an undefended EfficientNet-EdgeTPU-S model. Implements the full 6-stage architecture with fused and standard MBConv blocks matching the Edge TPU op-set. |
| `tpu_training_scripts/defense_EfficientNet.py` | Trains EfficientNet-EdgeTPU-S with the stochastic defense applied to the two most leaky convolutional layers (Stem Conv2D and Stage 1 Block 1 Fused Conv2D). Remaining layers are undefended standard layers. |

### Arguments

**Baseline representative models**
- `--arch`: `mlp` or `cnn`
- `--dataset`: `mnist` | `cifar10` | `cifar100`
- `--model`: depth — `2` (1 hidden layer), `3` (2 hidden layers), etc. (MLP only)

**Defense representative models** (same as above, plus)
- `--num_paths`: number of parameter versions per layer (e.g. `2`)
- `--lambda_div`: divergence regularization strength (e.g. `0.3`)

**Defense EfficientNet** (no `--arch`/`--dataset`; adds)
- `--epochs`, `--batch_size`, `--lr`, `--resolution`

### Examples
```bash
# Baseline MNIST MLP (784→100→10)
python tpu_training_scripts/baseline_representative_models.py --arch mlp --model 2 --dataset mnist

# Defense MNIST MLP, 2 versions, lambda=0.3
python tpu_training_scripts/defense_representative_models.py --arch mlp --model 2 --dataset mnist --num_paths 2 --lambda_div 0.3

# Baseline CIFAR-10 CNN
python tpu_training_scripts/baseline_representative_models.py --arch cnn --dataset cifar10

# Defense CIFAR-10 CNN
python tpu_training_scripts/defense_representative_models.py --arch cnn --dataset cifar10 --num_paths 2 --lambda_div 0.3

# Defense EfficientNet
python tpu_training_scripts/defense_EfficientNet.py --num_paths 2 --lambda_div 0.3 --epochs 30
```

### Dependencies & Environment Setup

> **Training-only** (no Edge TPU compilation): Python 3.12, Linux or Windows.
> ```
> pip install tensorflow==2.20.0 numpy==2.3.5 matplotlib==3.10.7
> ```

> **Training + Edge TPU compilation**: requires a Linux environment (WSL2 or remote GPU server). TF 2.13 supports Python 3.8–3.11 only — use **Python 3.10**.

**One-time system setup (Linux terminal only):**
```bash
# Python 3.10
sudo apt-get install -y python3.10 python3.10-venv python3.10-dev

# Edge TPU compiler (see https://coral.ai/docs/edgetpu/compiler/)
curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo apt-key add -
echo "deb https://packages.cloud.google.com/apt coral-edgetpu-stable main" | sudo tee /etc/apt/sources.list.d/coral-edgetpu.list
sudo apt-get update && sudo apt-get install -y edgetpu-compiler
```

**Project virtual environment:**
```bash
python3.10 -m venv edge_tpu_venv
source edge_tpu_venv/bin/activate
pip install --upgrade pip
pip install tensorflow==2.13.1 matplotlib "numpy==1.24.3"
```

### Paper Configurations
The exact configurations used in the paper experiments are:

| Model | Config | `--num_paths` | `--lambda_div` |
|-------|--------|--------------|----------------|
| MNIST MLP (784–100–10) | Both dense layers defended | 2–8 | 0.3 |
| CIFAR-10 CNN | All conv + dense layers defended | 2 | 60 |
| EfficientNet-EdgeTPU-S | First 2 conv layers only | 3 | 0.3 |

> **Note on quantization:** After training, scripts automatically export to TFLite, apply 8-bit quantization with representative training samples, and invoke the Edge TPU compiler. The compiled `_edgetpu.tflite` binary is the artifact deployed on the board.

### Outputs
- Training log: `training_log_[dataset]_[arch].txt`
- Compiled [Edge TPU](https://coral.ai/docs/edgetpu/compiler/) binary: `[dataset]_tflite_models/.../..._model_quant_edgetpu.tflite`

---

## Pre-trained Models

Ready-to-deploy compiled `.tflite` models used in the paper are provided in `tpu_trained_models/`:

| Folder | Models |
|--------|--------|
| `tpu_trained_models/MNIST_MLP_784_100_10/` | Baseline + defense V=2 through V=8 (λ=0.3) |
| `tpu_trained_models/CIFAR10_CNN/` | Baseline + defense V=2, λ=60 |
| `tpu_trained_models/EfficientNet/` | Baseline + defense V=3 |

These models can be used directly with the inference and trace collection scripts (Section 2) without re-running training.

---

## 2. TPU Inference & Trace Collection

Two scripts run on **different machines**:

| Script | Runs on | Description |
|--------|---------|-------------|
| `tpu_inference_trace_acquisition_scripts/tpu_inference_auto.py` | **[Mendel Linux](https://coral.ai/docs/dev-board/get-started/)** (Edge TPU board) | Listens over UART for model-select and inference commands from the host. Loads the specified `.tflite` model via [PyCoral](https://coral.ai/docs/reference/py/), runs inference, and for stochastic (`s_lw`) models randomly selects parameter versions per layer and reports the chosen indices (`R-values`) back to the host for debug purposes only. |
| `tpu_inference_trace_acquisition_scripts/tpu_inference_trace_collect_auto.py` | **Windows host** (with Riscure Inspector) | Drives the Riscure Inspector acquisition pipeline. Sends input images to the TPU over serial, synchronises with the PicoScope 6000E trigger, and writes collected power traces to `.trs` files — one file per `MODEL_DESCRIPTOR` entry. |

### USER SETTINGS — host script (`tpu_inference_trace_collect_auto.py`)
Edit the block near the top of the file:
- `COM_PORT`: serial port to TPU (e.g. `"COM6"`)
- `BAUDRATE`: `115200`
- `NUMBER_OF_TRACES`: traces to collect per model
- `NUMBER_OF_SAMPLES` / `SAMPLE_FREQUENCY`: oscilloscope capture window
- `TRIGGER_DELAY_S`: pre/post-trigger offset in seconds — negative = pre-trigger; large-input models (e.g. EfficientNet 224×224×3) need a positive delay (~48 ms)
- `MODEL_DESCRIPTOR`: list of models to measure; each entry sets the `.tflite` path, security variant (`ns_bl` / `s_lw`), and input mode

**Input modes:**
- `tvla_fvr` — TVLA fixed-vs-random
- `repeat_single` — same image on every inference
- `repeat_half_half` — alternating all-zeros / all-ones

### Dependencies
- Windows host: `riscure.inspector`, `pyserial`, Keysight Inspector SCA 2025.12 (formerly Riscure Inspector)
- TPU board: [`pycoral`](https://coral.ai/docs/reference/py/), `periphery`, `numpy` ([Mendel Linux](https://coral.ai/docs/dev-board/get-started/) on [Google Coral Dev Board](https://coral.ai/products/dev-board/))

### Procedure

> **Note:** The steps below describe one tested approach. Other workflows may work.

1. **Transfer models** — SCP compiled `_edgetpu.tflite` files from Windows to the TPU board:
   ```powershell
   # Verify connectivity (below is example IP address of the Coral Devboard)
   ping 152.14.96.166
   # Create directories on board
   ssh mendel@152.14.96.166 "mkdir -p ~/trainingDefence/tpu_models/ns_bl/"
   # Copy model
   scp .\ns_bl\mnist_baseline_..._edgetpu.tflite mendel@152.14.96.166:~/trainingDefence/tpu_models/ns_bl/
   ```
   Default credentials: user `mendel`, password `mendel`.

2. **Start the TPU runner** — In **MobaXterm** or equivalent, open an SSH session to the board and run the inference script:
   ```bash
   python3 tpu_inference_auto.py
   ```

3. **Close the shared/typing terminal** — The Mendel Linux environment has a shared terminal used for typing; **close it before starting trace collection** to avoid UART conflicts.

4. **Open Inspector** — Launch the Riscure Inspector GUI on the Windows host and ensure the PicoScope 6000E acquisition pipeline is configured and armed.

5. **Run the host script** — Edit USER SETTINGS, then:
   ```powershell
   python tpu_inference_trace_acquisition_scripts\tpu_inference_trace_collect_auto.py
   ```
   One `.trs` trace file is written per `MODEL_DESCRIPTOR` entry.

---

## 3. Trace Post-Processing

| Script | Description |
|--------|-------------|
| `sca_post_processing_scripts/sca_post_proc_static_align_tvla.py` | Takes raw `.trs` trace files, applies static alignment based on manual entry of the alignment parameters, then runs a TVLA T-test to quantify leakage between fixed and random input sets. Outputs aligned waveform and TVLA result TRS files. |
| `sca_post_processing_scripts/sca_post_proc_average_plot.py` | Standalone plotting script — reads already-aligned waveform TRS and TVLA result TRS files abd generates mean trace and TVLA window figures per descriptor entry. |

### USER SETTINGS
Edit at the top of each script:
- `TRS_DIR_MAIN`: path to the directory containing `.trs` trace files
- `TRS_DESCRIPTOR`: list of descriptor entries — each specifies the input TRS file, whether to run alignment and/or TVLA, and alignment parameters (window position, shift max, threshold, etc.)

### Dependencies
```
pip install trsfile
```
[Keysight Inspector SCA 2025.12](http://localhost:59000/inspector-pydocs/index.html) must be installed (provides `riscure.inspector`). Note: the software was formerly branded as Riscure Inspector; both names refer to the same tool.

### Procedure

> **Note:** The steps below describe one tested approach. Other workflows may work.

1. Set `TRS_DIR_MAIN` to your local `.trs` directory.
2. **Alignment + TVLA** (`sca_post_proc_static_align_tvla.py`): configure each descriptor entry with the alignment window and TVLA settings, then run. The script outputs aligned and TVLA result TRS files.
3. **Plotting** (`sca_post_proc_average_plot.py`): point descriptors to pre-aligned waveform and TVLA TRS files, then run. Generates mean trace and TVLA plot figures.

> The standard TVLA leakage detection threshold used in the paper is **|t| ≥ 4.5**. Samples below this threshold are considered non-leaking.

> The Keysight Inspector GUI may need to be open during post-processing (Inspector operations are invoked programmatically via its Python API).

A sample trace set is provided in `sca_post_processing_scripts/sample_trace/` for reference.
