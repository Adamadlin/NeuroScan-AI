# NeuroScan AI

**End-to-end Brain MRI Segmentation & Edge AI Research System**

From training a custom neural network on Apple Silicon to GPU-accelerated inference on NVIDIA Jetson Orin Nano.

Developed by **Adam Adlin — Practical Software Engineer**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![NVIDIA](https://img.shields.io/badge/NVIDIA-Jetson-76B900?style=flat-square&logo=nvidia&logoColor=white)
![TensorRT](https://img.shields.io/badge/TensorRT-FP16-76B900?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=flat-square&logo=react&logoColor=61DAFB)
![Tests](https://img.shields.io/badge/Integration_Tests-9_passed-green?style=flat-square)

> **Research prototype only.** This project is not intended for
> clinical diagnosis, medical decision-making or processing
> personal medical records.

## Application Preview

## Application Preview

<p align="center">
  <img src="docs/final_dash.png" alt="NeuroScan AI Dashboard" width="100%">
</p>

*Interactive MRI segmentation workspace running on NVIDIA
Jetson Orin Nano 8GB with TensorRT-accelerated inference.*

The displayed segmentation is an AI-generated prediction, not
a clinical finding or proof of segmentation accuracy.

## Project Highlights

| Metric | Result |
|---|---:|
| Full research dataset | 3,929 MRI image-mask pairs |
| Patient cohort | 110 |
| Trainable parameters | 1,927,009 |
| Best validation Dice | 0.7905 |
| Held-out test global Dice | 0.3719 |
| TensorRT mean latency | 4.52 ms |
| TensorRT throughput | 226.54 inferences/sec |
| TensorRT engine size | 4.09 MiB |
| Model file size reduction | 44.9% |
| Automated API integration tests | 9/9 passed |

TensorRT latency and throughput were measured using synthetic
inputs with batch size 1. They exclude application-level
processing and communication overhead.

## Overview

NeuroScan AI is a personal research and software engineering
project combining Deep Learning, Computer Vision, GPU
computing, Embedded AI and Full-Stack Development.

The goal was to implement the complete lifecycle of an AI system:

- Dataset exploration and preprocessing
- Custom neural network implementation
- GPU-accelerated training
- Model evaluation and error analysis
- ONNX model serialization
- TensorRT inference optimization
- CUDA memory management
- Embedded GPU deployment
- REST API development
- Interactive frontend development
- Automated integration testing

The neural network is a custom U-Net implemented using PyTorch
without pretrained model weights.

The project distinguishes between two engineering challenges:

1. **Model quality:** How accurately the model generalizes to
   unseen patients.
2. **Deployment quality:** How efficiently and faithfully the
   model runs on embedded GPU hardware.

Successful deployment does not eliminate the limitations
of the trained model.

## System Architecture

```mermaid
flowchart TD
    subgraph MAC["MacBook Pro M4 Pro"]
        A[MRI Dataset] --> B[Data Preprocessing]
        B --> C[Patient-Level Dataset Split]
        C --> D[Custom PyTorch U-Net]
        D --> E[Training and Evaluation]
        E --> F[ONNX Export and Verification]
    end

    subgraph JETSON["NVIDIA Jetson Orin Nano"]
        G[TensorRT FP16-Enabled Engine]
        G --> H[CUDA Runtime]
        H <--> I[FastAPI Backend]
    end

    F -->|Transfer Model and Metadata| G
    I <-->|REST API via SSH Tunnel| J[React Dashboard]
```

The model is trained using Apple Silicon GPU acceleration,
exported to ONNX, and deployed on the NVIDIA Jetson using
a hardware-specific TensorRT engine.

The frontend communicates with the Jetson-hosted backend
through a local SSH tunnel.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Languages | Python, JavaScript |
| Machine Learning | PyTorch |
| Computer Vision | OpenCV, NumPy |
| Neural Network | Custom U-Net |
| Training Acceleration | Apple MPS |
| Model Serialization | ONNX |
| Edge Inference | NVIDIA TensorRT |
| GPU Memory Management | CUDA Runtime, Python ctypes |
| Backend | FastAPI, Uvicorn |
| Frontend | React, Vite |
| Testing | Pytest |
| Version Control | Git, GitHub |
| Development Hardware | MacBook Pro M4 Pro |
| Deployment Hardware | NVIDIA Jetson Orin Nano 8GB |

## Dataset

The project uses the LGG Brain MRI Segmentation dataset
published by Mateusz Buda on Kaggle.

Dataset characteristics:

- 110 patients
- 3,929 MRI image-mask pairs
- 256 × 256 image resolution
- Three MRI modality channels
- Binary FLAIR abnormality segmentation masks

Data was partitioned at the patient level to prevent slices
from the same patient appearing across different splits.

| Dataset | Patients | MRI Slices |
|---|---:|---:|
| Training | 77 | 2,719 |
| Validation | 16 | 621 |
| Testing | 17 | 589 |
| **Total** | **110** | **3,929** |

The dataset combines three MRI modality channels. Displaying
these channels as RGB creates a composite visualization rather
than a conventional grayscale MRI.

## Neural Network Architecture

The custom U-Net contains:

- Three encoder stages
- Three decoder stages
- A 256-channel bottleneck
- Skip connections
- Convolutional layers
- Batch Normalization
- ReLU activation functions
- Binary pixel-level prediction head

### Architecture Dimensions

| Stage | Tensor Shape |
|---|---|
| Input | 3 × 256 × 256 |
| Encoder 1 | 32 × 256 × 256 |
| Encoder 2 | 64 × 128 × 128 |
| Encoder 3 | 128 × 64 × 64 |
| Bottleneck | 256 × 32 × 32 |
| Decoder output | 32 × 256 × 256 |
| Segmentation output | 1 × 256 × 256 |

**Total trainable parameters: 1,927,009**

The network produces a binary segmentation logit for each
pixel. Sigmoid activation and a decision threshold convert
the output into a binary segmentation mask.

## Training Experiments

One of the first challenges encountered was severe
class imbalance.

Only **1.0495% of training pixels** belonged to the annotated
foreground class.

The initial model eventually collapsed into predicting
background almost everywhere, despite decreasing training
and validation loss.

This demonstrated why loss alone was insufficient for
evaluating segmentation performance.

### Model Improvement

The training pipeline was improved using:

- Weighted Binary Cross-Entropy
- Dice Loss
- Validation-based threshold optimization
- Fine-tuning with a reduced learning rate
- Best-checkpoint selection

| Experiment | Best Validation Dice |
|---|---:|
| Baseline BCE + Dice | 0.1083 |
| Weighted BCE + Dice | 0.7599 |
| Threshold optimization | 0.7885 |
| Fine-tuning | **0.7905** |

**Final decision threshold: 0.75**

The decision threshold was selected using validation data,
not the held-out test set.

The Dice coefficient measures spatial overlap between
predicted and reference segmentation masks. It should not
be interpreted as clinical diagnostic accuracy.

## Independent Test Evaluation

The final model was evaluated on 17 held-out patients
containing 589 MRI slices.

These patients were excluded from training and model
selection.

| Metric | Result |
|---|---:|
| Global Dice | 0.3719 |
| Mean Patient Dice | 0.4388 |
| Intersection over Union | 0.2284 |
| Precision | 0.2427 |
| Recall | 0.7948 |

### Generalization Gap

| Evaluation Split | Dice |
|---|---:|
| Validation | 0.7905 |
| Held-out Testing | 0.3719 |
| Absolute Difference | 0.4186 |

The combination of relatively high recall and low precision
indicates a substantial number of false-positive foreground
predictions.

Although validation performance improved significantly,
the independent test revealed that the current model does
not generalize sufficiently to unseen patients.

**This limitation is intentionally documented.**

The project is far from perfect, and improving generalization
is the primary objective of the next development version.

## Edge AI Deployment

Following training, the PyTorch model was exported to ONNX
and compiled into a TensorRT engine on NVIDIA Jetson Orin Nano.

### Hardware Environment

| Component | Configuration |
|---|---|
| Device | NVIDIA Jetson Orin Nano |
| Memory | 8GB |
| Architecture | ARM64 / aarch64 |
| L4T | R36.4.7 |
| TensorRT | 10.3.0 |
| CUDA Runtime | CUDA 12 |
| Python | 3.10.12 |
| OpenCV | 4.8.0 |

### TensorRT Benchmark

| Metric | Result |
|---|---:|
| ONNX model size | 7.42 MiB |
| TensorRT engine size | 4.09 MiB |
| Model file size reduction | 44.9% |
| Throughput | 226.54 inferences/sec |
| Mean latency | 4.52 ms |
| P99 latency | 4.60 ms |
| Mean GPU compute time | 4.41 ms |

Benchmark measurements were obtained using NVIDIA `trtexec`
with synthetic inputs, batch size 1 and FP16 enabled.

The engine may use mixed precision and retains float32
inputs and outputs.

These measurements do not include image preprocessing,
REST API communication or frontend visualization.

### Live Application Demonstration

The dashboard demonstration recorded the following
measurements for a single research image:

| Metric | Result |
|---|---:|
| Application inference runtime | 10.26 ms |
| API round trip | 97.7 ms |
| Predicted foreground pixels | 610 |
| Decision threshold | 0.75 |

These values represent one demonstration run rather than
dataset-wide average performance.

## CUDA Runtime Integration

The Jetson inference pipeline integrates directly with
the CUDA Runtime using Python ctypes.

The implementation includes:

- GPU memory allocation
- CPU-to-GPU memory transfers
- GPU-to-CPU memory transfers
- CUDA stream management
- TensorRT execution contexts
- Reusable GPU buffers
- Runtime error handling
- Resource cleanup

The CUDA memory transfer implementation was independently
tested before integration with TensorRT.

## Inference Equivalence Verification

### PyTorch vs ONNX

| Metric | Result |
|---|---:|
| Real MRI samples | 10 |
| Maximum logit difference | 0.00001049 |
| Segmentation mask disagreements | 0 |

### ONNX vs TensorRT

| Metric | Result |
|---|---:|
| Real MRI samples | 5 |
| Pixels compared | 327,680 |
| Maximum logit difference | 0.047382 |
| Mask disagreements | 2 |
| Pixel agreement | 99.9994% |
| Foreground agreement Dice | 0.998828 |

These results confirm close numerical agreement between
the tested model execution runtimes.

Inference equivalence measures agreement between execution
engines, not accuracy against medical annotations.

## Application Features

- Compatible MRI TIFF image uploads
- Live Jetson connection status
- GPU-accelerated segmentation
- Original MRI visualization
- Binary segmentation mask visualization
- AI-generated segmentation overlay
- Live inference runtime
- API round-trip latency
- Predicted foreground pixel count
- Decision threshold display
- Downloadable segmentation overlay
- Input validation
- Error handling
- Model evaluation and hardware configuration information

## REST API

The FastAPI backend exposes the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check backend availability |
| POST | `/predict` | Run segmentation on a compatible TIFF image |
| GET | `/docs` | Interactive API documentation |

The API performs image validation, preprocessing, GPU
inference and postprocessing.

It is intended for local research use and is accessed
through an SSH tunnel.

## Automated Testing

The API integration suite includes nine automated tests:

- Health endpoint
- Prediction metadata
- Image dimensions
- Binary segmentation mask
- Preservation of the overlay background
- Invalid file rejection
- Invalid image dimensions
- Missing file rejection
- Oversized file rejection

### Test Results

```text
9 passed in 0.77s
```

The original integration tests were executed against the
running Jetson backend through an SSH tunnel.

## Repository Structure

```text
NeuroScan-AI/
├── docs/
│   └── dashboard.webp
├── edge/
│   ├── requirements.txt
│   └── src/
│       ├── api.py
│       ├── cuda_runtime.py
│       ├── inference.py
│       ├── segmentation.py
│       └── verify_tensorrt.py
├── frontend/
├── scripts/
│   └── explore_dataset.py
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── losses.py
│   ├── train.py
│   ├── diagnose.py
│   ├── evaluate.py
│   ├── export_onnx.py
│   ├── verify_onnx.py
│   ├── create_reference.py
│   └── visualize_predictions.py
├── tests/
│   └── test_api.py
├── requirements.txt
├── .gitignore
└── README.md
```

Generated checkpoints, datasets, ONNX artifacts and
hardware-specific TensorRT engines are excluded from the
repository.

## Installation and Reproduction

### 1. Clone the Repository

```bash
git clone https://github.com/Adamadlin/NeuroScan-AI.git
cd NeuroScan-AI
```

### 2. Set Up the Training Environment

The original development environment used Python 3.14.7
on Apple Silicon.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 3. Download the Dataset

```bash
python -c "import kagglehub; print(kagglehub.dataset_download('mateuszbuda/lgg-mri-segmentation/versions/2'))"
```

The dataset module expects the default KaggleHub cache
location and dataset version 2.

Verify dataset discovery:

```bash
python src/dataset.py
```

### 4. Train the Model

```bash
python src/train.py --experiment baseline
python src/train.py --experiment weighted
python src/diagnose.py
python src/train.py --experiment finetune
```

The baseline experiment is useful for comparison but
is not required to generate the weighted model.

Existing checkpoints are protected from accidental
overwriting.

Use `--output-dir` for additional experiments.

### 5. Evaluate and Export

```bash
python src/evaluate.py
python src/visualize_predictions.py
python src/export_onnx.py
python src/verify_onnx.py
python src/create_reference.py
```

This generates the ONNX model, inference metadata,
reference tensors and research demonstration image.

Results may vary across hardware and software environments.

### 6. Transfer to NVIDIA Jetson

Replace the SSH destination with your Jetson username
and current IP address or resolvable local hostname.

```bash
JETSON_HOST="user@JETSON_HOSTNAME_OR_IP"

ssh "$JETSON_HOST" \
  'mkdir -p /ssd/projects/neuroscan-ai/src /ssd/projects/neuroscan-ai/artifacts'

scp edge/src/*.py \
  "${JETSON_HOST}:/ssd/projects/neuroscan-ai/src/"

scp edge/requirements.txt \
  "${JETSON_HOST}:/ssd/projects/neuroscan-ai/requirements.txt"

scp artifacts/neuroscan.onnx \
    artifacts/metadata.json \
    artifacts/parity_reference.npz \
    artifacts/demo_mri.tif \
    "${JETSON_HOST}:/ssd/projects/neuroscan-ai/artifacts/"
```

### 7. Configure the Jetson Environment

Run on the Jetson:

```bash
cd /ssd/projects/neuroscan-ai

python3 -m venv --system-site-packages .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
```

TensorRT, OpenCV and CUDA must already be available
through the JetPack environment.

### 8. Build the TensorRT Engine

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=artifacts/neuroscan.onnx \
  --saveEngine=artifacts/neuroscan_fp16.engine \
  --fp16 \
  --skipInference
```

### 9. Benchmark and Verify

```bash
/usr/src/tensorrt/bin/trtexec \
  --loadEngine=artifacts/neuroscan_fp16.engine \
  --warmUp=1000 \
  --duration=10 \
  --iterations=100
```

```bash
python src/cuda_runtime.py
python src/inference.py
python src/verify_tensorrt.py
python src/segmentation.py
```

### 10. Start the FastAPI Backend

On the Jetson:

```bash
python -m uvicorn api:app \
  --app-dir src \
  --host 127.0.0.1 \
  --port 8000
```

### 11. Establish an SSH Tunnel

From the development computer:

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:8000:127.0.0.1:8000 \
  user@JETSON_HOSTNAME_OR_IP
```

API documentation:

http://127.0.0.1:8000/docs

Health endpoint:

http://127.0.0.1:8000/health

### 12. Start the React Frontend

From the repository root:

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

Open:

http://127.0.0.1:5173

Select the locally generated `artifacts/demo_mri.tif`
or another compatible research dataset image and run
segmentation.

### 13. Execute Integration Tests

With the backend and SSH tunnel running, execute from
the repository root:

```bash
source .venv/bin/activate
python -m pytest tests/test_api.py -v
```

## Restarting the Application

Once training, model export and deployment have been
completed, retraining and TensorRT compilation are not
required every time the application starts.

### Terminal 1: Jetson Backend

```bash
cd /ssd/projects/neuroscan-ai
source .venv/bin/activate

python -m uvicorn api:app \
  --app-dir src \
  --host 127.0.0.1 \
  --port 8000
```

### Terminal 2: SSH Tunnel

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:8000:127.0.0.1:8000 \
  user@JETSON_HOSTNAME_OR_IP
```

### Terminal 3: React Frontend

From the repository root:

```bash
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Keep all three terminal sessions running while using
the dashboard.

## Known Limitations

NeuroScan AI V1 is a functioning engineering research
prototype, but the model and evaluation methodology
still require further development.

Current limitations include:

- Significant generalization gap on unseen patients
- Limited training cohort
- Severe foreground/background class imbalance
- Excessive false-positive predictions
- No data augmentation in V1
- Support for prepared 256 × 256, three-channel TIFF images only
- No support for raw clinical DICOM images
- No external clinical validation
- No ground-truth comparison within the dashboard
- Unauthenticated local research API
- Hardware-specific TensorRT engine requirements

Successful inference optimization does not establish
clinical validity.

## V2 Development Roadmap

The primary objective of V2 is to improve model robustness
and generalization rather than simply increase validation
performance.

### Phase 1 — Error Analysis

- [ ] Analyze predictions at the patient level
- [ ] Investigate false-positive and false-negative regions
- [ ] Compare performance across different annotation sizes
- [ ] Investigate possible distribution differences
- [ ] Visualize model probability maps

### Phase 2 — Data and Model Improvements

- [ ] Implement paired image and mask augmentation
- [ ] Improve MRI modality normalization
- [ ] Investigate class-balanced sampling
- [ ] Experiment with Focal Loss and Tversky Loss
- [ ] Investigate regularization techniques
- [ ] Improve model calibration

### Phase 3 — Improved Evaluation

- [ ] Implement patient-level cross-validation
- [ ] Evaluate threshold selection using validation data only
- [ ] Analyze precision-recall trade-offs
- [ ] Expand the independent evaluation cohort
- [ ] Reserve fresh, untouched data for final V2 evaluation

Because the V1 test results have already been examined,
they will be retained as a historical benchmark rather
than reused as a new blind test.

### Phase 4 — Application Improvements

- [ ] Ground-truth mask comparison
- [ ] Interactive prediction threshold
- [ ] Grayscale MRI modality visualization
- [ ] Multiple-slice navigation
- [ ] Patient-level research visualization
- [ ] Additional frontend and integration tests

### Phase 5 — Edge AI Optimization

- [ ] Compare FP32 and FP16 inference
- [ ] Investigate INT8 quantization
- [ ] Measure memory consumption
- [ ] Evaluate power efficiency
- [ ] Investigate inference throughput improvements
- [ ] Repeat numerical parity verification after model changes

These are planned experiments and features, not completed
capabilities.

## Lessons Learned

The most valuable outcome of this project was understanding
that building an AI system involves much more than training
a neural network.

A successful AI engineering workflow requires:

- Reliable dataset preparation
- Appropriate evaluation metrics
- Prevention of data leakage
- Identification of class imbalance
- Careful analysis of generalization
- Numerical model verification
- Hardware-aware deployment
- GPU resource management
- Software integration
- Testing and reproducibility

The model's limitations are part of the engineering
process and provide a clear direction for future research.

## Dataset Attribution

LGG Brain MRI Segmentation dataset by Mateusz Buda:

https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation

The dataset is listed under the
[CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/).

Where dataset-derived MRI imagery is displayed in the
application preview, the original MRI comes from this
dataset. Segmentation masks and overlays are generated
by the model.

Refer to the original dataset for applicable usage terms,
research citations and redistribution requirements.

## Project Status

**V1 — Completed Engineering Research Prototype**

**V2 — Planned Generalization and Performance Improvements**

This project remains experimental and is not intended for
clinical use.

## Author

**Adam Adlin**

Practical Software Engineer

Interested in:

- Embedded AI
- Computer Vision
- Deep Learning
- GPU Computing
- Software Engineering
- Edge AI Systems

[GitHub](https://github.com/Adamadlin) |
[LinkedIn](https://www.linkedin.com/in/adamadlin)

---

Built as a personal research and software engineering
project exploring the intersection of artificial
intelligence, software and embedded hardware.
