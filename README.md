# NeuroScan AI

End-to-end deep learning and Edge AI system for brain MRI
segmentation, developed with PyTorch and deployed on NVIDIA
Jetson Orin Nano using TensorRT.

**Author:** Adam Adlin

> Research prototype. Not intended for clinical diagnosis,
> medical decision-making or processing personal medical records.

## Overview

NeuroScan AI implements a complete machine learning engineering
pipeline, from MRI dataset preparation and custom neural network
training to GPU-optimized edge deployment and an interactive
React dashboard.

The neural network is a custom U-Net containing 1,927,009
trainable parameters, implemented using PyTorch without
pretrained model weights.

## Architecture

```mermaid
flowchart TD
    A[MRI Dataset] --> B[Data Preprocessing]
    B --> C[Custom PyTorch U-Net]
    C --> D[Training and Evaluation]
    D --> E[ONNX Export]
    E --> F[TensorRT FP16 Engine]
    F --> G[Jetson CUDA Runtime]
    G --> H[FastAPI Backend]
    H <--> I[React Dashboard]
```

## Technology Stack

| Component | Technology |
|---|---|
| Machine Learning | Python, PyTorch |
| Computer Vision | OpenCV, NumPy |
| Architecture | Custom U-Net |
| Training Acceleration | Apple MPS |
| Model Serialization | ONNX |
| Edge Inference | NVIDIA TensorRT |
| GPU Memory Management | CUDA Runtime, Python ctypes |
| Backend | FastAPI |
| Frontend | React, Vite |
| Testing | Pytest |
| Hardware | MacBook Pro M4 Pro, Jetson Orin Nano 8GB |

## Dataset

The project uses the LGG Brain MRI Segmentation dataset
published by Mateusz Buda on Kaggle.

- 110 patients
- 3,929 MRI image-mask pairs
- 256 x 256 image resolution
- Three input modality channels
- Binary FLAIR abnormality segmentation masks

Data was partitioned at the patient level to reduce
data leakage between training, validation and testing.

| Dataset | Patients | MRI slices |
|---|---:|---:|
| Training | 77 | 2,719 |
| Validation | 16 | 621 |
| Testing | 17 | 589 |

## Neural Network

The custom U-Net contains:

- Three encoder stages
- Three decoder stages
- A 256-channel bottleneck
- Skip connections
- Convolutional blocks with Batch Normalization and ReLU
- Binary pixel-level prediction head

Input shape:

```text
[1, 3, 256, 256]
```

Output shape:

```text
[1, 1, 256, 256]
```

## Training Experiments

The baseline experiment exposed a significant class imbalance:
only 1.0495% of training pixels belonged to the annotated
foreground class.

The original model eventually collapsed into predicting
background almost everywhere.

Weighted Binary Cross-Entropy combined with Dice Loss,
decision threshold optimization and fine-tuning improved
validation performance.

| Experiment | Best validation Dice |
|---|---:|
| Baseline BCE + Dice | 0.1083 |
| Weighted BCE + Dice | 0.7599 |
| Threshold optimization | 0.7885 |
| Fine-tuning | 0.7905 |

The final decision threshold is 0.75.

## Independent Test Evaluation

The final model was evaluated on 17 held-out patients
that were excluded from training and model selection.

| Metric | Result |
|---|---:|
| Global Dice | 0.3719 |
| Mean patient Dice | 0.4388 |
| IoU | 0.2284 |
| Precision | 0.2427 |
| Recall | 0.7948 |

These results demonstrate a substantial generalization gap
between validation and independent testing.

The combination of high recall and low precision indicates
a substantial number of false-positive foreground predictions.

This limitation is intentionally documented rather than
presenting validation performance as clinical accuracy.

## Edge AI Deployment

The trained PyTorch network was exported to ONNX and verified
before being compiled into a TensorRT engine on NVIDIA Jetson.

### Hardware Environment

- NVIDIA Jetson Orin Nano 8GB
- ARM64 / aarch64
- JetPack L4T R36.4.7
- TensorRT 10.3.0
- CUDA 12 runtime
- Python 3.10.12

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

Benchmark measurements were obtained using NVIDIA trtexec
with synthetic inputs, batch size 1 and FP16 enabled.

These measurements exclude application-level image
processing, API communication and visualization.

## Inference Equivalence Verification

### PyTorch vs ONNX

- 10 real MRI samples
- Maximum logit difference: 0.00001049
- Segmentation mask disagreements: 0

### ONNX vs TensorRT

- 5 real MRI samples
- 327,680 pixels compared
- Maximum logit difference: 0.047382
- Mask disagreements: 2
- Pixel agreement: 99.9994%
- Foreground agreement Dice: 0.998828

Inference equivalence measures agreement between model
execution engines, not accuracy against medical annotations.

## Application Features

- MRI TIFF image uploads
- Live Jetson connection status
- GPU-accelerated segmentation
- Original image, binary mask and segmentation overlay
- Inference and API latency reporting
- Downloadable segmentation overlay
- Input validation and error handling

## Repository Structure

```text
NeuroScan-AI/
├── src/                 # Model training and evaluation
├── scripts/             # Dataset exploration
├── edge/
│   ├── src/             # Jetson inference and REST API
│   └── requirements.txt
├── frontend/            # React dashboard
├── tests/               # API integration tests
├── requirements.txt
├── .gitignore
└── README.md
```

Generated checkpoints, datasets and hardware-specific
TensorRT engines are not included in the repository.

## Installation and Reproduction

### 1. Training environment

The original training environment used Python 3.14.7
on Apple Silicon.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Download the dataset

```bash
python -c "import kagglehub; print(kagglehub.dataset_download('mateuszbuda/lgg-mri-segmentation/versions/2'))"
```

The dataset module expects the default KaggleHub cache
location and dataset version 2.

Verify dataset discovery:

```bash
python src/dataset.py
```

### 3. Run training experiments

```bash
python src/train.py --experiment baseline
python src/train.py --experiment weighted
python src/diagnose.py
python src/train.py --experiment finetune
```

The baseline experiment is useful for comparison but
is not required to generate the weighted model.

Existing checkpoints are protected from accidental
overwriting. Use `--output-dir` for additional experiments.

### 4. Evaluate and export

```bash
python src/evaluate.py
python src/visualize_predictions.py
python src/export_onnx.py
python src/verify_onnx.py
python src/create_reference.py
```

This produces the ONNX model, inference metadata,
reference tensors and a research demonstration MRI.

Results may vary slightly across hardware and
software environments.

### 5. Transfer to the Jetson

From the development computer, replace the SSH destination
with your Jetson username and IP address.

```bash
JETSON_HOST="user@JETSON_IP"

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

### 6. Set up and compile on the Jetson

Run on the Jetson:

```bash
cd /ssd/projects/neuroscan-ai

python3 -m venv --system-site-packages .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
```

TensorRT, OpenCV and CUDA must already be available
through the JetPack environment.

Compile the model:

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=artifacts/neuroscan.onnx \
  --saveEngine=artifacts/neuroscan_fp16.engine \
  --fp16 \
  --skipInference
```

Benchmark and verify:

```bash
/usr/src/tensorrt/bin/trtexec \
  --loadEngine=artifacts/neuroscan_fp16.engine \
  --warmUp=1000 \
  --duration=10 \
  --iterations=100

python src/cuda_runtime.py
python src/inference.py
python src/verify_tensorrt.py
python src/segmentation.py
```

### 7. Start the backend

On the Jetson:

```bash
python -m uvicorn api:app \
  --app-dir src \
  --host 127.0.0.1 \
  --port 8000
```

On the development computer, open an SSH tunnel:

```bash
ssh -N -L 127.0.0.1:8000:127.0.0.1:8000 \
  user@JETSON_IP
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 8. Start the frontend

From the repository root, in a separate terminal:

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

Open:

```text
http://127.0.0.1:5173
```

Select the generated `artifacts/demo_mri.tif` file
and run segmentation.

### 9. Run integration tests

With the API and SSH tunnel running, execute from
the repository root in the training virtual environment:

```bash
python -m pytest tests/test_api.py -v
```

The original integration test run completed with
9 passed tests in 0.77 seconds.

## Known Limitations

- Significant generalization gap on independent test patients.
- Limited training cohort and no data augmentation in V1.
- Supports prepared 256 x 256 three-channel TIFF images only.
- Does not support raw DICOM or arbitrary clinical MRI data.
- Inference equivalence does not establish clinical validity.
- The prototype API is unauthenticated and restricted to
  localhost with SSH tunneling.
- TensorRT engines must be rebuilt for compatible target hardware.

## Future Work

- Patient-level cross-validation
- Data augmentation and improved preprocessing
- Larger independent evaluation cohorts
- Improved segmentation loss and regularization
- Model calibration and false-positive reduction
- Additional unit and frontend tests

## Dataset Attribution

LGG Brain MRI Segmentation dataset by Mateusz Buda:

https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation

The dataset is listed under the CC BY-NC-SA 4.0 license.
Refer to the original dataset for applicable usage terms
and research citations.

## Author

**Adam Adlin**

Practical Software Engineer

GitHub: https://github.com/Adamadlin

LinkedIn: https://www.linkedin.com/in/adamadlin

Built as a personal research and software engineering project
combining deep learning, computer vision, GPU computing,
embedded AI and full-stack development.