# YOLOv8 INT8 Quantization Tool

Converts a YOLOv8 ONNX model to an INT8 TensorRT Engine (`.engine`) via entropy calibration, for deployment on NVIDIA GPU / Jetson platforms.

## Prerequisites

### Hardware

- NVIDIA GPU (Tesla / GeForce / Quadro) or NVIDIA Jetson platform (Orin / Xavier, etc.)

### Software

| Dependency | Version | Notes |
|------------|---------|-------|
| TensorRT | ≥ 10.x | Uses TensorRT 10.x Python API (`build_serialized_network`) |
| pycuda | any | GPU memory allocation and data transfer |
| numpy | ≥ 1.20 | Image preprocessing |
| opencv-python | ≥ 4.5 | Image reading and letterbox preprocessing |

### Calibration Dataset

- Format: `.ppm` (PPM image format)
- Quantity: **≥ 100 images** recommended; fewer images may degrade INT8 accuracy
- Content: should cover typical images from the target inference scenario

## Usage

### 1. Configure Paths

Edit the path variables at the top of `yolov8_calibrator.py`:

```python
MODEL_DIR       = "/path/to/your/model"      # Model directory
ONNX_PATH       = os.path.join(MODEL_DIR, "last.onnx")      # ONNX model path
ENGINE_PATH     = os.path.join(MODEL_DIR, "last_i8.engine")  # Output engine path
CALIB_DATA_PATH = "calib_data"               # Calibration image directory
CACHE_FILE      = "yolov8_calibration.cache" # Calibration cache file
```

### 2. Prepare Calibration Data

Place `.ppm` calibration images into the directory specified by `CALIB_DATA_PATH`.

### 3. Run the Script

```bash
python yolov8_calibrator.py
```

### 4. Output Artifacts

| Artifact | Description |
|----------|-------------|
| `last_i8.engine` | INT8 TensorRT Engine, ready for inference deployment |
| `yolov8_calibration.cache` | Calibration cache containing per-layer quantization ranges |

## Dual Use of the Calibration Cache

The `yolov8_calibration.cache` file records the numerical distribution ranges of each network layer from the calibration run. It can be reused to skip repeated calibration.

### Method 1: One-shot with this Script (Calibrate + Build)

Run the script directly to perform calibration and engine building in a single pass:

```bash
python yolov8_calibrator.py
```

Each run deletes the old cache and re-calibrates. This is suitable for **first-time quantization** or when the **calibration dataset has changed**.

### Method 2: Generate Cache First, then Build with trtexec

Step 1: Run the script to generate the calibration cache:

```bash
python yolov8_calibrator.py     # Generates yolov8_calibration.cache
```

Step 2: Use the TensorRT CLI tool `trtexec` to build the engine directly from the cache:

```bash
trtexec \
    --onnx=last.onnx \
    --saveEngine=last_i8.engine \
    --int8 \
    --calib=yolov8_calibration.cache
```

### Comparison

| | Method 1 (Script One-shot) | Method 2 (Script + trtexec) |
|---|---|---|
| Use Case | First-time quantization, fixed dataset | Repeated builds, parameter tuning |
| Calibration Speed | Re-calibrates every time (slow) | Calibrate once, skip thereafter (fast) |
| Flexibility | Fixed configuration | Adjust precision/optimization via trtexec flags |
| Environment | Requires Python + TensorRT Python API | Requires TensorRT CLI only |
| Recommended For | Development & debugging | Production pipelines, CI/CD |

## Configuration Reference

| Variable | Description |
|----------|-------------|
| `MODEL_DIR` | Directory containing the model files |
| `ONNX_PATH` | Path to the YOLOv8 ONNX model to be quantized |
| `ENGINE_PATH` | Output path for the INT8 TensorRT Engine |
| `CALIB_DATA_PATH` | Directory containing calibration images (`.ppm`) |
| `CACHE_FILE` | Path to the calibration cache file, reusable by `trtexec` |

## Notes

1. **Preprocessing Consistency**: The letterbox preprocessing in this script (resize + gray padding + BGR→RGB + normalization) must exactly match the inference-side preprocessing, otherwise quantization accuracy will degrade significantly.
2. **TensorRT Version**: This script uses the TensorRT 10.x API (`build_serialized_network`) and is not compatible with TensorRT 8.x or earlier.
3. **Cache Reuse**: When the ONNX model or calibration dataset changes, delete the old cache and regenerate it.
4. **Calibration Image Count**: Fewer than 100 images triggers a warning. Aim for 100–500 images covering typical inference scenarios.
5. **GPU Memory**: The calibration process allocates GPU memory; ensure sufficient available VRAM.
