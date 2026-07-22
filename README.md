# YOLOv8 INT8 量化工具

将 YOLOv8 ONNX 模型通过 TensorRT 熵校准（Entropy Calibration）量化为 INT8 精度的 TensorRT Engine（`.engine`），适用于 NVIDIA GPU / Jetson 平台的推理部署。

## 前置条件

### 硬件

- NVIDIA GPU（如 Tesla/GeForce/Quadro）或 NVIDIA Jetson 平台（Orin/Xavier 等）

### 软件

| 依赖 | 版本要求 | 说明 |
|------|----------|------|
| TensorRT | ≥ 10.x | 脚本使用 TensorRT 10.x Python API（`build_serialized_network`） |
| pycuda | 任意 | GPU 内存分配与数据传输 |
| numpy | ≥ 1.20 | 图像数据预处理 |
| opencv-python | ≥ 4.5 | 图像读取与 letterbox 预处理 |

### 校准数据集

- 格式：`.ppm`（PPM 图像格式）
- 数量：建议 **≥ 100 张**，数量不足会影响 INT8 量化精度
- 内容：应覆盖模型实际推理场景中的典型图像

## 使用说明

### 1. 配置路径

打开 `yolov8_calibrator.py`，修改顶部路径变量：

```python
MODEL_DIR       = "/path/to/your/model"      # 模型目录
ONNX_PATH       = os.path.join(MODEL_DIR, "last.onnx")      # ONNX 模型路径
ENGINE_PATH     = os.path.join(MODEL_DIR, "last_i8.engine")  # 输出 engine 路径
CALIB_DATA_PATH = "calib_data"               # 校准图像目录
CACHE_FILE      = "yolov8_calibration.cache" # 校准缓存文件
```

### 2. 准备校准数据

将 `.ppm` 格式的校准图像放入 `CALIB_DATA_PATH` 指定的目录中。

### 3. 运行脚本

```bash
python yolov8_calibrator.py
```

### 4. 输出产物

| 产物 | 说明 |
|------|------|
| `last_i8.engine` | INT8 TensorRT Engine，可直接用于推理部署 |
| `yolov8_calibration.cache` | 校准缓存文件，记录各层的量化范围 |

## 校准缓存的双重用途

脚本生成的 `yolov8_calibration.cache` 文件记录了校准过程中各网络层的数值分布范围，可被复用，省去重复校准的时间。

### 方式一：本脚本一次性完成（校准 + 构建）

直接运行脚本，在同一流程中完成校准和 engine 构建：

```bash
python yolov8_calibrator.py
```

每次运行会删除旧缓存并重新校准，适合**首次量化**或**校准数据集发生变化**时使用。

### 方式二：先生成 Cache，再用 trtexec 构建

第一步，运行脚本生成校准缓存：

```bash
python yolov8_calibrator.py     # 生成 yolov8_calibration.cache
```

第二步，使用 TensorRT 命令行工具 `trtexec`，基于缓存直接构建 engine：

```bash
trtexec \
    --onnx=last.onnx \
    --saveEngine=last_i8.engine \
    --int8 \
    --calib=yolov8_calibration.cache
```

### 两种方式对比

| | 方式一（脚本一站式） | 方式二（Script + trtexec） |
|---|---|---|
| 适用场景 | 首次量化、数据固定 | 同一模型反复构建、调参优化 |
| 校准速度 | 每次重新校准（慢） | 只校准一次，后续跳过（快） |
| 灵活性 | 固定配置 | 可配合 trtexec 参数调整精度/优化策略 |
| 环境依赖 | 需要 Python + TensorRT Python API | 仅需 TensorRT CLI |
| 推荐场景 | 开发调试 | 生产流水线、CI/CD |

## 配置项说明

| 变量 | 说明 |
|------|------|
| `MODEL_DIR` | 模型文件所在目录 |
| `ONNX_PATH` | 待量化的 YOLOv8 ONNX 模型路径 |
| `ENGINE_PATH` | 输出的 INT8 TensorRT Engine 路径 |
| `CALIB_DATA_PATH` | 校准图像（`.ppm`）所在目录 |
| `CACHE_FILE` | 校准缓存文件路径，可被 `trtexec` 复用 |

## 注意事项

1. **预处理一致性**：脚本的 letterbox 预处理（缩放 + 灰边填充 + BGR→RGB + 归一化）与推理端必须完全一致，否则量化精度会显著下降。
2. **TensorRT 版本**：脚本使用 TensorRT 10.x API（`build_serialized_network`），不兼容 TensorRT 8.x 及更早版本。
3. **缓存复用**：当 ONNX 模型或校准数据集发生变化时，必须删除旧缓存文件重新生成。
4. **校准图像数量**：少于 100 张时脚本会输出警告，建议使用 100~500 张覆盖典型推理场景的图像。
5. **GPU 内存**：校准过程需在 GPU 上分配显存，确保有足够可用显存。
