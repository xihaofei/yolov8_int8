# yolov8_calibrator_fixed.py
import tensorrt as trt
import numpy as np
import cv2
import glob
import os
import pycuda.driver as cuda
import pycuda.autoinit


# ==================== 路径配置（集中管理）====================
MODEL_DIR       = "/mnt/d/CV/project/nvidia/yolov8/weights"
ONNX_PATH       = os.path.join(MODEL_DIR, "last.onnx")
ENGINE_PATH     = os.path.join(MODEL_DIR, "last_i8.engine")
CALIB_DATA_PATH = "calib_data"
CACHE_FILE      = "yolov8_calibration.cache"
# =============================================================


class YOLOv8EntropyCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, calibration_data_path, batch_size=1,
                 input_shape=(1, 3, 640, 640), cache_file=CACHE_FILE):
        trt.IInt8EntropyCalibrator2.__init__(self)

        self.calibration_data_path = calibration_data_path
        self.batch_size = batch_size
        self.input_shape = input_shape  # (batch, channel, height, width)

        # 收集所有校准文件
        self.calibration_files = sorted(glob.glob(os.path.join(calibration_data_path, "*.ppm")))
        print(f"Found {len(self.calibration_files)} calibration images")

        if len(self.calibration_files) < 100:
            print("Warning: Less than 100 calibration images found. INT8 calibration may not be optimal.")

        self.cache_file = cache_file
        self.device_input = None
        self.current_index = 0

        # 计算需要的内存大小并转换为正确的类型
        element_count = self.batch_size * self.input_shape[1] * self.input_shape[2] * self.input_shape[3]
        memory_size = int(element_count * 4)  # 4 bytes per float32

        print(f"Allocating {memory_size} bytes ({memory_size / 1024 / 1024:.2f} MB) on GPU")

        # 分配 GPU 内存
        try:
            self.device_input = cuda.mem_alloc(memory_size)
        except Exception as e:
            print(f"Failed to allocate GPU memory: {e}")
            raise

        # 预加载部分图像到内存中
        self.preloaded_images = []
        self.preload_count = min(50, len(self.calibration_files))  # 预加载50张

        print(f"Preloading {self.preload_count} images...")
        for i in range(self.preload_count):
            img = self.preprocess_image(self.calibration_files[i])
            if img is not None:
                self.preloaded_images.append(img)

        print(f"Preloaded {len(self.preloaded_images)} images")

    def preprocess_image(self, image_path):
        """预处理图像：letterbox resize（与 C++ YOLOv8::letterbox 推理预处理完全一致）"""
        try:
            # 读取图像 (BGR)
            img = cv2.imread(image_path)
            if img is None:
                print(f"Failed to read image: {image_path}")
                return None

            inp_h = self.input_shape[2]  # 640
            inp_w = self.input_shape[3]  # 640
            height, width = img.shape[0], img.shape[1]

            # 计算缩放比例，保持长宽比
            r = min(inp_h / height, inp_w / width)
            padw = int(round(width * r))
            padh = int(round(height * r))

            # 按比例缩放
            if width != padw or height != padh:
                tmp = cv2.resize(img, (padw, padh))
            else:
                tmp = img.copy()

            # 计算上下左右填充量，居中填充
            dw = (inp_w - padw) / 2.0
            dh = (inp_h - padh) / 2.0
            top = int(round(dh - 0.1))
            bottom = int(round(dh + 0.1))
            left = int(round(dw - 0.1))
            right = int(round(dw + 0.1))

            # 用 (114, 114, 114) 灰边填充
            tmp = cv2.copyMakeBorder(tmp, top, bottom, left, right,
                                     cv2.BORDER_CONSTANT, (114, 114, 114))

            # BGR 转 RGB
            tmp = cv2.cvtColor(tmp, cv2.COLOR_BGR2RGB)

            # 归一化到 [0, 1]
            tmp = tmp.astype(np.float32) / 255.0

            # HWC 转 CHW
            tmp = np.transpose(tmp, (2, 0, 1))

            # 添加 batch 维度，并保证内存连续
            tmp = np.ascontiguousarray(np.expand_dims(tmp, axis=0), dtype=np.float32)

            return tmp

        except Exception as e:
            print(f"Error preprocessing image {image_path}: {e}")
            return None

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.current_index >= len(self.calibration_files):
            print("No more calibration data")
            return None

        try:
            # 检查是否还有足够的数据
            if self.current_index + self.batch_size > len(self.calibration_files):
                print(f"Not enough data for batch. Current index: {self.current_index}, batch size: {self.batch_size}")
                return None

            # 准备 batch 数据
            if self.current_index < len(self.preloaded_images):
                # 使用预加载的图像
                batch = self.preloaded_images[self.current_index]
            else:
                # 动态加载图像
                file_idx = self.current_index
                img = self.preprocess_image(self.calibration_files[file_idx])
                if img is None:
                    print(f"Failed to load image at index {file_idx}")
                    return None
                batch = img

            # 确保 batch 形状正确
            expected_shape = (self.batch_size, self.input_shape[1], self.input_shape[2], self.input_shape[3])
            if batch.shape != expected_shape:
                print(f"Warning: Batch shape {batch.shape} doesn't match expected shape {expected_shape}")
                # 尝试调整形状
                if batch.shape[0] != expected_shape[0]:
                    batch = np.repeat(batch, self.batch_size, axis=0)
                if batch.shape != expected_shape:
                    print(f"Cannot fix shape mismatch. Skipping batch.")
                    return None

            # 打印调试信息
            if self.current_index % 10 == 0:
                print(f"Processing calibration batch {self.current_index // self.batch_size + 1}, "
                      f"shape: {batch.shape}, dtype: {batch.dtype}, "
                      f"min: {batch.min():.3f}, max: {batch.max():.3f}, "
                      f"mean: {batch.mean():.3f}")

            # 展平数组并拷贝到 GPU
            batch_flat = batch.ravel().astype(np.float32)
            cuda.memcpy_htod(self.device_input, batch_flat)

            self.current_index += self.batch_size

            return [int(self.device_input)]

        except Exception as e:
            print(f"Error in get_batch at index {self.current_index}: {e}")
            import traceback
            traceback.print_exc()
            return None

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            print(f"Reading calibration cache from {self.cache_file}")
            with open(self.cache_file, "rb") as f:
                cache_content = f.read()
                print(f"Cache size: {len(cache_content)} bytes")
                return cache_content
        else:
            print(f"No calibration cache found at {self.cache_file}")
        return None

    def write_calibration_cache(self, cache):
        print(f"Writing calibration cache to {self.cache_file}, size: {len(cache)} bytes")
        with open(self.cache_file, "wb") as f:
            f.write(cache)
        print("Calibration cache saved successfully")

    def __del__(self):
        if self.device_input:
            self.device_input.free()
            print("GPU memory freed")


# 使用 Python API 进行转换
def build_int8_engine():
    import tensorrt as trt

    TRT_LOGGER = trt.Logger(trt.Logger.VERBOSE)
    builder = trt.Builder(TRT_LOGGER)

    # 创建网络
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)

    parser = trt.OnnxParser(network, TRT_LOGGER)

    # 解析 ONNX 模型
    print(f"Loading ONNX model from {ONNX_PATH}")

    with open(ONNX_PATH, 'rb') as f:
        onnx_data = f.read()

    if not parser.parse(onnx_data):
        print('ERROR: Failed to parse the ONNX file.')
        for error in range(parser.num_errors):
            print(parser.get_error(error))
        return None

    print("ONNX model parsed successfully")
    print(f"Network has {network.num_layers} layers")
    print(f"Network has {network.num_inputs} inputs")
    print(f"Network has {network.num_outputs} outputs")

    # 打印输入输出信息
    for i in range(network.num_inputs):
        input_tensor = network.get_input(i)
        print(f"Input {i}: name={input_tensor.name}, shape={input_tensor.shape}, dtype={input_tensor.dtype}")

    for i in range(network.num_outputs):
        output_tensor = network.get_output(i)
        print(f"Output {i}: name={output_tensor.name}, shape={output_tensor.shape}, dtype={output_tensor.dtype}")

    config = builder.create_builder_config()

    # 使用新的 API 设置内存池
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB

    # 创建校准器
    print("Creating calibrator...")
    calibrator = YOLOv8EntropyCalibrator(
        calibration_data_path=CALIB_DATA_PATH,
        batch_size=1,
        input_shape=(1, 3, 640, 640)  # YOLOv8 的典型输入形状
    )

    config.set_flag(trt.BuilderFlag.INT8)
    config.int8_calibrator = calibrator

    # 也可以启用 FP16 作为回退
    # config.set_flag(trt.BuilderFlag.FP16)

    # 设置推理精度偏好
    # config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)

    # 构建引擎
    print("Building INT8 engine...")
    try:
        # TensorRT 10.x API: use build_serialized_network instead of build_engine
        serialized_engine = builder.build_serialized_network(network, config)
    except Exception as e:
        print(f"Error building engine: {e}")
        import traceback
        traceback.print_exc()
        return None

    if serialized_engine is not None:
        # 保存引擎
        print(f"Saving engine to {ENGINE_PATH}")

        with open(ENGINE_PATH, 'wb') as f:
            f.write(serialized_engine)

        print(f"INT8 engine saved successfully to {ENGINE_PATH}")
        print(f"Engine size: {os.path.getsize(ENGINE_PATH) / 1024 / 1024:.2f} MB")
    else:
        print("Failed to build INT8 engine")

    return serialized_engine


def test_engine(engine_path):
    """测试构建的引擎"""
    import tensorrt as trt

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

    print(f"\nTesting engine: {engine_path}")

    with open(engine_path, 'rb') as f:
        runtime = trt.Runtime(TRT_LOGGER)
        engine = runtime.deserialize_cuda_engine(f.read())

        if engine:
            print(f"Engine loaded successfully")
            print(f"Engine has {engine.num_bindings} bindings")
            print(f"Engine name: {engine.name}")

            # 打印绑定信息
            for i in range(engine.num_bindings):
                name = engine.get_binding_name(i)
                dtype = engine.get_binding_dtype(i)
                shape = engine.get_binding_shape(i)
                print(f"Binding {i}: name={name}, dtype={dtype}, shape={shape}")
        else:
            print("Failed to load engine")


if __name__ == "__main__":
    print("=" * 60)
    print("YOLOv8 INT8 Engine Builder")
    print("=" * 60)

    # 清理旧的缓存文件
    if os.path.exists(CACHE_FILE):
        print(f"Removing old cache file: {CACHE_FILE}")
        os.remove(CACHE_FILE)

    # 构建 INT8 引擎
    engine = build_int8_engine()

    if engine:
        # 测试引擎
        test_engine(ENGINE_PATH)

        print("\n" + "=" * 60)
        print("INT8 Engine build completed successfully!")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("INT8 Engine build failed!")
        print("=" * 60)