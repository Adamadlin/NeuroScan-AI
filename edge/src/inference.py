from pathlib import Path
from threading import Lock

import numpy as np
import tensorrt as trt

from cuda_runtime import CudaRuntime


class TensorRTInference:

    def __init__(self, engine_path):
        self.cuda = CudaRuntime()
        self.lock = Lock()

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        self.engine = self.runtime.deserialize_cuda_engine(
            Path(engine_path).read_bytes()
        )

        if self.engine is None:
            raise RuntimeError("Failed to load TensorRT engine")

        self.context = self.engine.create_execution_context()

        if self.context is None:
            raise RuntimeError("Failed to create execution context")

        self.input_name = "image"
        self.output_name = "logits"

        self.input_shape = tuple(
            self.engine.get_tensor_shape(self.input_name)
        )

        self.output_shape = tuple(
            self.engine.get_tensor_shape(self.output_name)
        )

        self.input_dtype = np.dtype(
            trt.nptype(
                self.engine.get_tensor_dtype(self.input_name)
            )
        )

        self.output_dtype = np.dtype(
            trt.nptype(
                self.engine.get_tensor_dtype(self.output_name)
            )
        )

        input_bytes = (
            int(np.prod(self.input_shape))
            * self.input_dtype.itemsize
        )

        output_bytes = (
            int(np.prod(self.output_shape))
            * self.output_dtype.itemsize
        )

        self.input_buffer = None
        self.output_buffer = None
        self.stream = None

        try:
            self.input_buffer = self.cuda.malloc(input_bytes)
            self.output_buffer = self.cuda.malloc(output_bytes)
            self.stream = self.cuda.create_stream()

            input_ok = self.context.set_tensor_address(
                self.input_name,
                self.input_buffer.value
            )

            output_ok = self.context.set_tensor_address(
                self.output_name,
                self.output_buffer.value
            )

            if not input_ok or not output_ok:
                raise RuntimeError("Failed to bind GPU buffers")

        except Exception:
            self.close()
            raise

    def predict(self, image):
        if image.shape != self.input_shape:
            raise ValueError(
                f"Expected {self.input_shape}, got {image.shape}"
            )

        image = np.ascontiguousarray(
            image, dtype=self.input_dtype
        )

        output = np.empty(
            self.output_shape,
            dtype=self.output_dtype
        )

        with self.lock:
            if self.stream is None:
                raise RuntimeError("Inference engine is closed")

            self.cuda.copy_to_device(
                self.input_buffer, image
            )

            success = self.context.execute_async_v3(
                stream_handle=self.stream.value
            )

            if not success:
                raise RuntimeError("TensorRT inference failed")

            self.cuda.synchronize(self.stream)

            self.cuda.copy_to_host(
                output, self.output_buffer
            )

        return output

    def close(self):
        with self.lock:
            if self.stream is not None:
                self.cuda.synchronize(self.stream)
                self.cuda.destroy_stream(self.stream)
                self.stream = None

            if self.input_buffer is not None:
                self.cuda.free(self.input_buffer)
                self.input_buffer = None

            if self.output_buffer is not None:
                self.cuda.free(self.output_buffer)
                self.output_buffer = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


if __name__ == "__main__":
    with TensorRTInference(
        "artifacts/neuroscan_fp16.engine"
    ) as model:

        image = np.random.default_rng(42).random(
            (1, 3, 256, 256),
            dtype=np.float32
        )

        output = model.predict(image)

        print("Input shape:", image.shape)
        print("Output shape:", output.shape)
        print("Output dtype:", output.dtype)
        print("Minimum logit:", output.min())
        print("Maximum logit:", output.max())

        assert np.isfinite(output).all()

        print("TensorRT Python inference passed!")
