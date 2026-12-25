import ctypes as ct
import numpy as np


class CudaRuntime:

    HOST_TO_DEVICE = 1
    DEVICE_TO_HOST = 2

    def __init__(self):
        self.lib = ct.CDLL("libcudart.so.12")

        functions = {
            "cudaMalloc": [
                ct.POINTER(ct.c_void_p),
                ct.c_size_t
            ],
            "cudaFree": [ct.c_void_p],
            "cudaMemcpy": [
                ct.c_void_p,
                ct.c_void_p,
                ct.c_size_t,
                ct.c_int
            ],
            "cudaStreamCreate": [
                ct.POINTER(ct.c_void_p)
            ],
            "cudaStreamSynchronize": [ct.c_void_p],
            "cudaStreamDestroy": [ct.c_void_p]
        }

        for name, arguments in functions.items():
            function = getattr(self.lib, name)
            function.argtypes = arguments
            function.restype = ct.c_int

        self.lib.cudaGetErrorString.argtypes = [ct.c_int]
        self.lib.cudaGetErrorString.restype = ct.c_char_p

    def check(self, status):
        if status != 0:
            message = self.lib.cudaGetErrorString(status)
            raise RuntimeError(message.decode())

    def malloc(self, size):
        pointer = ct.c_void_p()

        self.check(
            self.lib.cudaMalloc(
                ct.byref(pointer), size
            )
        )

        return pointer

    def free(self, pointer):
        self.check(self.lib.cudaFree(pointer))

    def copy_to_device(self, destination, source):
        source = np.ascontiguousarray(source)

        self.check(
            self.lib.cudaMemcpy(
                destination,
                ct.c_void_p(source.ctypes.data),
                source.nbytes,
                self.HOST_TO_DEVICE
            )
        )

    def copy_to_host(self, destination, source):
        if not destination.flags.c_contiguous:
            raise ValueError("Destination must be contiguous")

        self.check(
            self.lib.cudaMemcpy(
                ct.c_void_p(destination.ctypes.data),
                source,
                destination.nbytes,
                self.DEVICE_TO_HOST
            )
        )

    def create_stream(self):
        stream = ct.c_void_p()

        self.check(
            self.lib.cudaStreamCreate(ct.byref(stream))
        )

        return stream

    def synchronize(self, stream):
        self.check(
            self.lib.cudaStreamSynchronize(stream)
        )

    def destroy_stream(self, stream):
        self.check(
            self.lib.cudaStreamDestroy(stream)
        )


if __name__ == "__main__":
    cuda = CudaRuntime()

    source = np.array(
        [1.0, 2.0, 3.0, 4.0],
        dtype=np.float32
    )

    destination = np.empty_like(source)

    pointer = cuda.malloc(source.nbytes)

    try:
        cuda.copy_to_device(pointer, source)
        cuda.copy_to_host(destination, pointer)

        print("Original:", source)
        print("Retrieved:", destination)

        np.testing.assert_array_equal(
            source, destination
        )

        print("CUDA memory transfer passed!")

    finally:
        cuda.free(pointer)
