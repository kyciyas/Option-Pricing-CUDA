import numpy as np
import time

import pycuda.autoinit
import pycuda.driver as cuda

from pycuda.compiler import SourceModule

class GPUMonteCarloPricer:

    def __init__(self, S0, K, r, sigma, T):
        self.S0 = np.float32(S0)
        self.K = np.float32(K)
        self.r = np.float32(r)
        self.sigma = np.float32(sigma)
        self.T = np.float32(T)

        self.mod = SourceModule("""

        __global__ void monte_carlo(float *Z, float *payoff, float S0, float K, float r, float sigma, float T, int n)
        {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < n)
            {
                float z = Z[idx];
                float ST = S0 * expf((r - 0.5f * sigma * sigma) * T + sigma * sqrtf(T) * z);
                payoff[idx] = fmaxf(ST - K, 0.0f);
            }
        }

        """)

        self.kernel = self.mod.get_function("monte_carlo")

    def price(self, n_paths, Z=None):
        start = time.time()

        # random samples on CPU
        if Z is None:
            Z = np.random.standard_normal(n_paths).astype(np.float32)

        payoff = np.zeros(n_paths, dtype=np.float32)

        # allocate GPU memory
        Z_gpu = cuda.mem_alloc(Z.nbytes)
        payoff_gpu = cuda.mem_alloc(payoff.nbytes)

        # copy to GPU
        cuda.memcpy_htod(Z_gpu, Z)

        # launch config
        block_size = 256
        grid_size = (n_paths + block_size - 1) // block_size

        # kernel launch
        self.kernel(Z_gpu, payoff_gpu, self.S0, self.K, self.r, self.sigma, self.T, np.int32(n_paths), block=(block_size, 1, 1), grid=(grid_size, 1))

        # copy back
        cuda.memcpy_dtoh(payoff, payoff_gpu)

        # Monte Carlo estimate
        price = np.exp(-self.r * self.T) * np.mean(payoff)

        elapsed = time.time() - start

        return {
            "price": float(price),
            "elapsed_time": elapsed,
            "n_paths": n_paths
        }