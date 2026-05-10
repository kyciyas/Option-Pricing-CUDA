import numpy as np
import time

import pycuda.autoinit
import pycuda.driver as cuda

from pycuda.compiler import SourceModule


class GPUAsianOptionPricer:

    def __init__(self, S0, K, r, sigma, T, n_steps):

        self.S0 = np.float32(S0)
        self.K = np.float32(K)
        self.r = np.float32(r)
        self.sigma = np.float32(sigma)
        self.T = np.float32(T)
        self.n_steps = np.int32(n_steps)

        self.mod = SourceModule("""

        __global__ void asian_option(float *Z, float *payoff, float S0, float K, float r, float sigma, float T, int n_steps, int n_paths)
        {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;

            if (idx < n_paths)
            {
                float dt = T / n_steps;

                float S = S0;
                float sum_S = 0.0f;

                for (int t = 0; t < n_steps; t++)
                {
                    float z = Z[idx * n_steps + t];
                    S = S * expf((r - 0.5f * sigma * sigma) * dt + sigma * sqrtf(dt) * z);
                    sum_S += S;
                }

                float average_S = sum_S / n_steps;
                payoff[idx] = fmaxf(average_S - K, 0.0f);
            }
        }

        """)

        self.kernel = self.mod.get_function("asian_option")

    def price(self, n_paths, Z=None):
        start = time.time()

        if Z is None:
            Z = np.random.standard_normal(n_paths * self.n_steps).astype(np.float32)

        payoff = np.zeros(n_paths, dtype=np.float32)

        Z_gpu = cuda.mem_alloc(Z.nbytes)
        payoff_gpu = cuda.mem_alloc(payoff.nbytes)

        cuda.memcpy_htod(Z_gpu, Z)

        block_size = 256
        grid_size = (n_paths + block_size - 1) // block_size

        self.kernel(Z_gpu, payoff_gpu, self.S0, self.K, self.r, self.sigma, self.T, self.n_steps, np.int32(n_paths), block=(block_size, 1, 1), grid=(grid_size, 1))

        cuda.memcpy_dtoh(payoff, payoff_gpu)
        price = (np.exp(-self.r * self.T) * np.mean(payoff))
        elapsed = time.time() - start

        return {
            "price": float(price),
            "elapsed_time": elapsed,
            "n_paths": n_paths
        }