import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit
from pycuda.compiler import SourceModule

class GPU_CMA_Heston:
    def __init__(self, pricer):
        self.pricer = pricer

        self.dim = 5
        self.pop_size = 12

        self.mod = SourceModule("""

        __global__ void sample(float *mean, float sigma, float *randn, float *pop, int dim, int pop_size)
        {
            int i = blockIdx.x * blockDim.x + threadIdx.x;

            if (i < pop_size * dim)
            {
                int d = i % dim;
                pop[i] = mean[d] + sigma * randn[i];
            }
        }

        """)

        self.sample_kernel = self.mod.get_function("sample")

    def optimize(self, iters=20):

        mean = np.array([2.0, 0.04, 0.3, -0.5, 0.04], dtype=np.float32)
        sigma = np.array([0.2], dtype=np.float32)

        mean_gpu = cuda.mem_alloc(mean.nbytes)
        sigma_gpu = cuda.mem_alloc(4)

        cuda.memcpy_htod(mean_gpu, mean)
        cuda.memcpy_htod(sigma_gpu, sigma)

        for it in range(iters):

            randn = np.random.randn(self.pop_size * self.dim).astype(np.float32)

            pop = np.zeros_like(randn)

            rand_gpu = cuda.mem_alloc(randn.nbytes)
            pop_gpu = cuda.mem_alloc(randn.nbytes)

            cuda.memcpy_htod(rand_gpu, randn)

            block = (128,1,1)
            grid = ((self.pop_size*self.dim + 127)//128, 1)

            self.sample_kernel(mean_gpu, sigma_gpu, rand_gpu, pop_gpu, np.int32(self.dim), np.int32(self.pop_size), block=block, grid=grid)

            cuda.memcpy_dtoh(pop, pop_gpu)

            pop = pop.reshape(self.pop_size, self.dim)

            Z1 = np.random.randn(1000).astype(np.float32)
            Z2 = np.random.randn(1000).astype(np.float32)

            losses = []

            for x in pop:
                loss = self.pricer.price(x, Z1, Z2, n_paths=100)
                losses.append(loss)

            losses = np.array(losses)
            best = np.argmin(losses)
            mean = pop[best]
            cuda.memcpy_htod(mean_gpu, mean)

            print(f"iter {it} best loss: {losses[best]:.6f}")

        return mean