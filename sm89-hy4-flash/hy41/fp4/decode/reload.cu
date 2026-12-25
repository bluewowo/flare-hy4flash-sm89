// Each block owns its readiness word and a disjoint set of 16-byte vectors.
// Graph edges serialize scratch users and readers on each rank.
extern "C" __global__ void restore_vectors(uint4* __restrict__ output,
    const uint4* __restrict__ input, unsigned* dirty, unsigned vectors) {
    if (vectors == 0) {
        if (threadIdx.x == 0) dirty[blockIdx.x] = 1;
        return;
    }
    __shared__ unsigned reload;
    if (threadIdx.x == 0) reload = dirty[blockIdx.x];
    __syncthreads();
    if (!reload) return;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < vectors; i += gridDim.x * blockDim.x)
        output[i] = input[i];
    if (threadIdx.x == 0) dirty[blockIdx.x] = 0;
}
