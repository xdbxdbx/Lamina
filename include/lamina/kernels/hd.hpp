// include/lamina/kernels/hd.hpp - the qualifiers of a function both host code and CUDA kernels call: under nvcc
// __host__ __device__, under a host compiler nothing (LAMINA_HD) or inline (LAMINA_HD_INLINE, forced inline on the
// device).
#pragma once

#if defined(__CUDACC__)
#define LAMINA_HD __host__ __device__
#define LAMINA_HD_INLINE __host__ __device__ __forceinline__
#else
#define LAMINA_HD
#define LAMINA_HD_INLINE inline
#endif
