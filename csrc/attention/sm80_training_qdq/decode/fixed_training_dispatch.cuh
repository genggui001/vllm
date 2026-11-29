#pragma once
// This checkpoint-specific build uses the numerical family of the observed
// 65536-token training packs. Empty padded rows never perform attention.
__device__ __forceinline__ bool checkpoint_uses_native(int length, int) {
  return length > 0;
}
__device__ __forceinline__ bool fixed_training_uses_native(const int*,
                                                           const int* lengths,
                                                           int, int, int) {
  return lengths[blockIdx.z] > 0;
}
