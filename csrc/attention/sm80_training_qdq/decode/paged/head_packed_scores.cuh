// One 16x8 MMA fragment holds eight query heads and up to two MTP positions.
// Each warp reads the same eight paged keys once for all those heads.
__global__ void head_packed_scores(const Qdq256Params p) {
  const int b = blockIdx.z, start = p.cu_seqlens_q[b],
            qn = p.cu_seqlens_q[b + 1] - start;
  const int length = p.seqused_k[b], tiles = (length + 127) / 128;
  if (!length || !qn || length > p.score_stride || blockIdx.x >= tiles) return;
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int head = lane / 4, pair = (lane % 4) * 2;
  const float alpha = __fmul_rn(__fmul_rn(*p.q_scale, *p.k_scale), .0625f);
  // Rotate consecutive heads by four 32-bit banks for the warp's Q fragment
  // reads.
  __shared__ __align__(4) unsigned short query[4][8][264];
  __shared__ float peaks[4][8][8];
  for (int i = tid; i < qn * 8 * 256; i += blockDim.x) {
    const int r = i / (8 * 256), h = (i / 256) % 8, c = i % 256;
    const auto* q = static_cast<const cutlass::bfloat16_t*>(p.q_ptr) +
                    (int64_t(start + r) * p.q_row_stride + h * p.q_head_stride);
    const float x = __fdiv_rn(float(q[c]), *p.q_scale);
    const float a = fminf(fabsf(x), 448.f);
    const float v = __uint_as_float(quantized_probability_bits(a));
    query[r][h][c] = __float_as_uint(isnan(x) ? x : copysignf(v, x)) >> 16;
  }
  __syncthreads();
  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    float maxima[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    for (int side = 0; side < 2; ++side) {
      const int token0 = tile * 128 + warp * 16 + side * 8;
      const int token = token0 + head;
      const uint8_t* key = nullptr;
      if (token < length) {
        const int page =
            p.block_table[int64_t(b) * p.block_table_batch_stride + token / 16];
        key = static_cast<const uint8_t*>(p.k_ptr) +
              int64_t(page) * p.k_batch_stride + (token % 16) * p.k_row_stride;
      }
      float accum[2][4] = {};
#pragma unroll
      for (int k = 0; k < 256; k += 16) {
        unsigned b0 = 0, b1 = 0;
        if (key) {
          const unsigned short l =
              *reinterpret_cast<const unsigned short*>(key + k + pair);
          const unsigned short h =
              *reinterpret_cast<const unsigned short*>(key + k + 8 + pair);
          b0 = code_to_bf16(l & 255) | (code_to_bf16(l >> 8) << 16);
          b1 = code_to_bf16(h & 255) | (code_to_bf16(h >> 8) << 16);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          if (2 * j >= qn) continue;
          auto* q0 = &query[2 * j][head][k + pair];
          auto* q1 = &query[2 * j + 1][head][k + pair];
          unsigned a0 = *reinterpret_cast<unsigned*>(q0);
          unsigned a2 = *reinterpret_cast<unsigned*>(q0 + 8);
          unsigned a1 = 0, a3 = 0;
          if (2 * j + 1 < qn) {
            a1 = *reinterpret_cast<unsigned*>(q1);
            a3 = *reinterpret_cast<unsigned*>(q1 + 8);
          }
          auto& d = accum[j];
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
              : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
      }
      for (int r = 0; r < qn; ++r) {
        float* out =
            p.scores + (int64_t(start + r) * 8 + head) * p.score_stride;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int col = token0 + pair + c;
          float value = accum[r / 2][(r % 2) * 2 + c];
          if (col < length) out[col] = value;
          if (col <= length - qn + r)
            maxima[r] = fmaxf(
                maxima[r], __fmul_rn(__fmul_rn(value, alpha), float(M_LOG2E)));
        }
      }
    }
    for (int r = 0; r < qn; ++r) {
      float v = maxima[r];
      v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
      v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
      if (pair == 0) peaks[r][head][warp] = v;
    }
    __syncthreads();
    if (tid < qn * 8) {
      const int r = tid / 8, h = tid % 8;
      float peak = -INFINITY;
#pragma unroll
      for (int w = 0; w < 8; ++w) peak = fmaxf(peak, peaks[r][h][w]);
      p.factors[(int64_t(start + r) * 8 + h) * p.factor_stride + tile] = peak;
    }
    __syncthreads();
  }
}
