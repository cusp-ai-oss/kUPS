// Copyright 2024-2026 Cusp AI
// SPDX-License-Identifier: Apache-2.0

using Real = KUPS_REAL;
constexpr unsigned N = KUPS_N;
constexpr unsigned QUERY_SIZE = KUPS_QUERY_SIZE;
constexpr unsigned PERIODIC = KUPS_PERIODIC;
constexpr float EPSILON = KUPS_EPSILON;

template<class T>
__device__ __forceinline__ T squared_distance(const T* d, const Real* cell) {
    T distance2 = 0;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const T x = d[0] * T(cell[k]) + d[1] * T(cell[3 + k]) + d[2] * T(cell[6 + k]);
        distance2 += x * x;
    }
    return distance2;
}

__device__ __forceinline__ bool within_cutoff(const Real* positions, const float* packed,
                                              unsigned i, unsigned j, const Real* cell) {
    if (sizeof(Real) == sizeof(double)) {
        float approx[3];
        bool safe = true;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const float a = packed[3 * i + k];
            const float b = packed[3 * j + k];
            safe &= fabsf(a) <= 1 && fabsf(b) <= 1;
            const float delta = a - b;
            approx[k] = delta;
            if (PERIODIC & (1 << k)) {
                approx[k] -= nearbyintf(delta);
                // Rounding across a half-integer can change the image in a skew cell.
                safe &= fabsf(approx[k]) < 0.5f - 8 * EPSILON;
            }
        }
        const float r = sqrtf(squared_distance(approx, cell));
        const float cutoff = sqrtf(float(cell[9]));
        float scale = cutoff;
        #pragma unroll
        for (int k = 0; k < 9; ++k) scale = fmaxf(scale, fabsf(float(cell[k])));
        // In units of epsilon * scale, each component loses at most 12
        // from displacement rounding, 6 from the cell and 18 from the dot
        // product. Allow sqrt(3) times this plus norm and cutoff rounding.
        // The absolute floor covers underflow in the squared distances.
        const float error = 128 * EPSILON * scale + 1e-18f;
        if (safe && isfinite(r) && isfinite(cutoff) && fabsf(r - cutoff) > error) {
            return r < cutoff;
        }
    }
    Real d[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const Real delta = positions[3 * i + k] - positions[3 * j + k];
        d[k] = (PERIODIC & (1 << k)) ? delta - nearbyint(delta) : delta;
    }
    return squared_distance(d, cell) < cell[9];
}

// Each warp visits a key's sorted query range twice: first to count, then to write.
__device__ __forceinline__ void visit(const Real* positions, const float* packed, const int4* rows,
    const Real* geometry, const int* queries, int* counts, const int* offsets, int2* pairs) {
    const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const unsigned lane = threadIdx.x % 32;
    if (i >= N) return;
    const int4 row = rows[i];
    const Real* cell = geometry + 10 * i;
    const unsigned end = min(unsigned(row.w), QUERY_SIZE);
    unsigned total = pairs ? offsets[i] : 0;
    for (unsigned base = row.z; base < end; base += 32) {
        const unsigned cursor = base + lane;
        const int j = cursor < end ? queries[cursor] : N;
        const bool hit = unsigned(j) < N && rows[j].x == row.x && rows[j].y != row.y
                      && within_cutoff(positions, packed, i, j, cell);
        const unsigned mask = __ballot_sync(0xffffffff, hit);
        if (pairs && hit) {
            const unsigned slot = total + __popc(mask & ((1u << lane) - 1));
            // The wrapper clips all offsets to the output capacity before launch.
            if (slot < unsigned(offsets[i + 1])) pairs[slot] = make_int2(i, j);
        }
        total += __popc(mask);
    }
    if (counts && lane == 0) counts[i] = total;
}

extern "C" __global__ void count_neighbors(const Real* positions, const float* packed, const int4* rows,
    const Real* geometry, const int* queries, int* counts) {
    visit(positions, packed, rows, geometry, queries, counts, nullptr, nullptr);
}

extern "C" __global__ void write_neighbors(const Real* positions, const float* packed, const int4* rows,
    const Real* geometry, const int* queries, const int* offsets, int2* pairs) {
    visit(positions, packed, rows, geometry, queries, nullptr, offsets, pairs);
}

// A warp owns one upper-triangular 32 x 32 tile in stable system order.
// Ballots collect rows; each lane collects the corresponding transposed row.
extern "C" __global__ void dense_masks(const Real* positions, const float* packed, const int4* rows,
    const Real* geometry, const int* queries, unsigned* masks) {
    const unsigned a = blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32;
    const unsigned b = blockIdx.x;
    if (a > b) return;
    const unsigned lane = threadIdx.x % 32;
    const unsigned q = 32 * b + lane;
    const int j = q < N ? queries[q] : 0;
    const int4 col = rows[j];
    unsigned forward = 0, reverse = 0;
    #pragma unroll 4
    for (unsigned r = 0; r < 32; ++r) {
        const unsigned p = 32 * a + r;
        const int i = p < N ? queries[p] : 0;
        const int4 row = rows[i];
        // Capacity overflow can truncate one direction but not the other.
        const bool ij = unsigned(row.z) <= q && q < unsigned(row.w);
        const bool ji = unsigned(col.z) <= p && p < unsigned(col.w);
        const bool hit = p < q && q < N && (ij || ji) && row.x == col.x && row.y != col.y
                      && within_cutoff(positions, packed, i, j, geometry + 10 * j);
        const unsigned hits = __ballot_sync(0xffffffff, hit && ij);
        if (lane == r) forward = hits;
        if (hit && ji) reverse |= 1u << r;
    }
    const unsigned key = 32 * a + lane;
    if (key < N) masks[b * N + queries[key]] = a == b ? forward | reverse : forward;
    if (a != b && q < N) masks[a * N + j] = reverse;
}

extern "C" __global__ void dense_write(const int* queries, const unsigned* masks,
    const int* offsets, int2* pairs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int slot = offsets[i];
    const int end = offsets[i + 1];
    for (unsigned t = 0; t < (N + 31) / 32 && slot < end; ++t) {
        unsigned hits = masks[t * N + i];
        while (hits && slot < end) {
            const unsigned q = 32 * t + __ffs(hits) - 1;
            pairs[slot++] = make_int2(i, queries[q]);
            hits &= hits - 1;
        }
    }
}
