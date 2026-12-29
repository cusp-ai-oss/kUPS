// Copyright 2024-2026 Cusp AI
// SPDX-License-Identifier: Apache-2.0

// One warp per source. Each row retains its original slots, including gaps
// left by pairs outside the physical cutoff.
extern "C" __global__ void mask_skin(const unsigned* offsets, const unsigned* codes,
    const double* positions, const double* wraps, const unsigned* systems,
    const double* cells, const double* cutoff2, longlong2* out, double* images) {
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned i = tid / 32;
    for (unsigned e = offsets[KUPS_N] + tid; e < KUPS_EDGES; e += gridDim.x * blockDim.x) {
        out[e] = make_longlong2(KUPS_N, KUPS_N);
        #pragma unroll
        for (unsigned k=0; k<3; ++k) images[3*e+k] = 0;
    }
    if (i >= KUPS_N) return;
    const unsigned s = systems[i];
    const double* h = cells + 9 * (s < KUPS_SYSTEMS ? s : 0);
    for (unsigned e = offsets[i] + threadIdx.x % 32; e < offsets[i+1]; e += 32) {
        const unsigned code = codes[e];
        const unsigned j = code % 65536;
        if (s >= KUPS_SYSTEMS || j >= KUPS_N || systems[j] >= KUPS_SYSTEMS) {
            out[e] = make_longlong2(KUPS_N, KUPS_N);
            #pragma unroll
            for (unsigned k=0; k<3; ++k) images[3*e+k] = 0;
            continue;
        }
        unsigned image = code / 65536;
        double d[3], shift[3];
        #pragma unroll
        for (unsigned k=0; k<3; ++k) {
            const int stored = int(image % 32) - 16;
            image /= 32;
            shift[k] = stored + (wraps[3*j+k] - wraps[3*i+k]);
            d[k] = positions[3*i+k] - positions[3*j+k] - shift[k];
        }
        const double x = d[0]*h[0] + d[1]*h[3] + d[2]*h[6];
        const double y = d[1]*h[4] + d[2]*h[7];
        const double z = d[2]*h[8];
        const bool keep = x*x + y*y + z*z < cutoff2[s];
        out[e] = keep ? make_longlong2(i,j) : make_longlong2(KUPS_N,KUPS_N);
        #pragma unroll
        for (unsigned k=0; k<3; ++k) images[3*e+k] = keep ? shift[k] : 0;
    }
}
