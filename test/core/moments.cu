// Copyright 2024-2026 Cusp AI
// SPDX-License-Identifier: Apache-2.0

#ifndef REAL
#define REAL float
#endif

extern "C" __global__ void squares(const REAL *x, REAL *sum_sq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    sum_sq[i] += x[i] * x[i];
}

extern "C" __global__ void moments(const REAL *x, REAL *sum, REAL *sum_sq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    sum[i] += x[i];
    sum_sq[i] += x[i] * x[i];
}
