// src/kernels/cpu/iq_rows.inc - the row loops over a file's row_dot<TY, NT> (iq_avx512.cpp's, and iq_avx2_rows.inl's
// in both its copies): gate/up rows to SwiGLU (gu_rows, gu_rows_nt for 1-8 tokens) and plain rows (dot_rows,
// dot_rows_nt).  Included INSIDE the file's anonymous namespace, after its row_dot and with its LAMINA_ROWS_FN (the
// functions' target attribute, or nothing): they are compiled with the file's /arch flags, and the anonymous namespace
// keeps every instantiation to it.

template <int TY, int NT>
LAMINA_ROWS_FN void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                            float* const* ff, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<TY, NT>(blob + (size_t) r * gu_row, nb, y, g);
        row_dot<TY, NT>(blob + up_off + (size_t) r * gu_row, nb, y, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = swiglu(g[t], u[t]);
    }
}

template <int TY, int NT>
LAMINA_ROWS_FN void dot_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out,
                             int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<TY, NT>(w + (size_t) r * row_bytes, n / QK_K, y, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

template <int TY>
LAMINA_ROWS_FN void gu_rows_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                               float* const* ff, int r0, int r1) {
    static_assert(MAXT <= 8, "a case a token count");
    switch (nt) {
        case 1: gu_rows<TY, 1>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 2: gu_rows<TY, 2>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 3: gu_rows<TY, 3>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 4: gu_rows<TY, 4>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 5: gu_rows<TY, 5>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 6: gu_rows<TY, 6>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 7: gu_rows<TY, 7>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: gu_rows<TY, 8>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
    }
}

template <int TY>
LAMINA_ROWS_FN void dot_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                                float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: dot_rows<TY, 1>(w, row_bytes, n, act, out, r0, r1); break;
        case 2: dot_rows<TY, 2>(w, row_bytes, n, act, out, r0, r1); break;
        case 3: dot_rows<TY, 3>(w, row_bytes, n, act, out, r0, r1); break;
        case 4: dot_rows<TY, 4>(w, row_bytes, n, act, out, r0, r1); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 4) {
                const int k = nt - t0 < 4 ? nt - t0 : 4;
                dot_rows_nt<TY>(k, w, row_bytes, n, act + t0, out + t0, r0, r1);
            }
    }
}
