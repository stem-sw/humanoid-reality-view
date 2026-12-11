#include <math.h>
#include <stdint.h>
#include <string.h>

/* Runs and points are visited in original VBO order, including ties in the
   5 mm depth buckets. The final draw uses one globally depth-sorted list. */
int living_order(const float *xyz, const int32_t *starts, const int32_t *cells,
                 int runs, const uint8_t *visible, const float *r, const float *shift,
                 float tx, float ty, uint32_t *ids, int32_t *keys, uint32_t *out,
                 int32_t *counts, int capacity) {
    int n = 0, min_key = INT32_MAX, max_key = INT32_MIN;
    for (int k = 0; k < runs; ++k) {
        if (!visible[cells[k]]) continue;
        for (int i = starts[k]; i < starts[k + 1]; ++i) {
            const float *v = xyz + 3*i;
            float z = shift[2] - fmaf(v[2],r[8],fmaf(v[1],r[5],v[0]*r[2]));
            if (z <= .1f) continue;
            float x = fmaf(v[2],r[6],fmaf(v[1],r[3],v[0]*r[0])) - shift[0];
            float y = fmaf(v[2],r[7],fmaf(v[1],r[4],v[0]*r[1])) - shift[1];
            if (fabsf(x) >= z*tx + .15f || fabsf(y) >= z*ty + .15f) continue;
            int key = (int)(z * 200.f);
            if (key < min_key) min_key = key;
            if (key > max_key) max_key = key;
            ids[n] = i;
            keys[n++] = key;
        }
    }
    if (!n) return 0;
    int bins = max_key - min_key + 1;
    if (bins > capacity) return -1;
    memset(counts, 0, bins * sizeof(*counts));
    for (int i = 0; i < n; ++i) counts[max_key - keys[i]]++;
    int offset = 0;
    for (int b = 0; b < bins; ++b) {
        int count = counts[b];
        counts[b] = offset;
        offset += count;
    }
    for (int i = 0; i < n; ++i) out[counts[max_key - keys[i]]++] = ids[i];
    return n;
}
