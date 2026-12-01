#include "device.h"

#include <metis.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

/*
 * Match DGL's GK_CSR_SYM_SUM structural ordering. Keep the input row, then
 * append unmatched reverse neighbors in row order. Size scratch by edge
 * count, including parallel edges, and keep every index 64-bit.
 */
static int MakeSymmetric(const DglMetisArgs *a, idx_t *ptr, idx_t *col) {
  const int64_t n = a->nodes, m = a->edges;
  int64_t *reverse_ptr = calloc(n + 1, sizeof(int64_t));
  int64_t *reverse_col = malloc((m ? m : 1) * sizeof(int64_t));
  uint8_t *marked = calloc(n, 1);
  int rc = METIS_ERROR_MEMORY;
  if (!reverse_ptr || !reverse_col || !marked) goto done;
  rc = METIS_ERROR_INPUT;
  if (a->indptr[0] != 0 || a->indptr[n] != m) goto done;
  for (int64_t u = 0; u < n; ++u) {
    if (a->indptr[u + 1] < a->indptr[u] || a->indptr[u + 1] > m) goto done;
    for (int64_t e = a->indptr[u]; e < a->indptr[u + 1]; ++e) {
      const int64_t v = a->indices[e];
      if (v < 0 || v >= n) goto done;
      ++reverse_ptr[v + 1];
    }
  }
  for (int64_t i = 1; i <= n; ++i) reverse_ptr[i] += reverse_ptr[i - 1];
  for (int64_t u = 0; u < n; ++u)
    for (int64_t e = a->indptr[u]; e < a->indptr[u + 1]; ++e)
      reverse_col[reverse_ptr[a->indices[e]]++] = u;
  memmove(reverse_ptr + 1, reverse_ptr, n * sizeof(*reverse_ptr));
  reverse_ptr[0] = 0;
  int64_t tail = 0;
  for (int64_t u = 0; u < n; ++u) {
    ptr[u] = tail;
    const int64_t begin = a->indptr[u], end = a->indptr[u + 1];
    if (end != begin) {
      memcpy(col + tail, a->indices + begin, (end - begin) * sizeof(*col));
      tail += end - begin;
    }
    for (int64_t e = begin; e < end; ++e) marked[a->indices[e]] = 1;
    for (int64_t e = reverse_ptr[u]; e < reverse_ptr[u + 1]; ++e) {
      const int64_t v = reverse_col[e];
      if (marked[v])
        marked[v] = 0;
      else
        col[tail++] = v;
    }
    for (int64_t e = a->indptr[u]; e < a->indptr[u + 1]; ++e)
      marked[a->indices[e]] = 0;
  }
  ptr[n] = tail;
  rc = METIS_OK;
done:
  free(reverse_ptr);
  free(reverse_col);
  free(marked);
  return rc;
}

__attribute__((visibility("default"))) uint32_t DglMetisPartition(
    void *opaque) {
  DglMetisArgs *a = opaque;
  idx_t n = a->nodes, k = a->parts, objective = 0;
  idx_t constraints =
      a->type_count ? a->type_count * (1 + a->balance_edges) : 1;
  idx_t *ptr = malloc((n + 1) * sizeof(idx_t));
  idx_t *col = malloc((a->edges ? a->edges * 2 : 1) * sizeof(idx_t));
  idx_t *weights = NULL;
  int rc = METIS_ERROR_MEMORY;
  if (!ptr || !col) goto done;
  if (a->type_count || a->balance_edges) {
    weights = calloc(n * constraints, sizeof(idx_t));
    if (!weights) goto done;
  }
  rc = MakeSymmetric(a, ptr, col);
  if (rc != METIS_OK) goto done;
  if (weights) {
    for (idx_t u = 0; u < n; ++u) {
      idx_t t = a->type_count ? a->types[u] : 0;
      if (t < 0 || t >= constraints || (a->type_count && t >= a->type_count)) {
        rc = METIS_ERROR_INPUT;
        goto done;
      }
      if (a->type_count) weights[u * constraints + t] = 1;
      if (a->balance_edges)
        weights[u * constraints + a->type_count + t] =
            a->indptr[u + 1] - a->indptr[u];
    }
  }
  idx_t options[METIS_NOPTIONS];
  METIS_SetDefaultOptions(options);
  /* AI CPU scratch is device memory. Keep coarse graph levels in memory
   * instead of spilling them into the embedded processor's filesystem. */
  options[METIS_OPTION_ONDISK] = 0;
  options[METIS_OPTION_NITER] = 1;
  options[METIS_OPTION_NIPARTS] = 1;
  options[METIS_OPTION_DROPEDGES] = 1;
  options[METIS_OPTION_OBJTYPE] =
      a->volume ? METIS_OBJTYPE_VOL : METIS_OBJTYPE_CUT;
  rc = (a->recursive ? METIS_PartGraphRecursive : METIS_PartGraphKway)(
      &n, &constraints, ptr, col, weights, NULL, NULL, &k, NULL, NULL, options,
      &objective, a->part);
done:
  free(ptr);
  free(col);
  free(weights);
  a->status[0] = rc;
  a->status[1] = objective;
  return 0;
}
