#ifndef DGL_ARRAY_ASCEND_METIS_DEVICE_H_
#define DGL_ARRAY_ASCEND_METIS_DEVICE_H_

#include <stdint.h>

/* Argument block shared by the host launcher and the embedded AI CPU library.
 */
typedef struct {
  const int64_t *indptr, *indices, *types;
  int64_t *part, *status;
  int64_t nodes, edges, parts, type_count;
  uint32_t recursive, volume, balance_edges;
} DglMetisArgs;

#endif
