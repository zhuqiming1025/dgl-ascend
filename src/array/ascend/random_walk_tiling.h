#ifndef DGL_ARRAY_ASCEND_RANDOM_WALK_TILING_H_
#define DGL_ARRAY_ASCEND_RANDOM_WALK_TILING_H_

#include <cstdint>

// Device pointers for the relation traversed at this metapath step.
struct RandomWalkStep {
  uint64_t indptr, indices, eids, weights;
  int64_t rows;
  uint32_t weightBits, sorted;
  uint64_t returnParam, exploreParam;  // node2vec p and q, encoded as FP64.
};
#endif
