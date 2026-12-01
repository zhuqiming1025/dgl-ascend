#ifndef DGL_ARRAY_ASCEND_FLOAT_TYPE_SWITCH_H_
#define DGL_ARRAY_ASCEND_FLOAT_TYPE_SWITCH_H_

#include <dgl/aten/macro.h>

// Use uint16_t for the storage type of 16-bit Ascend features. The device
// implementations distinguish IEEE half from bfloat16 using the tensor dtype.
#ifdef DGL_USE_ASCEND
#define DGL_FLOAT_TYPE_SWITCH_ASCEND(val, FloatType, XPU, name, ...)       \
  do {                                                                    \
    if (XPU == kDGLAscend && (val).code == kDGLBfloat && (val).bits == 16) { \
      using FloatType = uint16_t;                                         \
      { __VA_ARGS__ }                                                     \
    } else {                                                              \
      ATEN_FLOAT_TYPE_SWITCH_16BITS(val, FloatType, XPU, name, __VA_ARGS__); \
    }                                                                     \
  } while (0)
#else
#define DGL_FLOAT_TYPE_SWITCH_ASCEND ATEN_FLOAT_TYPE_SWITCH_16BITS
#endif

#endif  // DGL_ARRAY_ASCEND_FLOAT_TYPE_SWITCH_H_
