// Exact ID arithmetic for vector cores with 32-bit integer ALUs.
// Inputs and output are distinct, block-aligned UB tiles.
#pragma once

#include "binary_elewise_tiling.h"
#include "kernel_operator.h"

namespace dgl_ascend {
using dgl::aten::ascend::BinaryOp;

template <typename T, uint32_t Tile>
class VectorIdMath {
  using I32 = AscendC::LocalTensor<int32_t>;
  using Vec = AscendC::LocalTensor<T>;

 public:
  __aicore__ inline void Init(AscendC::TPipe* pipe) {
    static_assert(Tile % 64 == 0 && Tile <= 4096, "ID vector tile size");
    pipe->InitBuffer(
        buffer_, (sizeof(T) == 4 ? 1 : 15) * Tile * sizeof(int32_t));
    if constexpr (sizeof(T) == 8) {
      auto even = Lane(11), odd = Lane(12), packed = Lane(13);
      AscendC::CreateVecIndex(even, int32_t{0}, Tile);
      AscendC::Muls(even, even, int32_t{8}, Tile);
      AscendC::Adds(odd, even, int32_t{4}, Tile);
      // Index the concatenated [low words | high words] as little-endian pairs.
      AscendC::CreateVecIndex(packed, int32_t{0}, 2 * Tile);
      AscendC::ShiftRight(packed, packed, int32_t{1}, 2 * Tile);
      AscendC::Muls(packed, packed, int32_t{4}, 2 * Tile);
      uint64_t mask[2] = {0xaaaaaaaaaaaaaaaaULL, 0};
      AscendC::Adds(
          packed, packed, int32_t{4 * Tile}, mask,
          static_cast<uint8_t>(2 * Tile / 64), {1, 1, 8, 8});
      AscendC::PipeBarrier<PIPE_V>();
    }
  }

  __aicore__ inline void Apply(
      Vec out, Vec lhs, Vec rhs, uint32_t n, BinaryOp op) {
    if constexpr (sizeof(T) == 4) {
      auto a = lhs.template ReinterpretCast<int32_t>();
      auto b = rhs.template ReinterpretCast<int32_t>();
      auto y = out.template ReinterpretCast<int32_t>();
      switch (op) {
        case BinaryOp::Add:
          AscendC::Add(y, a, b, n);
          break;
        case BinaryOp::Sub:
          AscendC::Sub(y, a, b, n);
          break;
        case BinaryOp::Mul:
          AscendC::Mul(y, a, b, n);
          break;
        default:
          Compare32(y, a, b, Lane(0), n, op);
          break;
      }
    } else {
      auto al = Lane(0), ah = Lane(1), bl = Lane(2), bh = Lane(3);
      auto lo = Lane(4), hi = Lane(5);
      Split(lhs, al, ah, n);
      Split(rhs, bl, bh, n);
      AscendC::PipeBarrier<PIPE_V>();
      if (op == BinaryOp::Add || op == BinaryOp::Sub) {
        auto carry = Lane(6);
        if (op == BinaryOp::Add) {
          AscendC::Add(lo, al, bl, n);
          UnsignedLess(carry, lo, al, n);
          AscendC::Add(hi, ah, bh, n);
          AscendC::Add(hi, hi, carry, n);
        } else {
          UnsignedLess(carry, al, bl, n);
          AscendC::Sub(lo, al, bl, n);
          AscendC::Sub(hi, ah, bh, n);
          AscendC::Sub(hi, hi, carry, n);
        }
      } else if (op == BinaryOp::Mul) {
        Multiply(al, ah, bl, bh, lo, hi, n);
      } else {
        auto high_diff = Lane(6);
        NonEqual(high_diff, ah, bh, Lane(10), n);
        if (op == BinaryOp::EQ || op == BinaryOp::NE) {
          NonEqual(lo, al, bl, Lane(10), n);
          AscendC::Max(lo, lo, high_diff, n);
          if (op == BinaryOp::EQ) Invert(lo, n);
        } else {
          bool reverse = op == BinaryOp::GT || op == BinaryOp::LE;
          UnsignedLess(lo, reverse ? bl : al, reverse ? al : bl, n);
          Invert(high_diff, n);
          AscendC::Mul(lo, lo, high_diff, n);
          Less(hi, reverse ? bh : ah, reverse ? ah : bh, Lane(10), n);
          AscendC::Max(lo, lo, hi, n);
          if (op == BinaryOp::LE || op == BinaryOp::GE) Invert(lo, n);
        }
        AscendC::Duplicate(hi, int32_t{0}, n);
      }
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Gather(
          out.template ReinterpretCast<int32_t>(), lo,
          Lane(13).template ReinterpretCast<uint32_t>(), 0, 2 * n);
    }
    AscendC::PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void Negate64(Vec out, Vec x, uint32_t n) {
    static_assert(sizeof(T) == 8, "two-word negation");
    auto al = Lane(0), ah = Lane(1), borrow = Lane(2), lo = Lane(4),
         hi = Lane(5);
    Split(x, al, ah, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(lo, al, int32_t{-1}, n);
    AscendC::Min(borrow, al, lo, n);
    LogicalShift(borrow, borrow, 31, n);
    AscendC::Muls(hi, ah, int32_t{-1}, n);
    AscendC::Sub(hi, hi, borrow, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Gather(
        out.template ReinterpretCast<int32_t>(), lo,
        Lane(13).template ReinterpretCast<uint32_t>(), 0, 2 * n);
    AscendC::PipeBarrier<PIPE_V>();
  }

  // Restoring division across vector lanes. q starts as the unsigned
  // dividend and accumulates quotient bits; rem is always smaller than d.
  // All shifts/multiplies are on words, never on a floating-point ID.
  __aicore__ inline void DivMod(
      Vec out, Vec lhs, Vec rhs, uint32_t n, bool modulo, I32 workspace) {
    auto q = workspace, qh = q[Tile], d = qh[Tile], dh = d[Tile];
    auto rem = dh[Tile], rh = rem[Tile], xsign = rh[Tile], ysign = xsign[Tile];
    auto flag = ysign[Tile], upper = flag[Tile], aux = upper[Tile],
         scratch = aux[Tile];
    auto s1 = scratch[Tile], s2 = s1[Tile], s3 = s2[Tile];
    if constexpr (sizeof(T) == 8) {
      Split(lhs, q, qh, n);
      Split(rhs, d, dh, n);
    } else {
      AscendC::Adds(q, lhs.template ReinterpretCast<int32_t>(), int32_t{0}, n);
      AscendC::Adds(d, rhs.template ReinterpretCast<int32_t>(), int32_t{0}, n);
    }
    LogicalShift(xsign, sizeof(T) == 8 ? qh : q, 31, n);
    LogicalShift(ysign, sizeof(T) == 8 ? dh : d, 31, n);
    ConditionalNegate(q, qh, xsign, aux, scratch, s1, n);
    ConditionalNegate(d, dh, ysign, aux, scratch, s1, n);

    AscendC::Duplicate(rem, int32_t{0}, n);
    if constexpr (sizeof(T) == 8) AscendC::Duplicate(rh, int32_t{0}, n);
    // Bias the divisor once for unsigned compares on the signed word ALU.
    AscendC::Adds(s2, d, INT32_MIN, n);
    if constexpr (sizeof(T) == 8) AscendC::Adds(s3, dh, INT32_MIN, n);
    // Skip the common leading zeros of the dividend tile. The exponent of
    // the maximum determines an upper bound without converting any quotient
    // or remainder to floating point. Rounding up adds at most one iteration.
    uint32_t used = 0;
    if constexpr (sizeof(T) == 8) {
      auto exponent = Exponent<true>(qh, aux, scratch, s1, n);
      if (exponent) used = 32 + exponent - 126;
    }
    if (!used) {
      LogicalShift(upper, q, 1, n);
      auto exponent = Exponent<true>(upper, aux, scratch, s1, n);
      used = exponent ? exponent - 125 : 1;
      if (used > 32) used = 32;
    }
    bool narrow_divisor = false;
    if constexpr (sizeof(T) == 8) {
      // If every high divisor word is nonzero, the leading dividend bits
      // below the smallest divisor can go directly into the remainder.
      const uint32_t exp = Exponent<false>(dh, aux, scratch, s1, n);
      if (exp) {
        const uint32_t lower_bits = 32 + (exp > 127 ? exp - 128 : 0);
        used = used > lower_bits ? used - lower_bits : 0;
        if (used >= 32) {
          LogicalShift(rem, qh, used - 32, n);
        } else if (used) {
          LogicalShift(rh, qh, used, n);
          LogicalShift(rem, q, used, n);
          AscendC::ShiftLeft(aux, qh, static_cast<int32_t>(32 - used), n);
          AscendC::Add(rem, rem, aux, n);
        } else {
          AscendC::Adds(rem, q, int32_t{0}, n);
          AscendC::Adds(rh, qh, int32_t{0}, n);
        }
      } else if (!Exponent<true>(dh, aux, scratch, s1, n)) {
        LogicalShift(upper, d, 31, n);
        narrow_divisor = !Exponent<true>(upper, aux, scratch, s1, n);
      }
    }
    const uint32_t skip = sizeof(T) * 8 - used;
    if constexpr (sizeof(T) == 8) {
      if (skip == 64) {
        AscendC::Duplicate(qh, int32_t{0}, n);
        AscendC::Duplicate(q, int32_t{0}, n);
      } else if (skip >= 32) {
        AscendC::ShiftLeft(qh, q, static_cast<int32_t>(skip - 32), n);
        AscendC::Duplicate(q, int32_t{0}, n);
      } else if (skip) {
        LogicalShift(aux, q, 32 - skip, n);
        AscendC::ShiftLeft(qh, qh, static_cast<int32_t>(skip), n);
        AscendC::Add(qh, qh, aux, n);
        AscendC::ShiftLeft(q, q, static_cast<int32_t>(skip), n);
      }
    } else if (skip) {
      AscendC::ShiftLeft(q, q, static_cast<int32_t>(skip), n);
    }
    for (uint32_t bit = 0; bit < used; ++bit) {
      LogicalShift(upper, sizeof(T) == 8 ? qh : q, 31, n);
      if constexpr (sizeof(T) == 8) {
        LogicalShift(aux, q, 31, n);
        AscendC::ShiftLeft(qh, qh, int32_t{1}, n);
        AscendC::Add(qh, qh, aux, n);
        if (!narrow_divisor) {
          LogicalShift(aux, rem, 31, n);
          AscendC::ShiftLeft(rh, rh, int32_t{1}, n);
          AscendC::Add(rh, rh, aux, n);
        }
      }
      AscendC::ShiftLeft(q, q, int32_t{1}, n);
      AscendC::ShiftLeft(rem, rem, int32_t{1}, n);
      AscendC::Add(rem, rem, upper, n);
      AscendC::Adds(aux, rem, INT32_MIN, n);
      Less(flag, aux, s2, scratch, n);  // Borrow if the divisor is subtracted.
      if (sizeof(T) == 8 && !narrow_divisor) {
        AscendC::Adds(aux, rh, INT32_MIN, n);
        Less(
            upper, s3, aux, scratch,
            n);  // High remainder word > high divisor word.
        NonEqual(s1, rh, dh, scratch, n);
        Invert(s1, n);
        AscendC::Muls(aux, flag, int32_t{-1}, n);
        AscendC::Adds(aux, aux, int32_t{1}, n);
        AscendC::Mul(aux, aux, s1, n);
        AscendC::Max(
            upper, upper, aux, n);  // ge = high > or (equal and low >=).
        AscendC::Mul(aux, dh, upper, n);
        AscendC::Sub(rh, rh, aux, n);
        AscendC::Mul(aux, flag, upper, n);
        AscendC::Sub(rh, rh, aux, n);
      } else {
        AscendC::Muls(upper, flag, int32_t{-1}, n);
        AscendC::Adds(upper, upper, int32_t{1}, n);
      }
      AscendC::Mul(aux, d, upper, n);
      AscendC::Sub(rem, rem, aux, n);
      AscendC::Add(q, q, upper, n);
    }
    if (!modulo) NonEqual(xsign, xsign, ysign, scratch, n);
    auto lo = modulo ? rem : q, hi = modulo ? rh : qh;
    ConditionalNegate(lo, hi, xsign, aux, scratch, s1, n);
    if constexpr (sizeof(T) == 8) {
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Gather(
          out.template ReinterpretCast<int32_t>(), lo,
          Lane(13).template ReinterpretCast<uint32_t>(), 0, 2 * n);
    } else {
      AscendC::Adds(out.template ReinterpretCast<int32_t>(), lo, int32_t{0}, n);
    }
    AscendC::PipeBarrier<PIPE_V>();
  }

 private:
  __aicore__ inline I32 Lane(uint32_t index) {
    return buffer_.template Get<int32_t>()[index * Tile];
  }
  __aicore__ inline void Split(Vec value, I32 lo, I32 hi, uint32_t n) {
    auto words = value.template ReinterpretCast<int32_t>();
    AscendC::Gather(
        lo, words, Lane(11).template ReinterpretCast<uint32_t>(), 0, n);
    AscendC::Gather(
        hi, words, Lane(12).template ReinterpretCast<uint32_t>(), 0, n);
  }
  __aicore__ inline void LogicalShift(
      I32 out, I32 in, uint32_t shift, uint32_t n) {
    AscendC::ShiftRight(
        out.template ReinterpretCast<uint32_t>(),
        in.template ReinterpretCast<uint32_t>(), shift, n);
  }
  template <bool Maximum>
  __aicore__ inline uint32_t Exponent(
      I32 word, I32 values, I32 work, I32 maximum, uint32_t n) {
    auto f = values.template ReinterpretCast<float>();
    AscendC::Cast(f, word, AscendC::RoundMode::CAST_RINT, n);
    AscendC::Abs(f, f, n);
    if constexpr (Maximum)
      AscendC::ReduceMax(
          maximum.template ReinterpretCast<float>(), f,
          work.template ReinterpretCast<float>(), n);
    else
      AscendC::ReduceMin(
          maximum.template ReinterpretCast<float>(), f,
          work.template ReinterpretCast<float>(), n);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    return (maximum.template ReinterpretCast<uint32_t>().GetValue(0) >> 23) &
           255;
  }
  __aicore__ inline void NonEqual(I32 y, I32 a, I32 b, I32 tmp, uint32_t n) {
    AscendC::Sub(y, a, b, n);
    AscendC::Muls(tmp, y, int32_t{-1}, n);
    AscendC::Min(
        y, y, tmp,
        n);  // Negative for every nonzero difference, including INT_MIN.
    LogicalShift(y, y, 31, n);
  }
  __aicore__ inline void Invert(I32 y, uint32_t n) {
    AscendC::Muls(y, y, int32_t{-1}, n);
    AscendC::Adds(y, y, int32_t{1}, n);
  }
  __aicore__ inline void Less(I32 y, I32 a, I32 b, I32 tmp, uint32_t n) {
    AscendC::Min(y, a, b, n);
    NonEqual(y, y, b, tmp, n);
  }
  __aicore__ inline void UnsignedLess(I32 y, I32 a, I32 b, uint32_t n) {
    // Adding 2^31 converts unsigned word order to signed word order.
    AscendC::Adds(Lane(7), a, INT32_MIN, n);
    AscendC::Adds(Lane(8), b, INT32_MIN, n);
    Less(y, Lane(7), Lane(8), Lane(10), n);
  }
  __aicore__ inline void Compare32(
      I32 y, I32 a, I32 b, I32 tmp, uint32_t n, BinaryOp op) {
    if (op == BinaryOp::EQ || op == BinaryOp::NE)
      NonEqual(y, a, b, tmp, n);
    else if (op == BinaryOp::GT || op == BinaryOp::LE)
      Less(y, b, a, tmp, n);
    else
      Less(y, a, b, tmp, n);
    if (op == BinaryOp::EQ || op == BinaryOp::LE || op == BinaryOp::GE)
      Invert(y, n);
  }
  __aicore__ inline void LowHalf(I32 y, I32 x, uint32_t n) {
    AscendC::ShiftLeft(y, x, int32_t{16}, n);
    LogicalShift(y, y, 16, n);
  }
  __aicore__ inline void ConditionalNegate(
      I32 lo, I32 hi, I32 sign, I32 factor, I32 borrow, I32 tmp, uint32_t n) {
    AscendC::Muls(factor, sign, int32_t{-2}, n);
    AscendC::Adds(factor, factor, int32_t{1}, n);
    if constexpr (sizeof(T) == 8) {
      AscendC::Muls(tmp, lo, int32_t{-1}, n);
      AscendC::Min(borrow, tmp, lo, n);
      LogicalShift(borrow, borrow, 31, n);
      AscendC::Mul(borrow, borrow, sign, n);
      AscendC::Mul(hi, hi, factor, n);
      AscendC::Sub(hi, hi, borrow, n);
    }
    AscendC::Mul(lo, lo, factor, n);
  }
  __aicore__ inline void Multiply(
      I32 al, I32 ah, I32 bl, I32 bh, I32 lo, I32 hi, uint32_t n) {
    // Form the upper word of al * bl from 16-bit products. The lower word
    // and the cross products are ordinary wrapping int32 multiplies.
    auto a0 = Lane(6), a1 = Lane(7), b0 = Lane(8), b1 = Lane(9), tmp = Lane(10);
    LowHalf(a0, al, n);
    LogicalShift(a1, al, 16, n);
    LowHalf(b0, bl, n);
    LogicalShift(b1, bl, 16, n);
    AscendC::Mul(tmp, a0, b0, n);
    LogicalShift(tmp, tmp, 16, n);
    AscendC::Mul(lo, a1, b0, n);
    AscendC::Add(lo, lo, tmp, n);
    LogicalShift(hi, lo, 16, n);
    LowHalf(lo, lo, n);
    AscendC::Mul(tmp, a0, b1, n);
    AscendC::Add(lo, lo, tmp, n);
    LogicalShift(lo, lo, 16, n);
    AscendC::Add(hi, hi, lo, n);
    AscendC::Mul(tmp, a1, b1, n);
    AscendC::Add(hi, hi, tmp, n);
    AscendC::Mul(tmp, ah, bl, n);
    AscendC::Add(hi, hi, tmp, n);
    AscendC::Mul(tmp, al, bh, n);
    AscendC::Add(hi, hi, tmp, n);
    AscendC::Mul(lo, al, bl, n);
  }

  AscendC::TBuf<AscendC::TPosition::VECCALC> buffer_;
};
}  // namespace dgl_ascend
