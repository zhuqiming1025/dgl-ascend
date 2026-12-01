#ifndef DGL_ARRAY_ASCEND_FP64_ARITHMETIC_H_
#define DGL_ARRAY_ASCEND_FP64_ARITHMETIC_H_

#include "kernel_operator.h"

constexpr uint64_t kFp64FractionMask = (1ULL << 52) - 1;
constexpr uint64_t kFp64HiddenBit = 1ULL << 52;
constexpr uint64_t kFp64QuietBit = 1ULL << 51;

__aicore__ inline uint64_t ShiftRightJam(uint64_t value, uint32_t distance)
{
    if (distance == 0) {
        return value;
    }
    if (distance < 64) {
        const uint64_t lostMask = (1ULL << distance) - 1;
        return (value >> distance) | ((value & lostMask) != 0 ? 1ULL : 0ULL);
    }
    return value != 0 ? 1ULL : 0ULL;
}


// 拆解 Double 数据类型进行相加
__aicore__ inline uint64_t AddFp64Bits(uint64_t lhsBits, uint64_t rhsBits)
{
    constexpr uint64_t magnitudeMask = 0x7fffffffffffffffULL;
    constexpr uint64_t infinityBits = 0x7ff0000000000000ULL;

    // 排序前处理 NaN，保留原始左操作数的优先级。
    if ((lhsBits & magnitudeMask) > infinityBits) return lhsBits | kFp64QuietBit;
    if ((rhsBits & magnitudeMask) > infinityBits) return rhsBits | kFp64QuietBit;

    // 去掉符号位后，位模式的大小顺序与绝对值一致。
    if ((lhsBits & magnitudeMask) < (rhsBits & magnitudeMask)) {
        const uint64_t savedBits = lhsBits;
        lhsBits = rhsBits;
        rhsBits = savedBits;
    }
    if ((lhsBits & magnitudeMask) == infinityBits) {
        if ((rhsBits & magnitudeMask) == infinityBits && (lhsBits >> 63) != (rhsBits >> 63)) {
            return 0x7ff8000000000000ULL;
        }
        return lhsBits;
    }
    if ((rhsBits & magnitudeMask) == 0) {
        // 两个零相加时，仅 -0 + -0 得到 -0。
        return (lhsBits & magnitudeMask) == 0 ? (lhsBits & rhsBits) : lhsBits;
    }

    const uint32_t lhsSign = static_cast<uint32_t>(lhsBits >> 63);
    const uint32_t rhsSign = static_cast<uint32_t>(rhsBits >> 63);
    uint32_t lhsExponent = static_cast<uint32_t>((lhsBits >> 52) & 0x7ffULL);
    uint32_t rhsExponent = static_cast<uint32_t>((rhsBits >> 52) & 0x7ffULL);
    uint64_t lhsSignificand = (lhsBits & kFp64FractionMask) | (lhsExponent == 0 ? 0ULL : kFp64HiddenBit);
    uint64_t rhsSignificand = (rhsBits & kFp64FractionMask) | (rhsExponent == 0 ? 0ULL : kFp64HiddenBit);
    // 非规格化数没有隐藏位，其有效指数与最小规格化数相同。
    lhsExponent = lhsExponent == 0 ? 1 : lhsExponent;
    rhsExponent = rhsExponent == 0 ? 1 : rhsExponent;

    // 低三位用于 guard、round、sticky 舍入。
    lhsSignificand <<= 3;
    rhsSignificand = ShiftRightJam(rhsSignificand << 3, lhsExponent - rhsExponent);
    uint64_t resultSignificand = 0;
    uint32_t resultExponent = lhsExponent;

    if (lhsSign == rhsSign) {
        resultSignificand = lhsSignificand + rhsSignificand;
        if ((resultSignificand & (1ULL << 56)) != 0) {
            resultSignificand = ShiftRightJam(resultSignificand, 1);
            ++resultExponent;
        }
    } else {
        resultSignificand = lhsSignificand - rhsSignificand;
        if (resultSignificand == 0) {
            return 0;
        }
        // 将最高有效位移到 bit 55，并在指数降到 1 时保留非规格化结果。
        const uint32_t leadingZeros = static_cast<uint32_t>(AscendC::CountLeadingZero(resultSignificand)) - 8;
        const uint32_t normalizeShift = leadingZeros < resultExponent ? leadingZeros : resultExponent - 1;
        resultSignificand <<= normalizeShift;
        resultExponent -= normalizeShift;
    }

    const uint32_t roundBits = static_cast<uint32_t>(resultSignificand & 7ULL);
    uint64_t roundedSignificand = resultSignificand >> 3;
    if (roundBits > 4U || (roundBits == 4U && (roundedSignificand & 1ULL) != 0)) {
        ++roundedSignificand;
        if ((roundedSignificand & (1ULL << 53)) != 0) {
            roundedSignificand >>= 1;
            ++resultExponent;
        }
    }

    if (resultExponent >= 0x7ffU) {
        return (static_cast<uint64_t>(lhsSign) << 63) | infinityBits;
    }
    const uint64_t storedExponent = resultExponent == 1 && roundedSignificand < kFp64HiddenBit ? 0ULL : resultExponent;
    return (static_cast<uint64_t>(lhsSign) << 63) | (storedExponent << 52) |
           (roundedSignificand & kFp64FractionMask);
}

__aicore__ inline uint64_t SubFp64Bits(uint64_t lhsBits, uint64_t rhsBits)
{
    // Negate finite values and infinities, preserving a NaN's original sign.
    if ((lhsBits & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL)
        return lhsBits | kFp64QuietBit;
    if ((rhsBits & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL)
        return rhsBits | kFp64QuietBit;
    return AddFp64Bits(lhsBits, rhsBits ^ (1ULL << 63));
}

__aicore__ inline uint64_t NormalizeFp64Bits(uint64_t bits, int32_t &exponent)
{
    exponent = static_cast<int32_t>((bits >> 52) & 0x7ffULL);
    uint64_t significand = bits & kFp64FractionMask;
    if (exponent != 0) return significand | kFp64HiddenBit;
    const uint32_t shift =
        static_cast<uint32_t>(AscendC::CountLeadingZero(significand)) - 11;
    exponent = 1 - static_cast<int32_t>(shift);
    return significand << shift;
}

__aicore__ inline uint64_t RoundFp64Bits(
    uint64_t sign, int32_t exponent, uint64_t significand)
{
    if (exponent <= 0) {
        significand = ShiftRightJam(significand, static_cast<uint32_t>(1 - exponent));
        exponent = 1;
    }
    const uint32_t roundBits = static_cast<uint32_t>(significand & 7ULL);
    uint64_t rounded = significand >> 3;
    if (roundBits > 4U || (roundBits == 4U && (rounded & 1ULL) != 0)) {
        ++rounded;
        if ((rounded & (1ULL << 53)) != 0) {
            rounded >>= 1;
            ++exponent;
        }
    }
    if (exponent >= 0x7ff) return sign | 0x7ff0000000000000ULL;
    const uint64_t storedExponent =
        exponent == 1 && rounded < kFp64HiddenBit ? 0ULL : static_cast<uint64_t>(exponent);
    return sign | (storedExponent << 52) | (rounded & kFp64FractionMask);
}

__aicore__ inline uint64_t MulFp64Bits(uint64_t lhsBits, uint64_t rhsBits)
{
    constexpr uint64_t magnitudeMask = 0x7fffffffffffffffULL;
    constexpr uint64_t infinityBits = 0x7ff0000000000000ULL;
    const uint64_t lhsMagnitude = lhsBits & magnitudeMask;
    const uint64_t rhsMagnitude = rhsBits & magnitudeMask;
    const uint64_t sign = (lhsBits ^ rhsBits) & (1ULL << 63);
    if (lhsMagnitude > infinityBits) return lhsBits | kFp64QuietBit;
    if (rhsMagnitude > infinityBits) return rhsBits | kFp64QuietBit;
    if (lhsMagnitude == infinityBits || rhsMagnitude == infinityBits) {
        if (lhsMagnitude == 0 || rhsMagnitude == 0) return infinityBits | kFp64QuietBit;
        return sign | infinityBits;
    }
    if (lhsMagnitude == 0 || rhsMagnitude == 0) return sign;

    int32_t lhsExponent, rhsExponent;
    const uint64_t lhsSignificand = NormalizeFp64Bits(lhsBits, lhsExponent);
    const uint64_t rhsSignificand = NormalizeFp64Bits(rhsBits, rhsExponent);
    constexpr uint64_t lowMask = 0xffffffffULL;
    const uint64_t product00 = (lhsSignificand & lowMask) * (rhsSignificand & lowMask);
    const uint64_t product01 = (lhsSignificand & lowMask) * (rhsSignificand >> 32);
    const uint64_t product10 = (lhsSignificand >> 32) * (rhsSignificand & lowMask);
    const uint64_t product11 = (lhsSignificand >> 32) * (rhsSignificand >> 32);
    const uint64_t middle =
        (product00 >> 32) + (product01 & lowMask) + (product10 & lowMask);
    const uint64_t low = (middle << 32) | (product00 & lowMask);
    const uint64_t high =
        product11 + (product01 >> 32) + (product10 >> 32) + (middle >> 32);
    // The exact 106-bit product has its leading bit at position 104 or 105.
    const uint32_t carry = static_cast<uint32_t>((high >> 41) & 1ULL);
    const uint32_t shift = 49 + carry;
    const uint64_t significand = (high << (64 - shift)) | (low >> shift) |
        ((low & ((1ULL << shift) - 1)) != 0 ? 1ULL : 0ULL);
    return RoundFp64Bits(
        sign, lhsExponent + rhsExponent - 1023 + static_cast<int32_t>(carry), significand);
}

__aicore__ inline uint64_t DivFp64Bits(uint64_t lhsBits, uint64_t rhsBits)
{
    constexpr uint64_t magnitudeMask = 0x7fffffffffffffffULL;
    constexpr uint64_t infinityBits = 0x7ff0000000000000ULL;
    const uint64_t lhsMagnitude = lhsBits & magnitudeMask;
    const uint64_t rhsMagnitude = rhsBits & magnitudeMask;
    const uint64_t sign = (lhsBits ^ rhsBits) & (1ULL << 63);
    if (lhsMagnitude > infinityBits) return lhsBits | kFp64QuietBit;
    if (rhsMagnitude > infinityBits) return rhsBits | kFp64QuietBit;
    if ((lhsMagnitude == 0 && rhsMagnitude == 0) ||
        (lhsMagnitude == infinityBits && rhsMagnitude == infinityBits))
        return infinityBits | kFp64QuietBit;
    if (lhsMagnitude == infinityBits || rhsMagnitude == 0) return sign | infinityBits;
    if (rhsMagnitude == infinityBits || lhsMagnitude == 0) return sign;

    int32_t lhsExponent, rhsExponent;
    uint64_t remainder = NormalizeFp64Bits(lhsBits, lhsExponent);
    const uint64_t divisor = NormalizeFp64Bits(rhsBits, rhsExponent);
    int32_t exponent = lhsExponent - rhsExponent + 1023;
    if (remainder < divisor) {
        remainder <<= 1;
        --exponent;
    }
    // Generate the normalized significand plus three rounding bits. A nonzero
    // remainder supplies the sticky bit; every intermediate fits in 54 bits.
    uint64_t quotient = 0;
    for (uint32_t bit = 0; bit < 56; ++bit) {
        quotient <<= 1;
        if (remainder >= divisor) {
            remainder -= divisor;
            quotient |= 1ULL;
        }
        remainder <<= 1;
    }
    quotient |= remainder != 0 ? 1ULL : 0ULL;
    return RoundFp64Bits(sign, exponent, quotient);
}

#endif  // DGL_ARRAY_ASCEND_FP64_ARITHMETIC_H_
