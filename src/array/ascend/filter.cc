#ifdef DGL_USE_ASCEND
#include "../filter.h"
#include "sparse_structure.h"

namespace dgl {
namespace array {
namespace {

class AscendSetFilter final : public Filter {
 public:
  explicit AscendSetFilter(IdArray ids) : sorted_(aten::Sort(ids).first) {}

  IdArray find_included_indices(IdArray test) override { return Select(test, true); }
  IdArray find_excluded_indices(IdArray test) override { return Select(test, false); }

 private:
  IdArray Select(IdArray test, bool include) const {
    CHECK_NDIM(test, 1, "test");
    CHECK_SAME_DTYPE(sorted_, test);
    CHECK_SAME_CONTEXT(sorted_, test);
    if (!test.NumElements()) return test;
    if (!sorted_.NumElements()) {
      return include ? aten::NewIdArray(0, test->ctx, test->dtype.bits)
                     : aten::Range(0, test.NumElements(), test->dtype.bits, test->ctx);
    }
    auto matches = aten::ascend::SetMembershipMask(sorted_, test, include);
    return aten::AsNumBits(aten::NonZero(matches), test->dtype.bits);
  }

  IdArray sorted_;
};

}  // namespace

FilterRef CreateAscendSetFilter(IdArray set) {
  CHECK_NDIM(set, 1, "ids");
  CHECK(set->dtype.code == kDGLInt && set->dtype.lanes == 1 &&
        (set->dtype.bits == 32 || set->dtype.bits == 64))
      << "Filter expects int32 or int64 IDs";
  return FilterRef(std::make_shared<AscendSetFilter>(set));
}

}  // namespace array
}  // namespace dgl
#endif
