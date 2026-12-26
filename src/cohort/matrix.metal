#include <metal_stdlib>
using namespace metal;
using bfloat16_t=bfloat;
using float16_t=half;

#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#ifndef OMLX_NAX_TILES
#define OMLX_NAX_TILES

#define OMLX_NAX_CONST static constant constexpr const
#define OMLX_NAX_UNROLL _Pragma("clang loop unroll(full)")
#define OMLX_NAX_NO_UNROLL _Pragma("clang loop unroll(disable)")

namespace omlx_nax {

using namespace metal;

template <typename T>
struct pointer_element {};
template <typename T>
struct pointer_element<thread T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<device T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<constant T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<threadgroup T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
using pointer_element_t = typename pointer_element<remove_cv_t<T>>::type;

template <typename T, T v>
struct integral_constant {
  static constexpr constant T value = v;
  using value_type = T;
  using type = integral_constant;

  METAL_FUNC constexpr operator value_type() const thread noexcept {
    return value;
  }
};

template <bool B>
using bool_constant = integral_constant<bool, B>;
using true_type = bool_constant<true>;
using false_type = bool_constant<false>;

template <int val>
using Int = integral_constant<int, val>;

#define OMLX_NAX_CONST_BINOP(__op__, __operator__)          \
  template <typename T, T tv, typename U, U uv>             \
  METAL_FUNC constexpr auto __operator__(                   \
      integral_constant<T, tv>, integral_constant<U, uv>) { \
    constexpr auto res = tv __op__ uv;                      \
    using res_t = metal::remove_addrspace_t<decltype(res)>; \
    return integral_constant<res_t, res>{};                 \
  }

OMLX_NAX_CONST_BINOP(+, operator+);
OMLX_NAX_CONST_BINOP(-, operator-);
OMLX_NAX_CONST_BINOP(*, operator*);
OMLX_NAX_CONST_BINOP(/, operator/);

#undef OMLX_NAX_CONST_BINOP

template <typename F>
void dispatch_bool(bool v, F f) {
  if (v) {
    f(true_type{});
  } else {
    f(false_type{});
  }
}

template <int start, int stop, int step, typename F>
constexpr void const_for_loop(F f) {
  if constexpr (start < stop) {
    constexpr auto idx = Int<start>{};
    f(idx);
    const_for_loop<start + step, stop, step, F>(f);
  }
}

struct BaseNAXFrag {
  OMLX_NAX_CONST short kFragRows = 16;
  OMLX_NAX_CONST short kFragCols = 16;

  OMLX_NAX_CONST short kElemsPerFrag = (kFragRows * kFragCols) / 32;

  OMLX_NAX_CONST short kElemRows = 2;
  OMLX_NAX_CONST short kElemCols = 4;

  OMLX_NAX_CONST short kElemRowsJump = 8;

  template <typename U>
  using dtype_frag_t = typename metal::vec<U, kElemsPerFrag>;

  METAL_FUNC static short2 get_coord() {
    const ushort simd_lane_id = __metal_get_thread_index_in_simdgroup(ushort());
    const short qid = simd_lane_id >> 2;
    const short fm = ((qid & 4) | ((simd_lane_id >> 1) & 3));
    const short fn = ((qid & 2) | (simd_lane_id & 1)) * 4;
    return short2{fn, fm};
  }

  template <
      typename T,
      typename SrcPtrType,
      typename StrX,
      typename StrY,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void load(
      thread dtype_frag_t<T>& dst,
      SrcPtrType src,
      StrX str_x,
      StrY str_y,
      OffX off_x = {},
      OffY off_y = {}) {
    const short2 sc = get_coord();
    src += sc.y * str_x + sc.x * str_y;

    OMLX_NAX_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;

      if constexpr (metal::is_same_v<StrY, Int<1>>) {
        OMLX_NAX_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + c + j]);
        }
      } else {
        OMLX_NAX_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[i * kElemCols + j] =
              static_cast<T>(src[r * str_x + (c + j) * str_y]);
        }
      }
    }
  }

  template <
      typename T,
      typename SrcPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void load_rows(
      thread dtype_frag_t<T>& dst,
      SrcPtrType src,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      OffX off_x = {},
      OffY off_y = {}) {
    const short2 sc = get_coord();
    src += sc.y * str_x + sc.x * str_y;
    auto lx = lim_x - sc.y;

    OMLX_NAX_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;

      if (r < lx) {
        if constexpr (metal::is_same_v<StrY, Int<1>>) {
          OMLX_NAX_UNROLL
          for (short j = 0; j < kElemCols; j++) {
            dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + (c + j)]);
          }
        } else {
          OMLX_NAX_UNROLL
          for (short j = 0; j < kElemCols; j++) {
            dst[i * kElemCols + j] =
                static_cast<T>(src[r * str_x + (c + j) * str_y]);
          }
        }

      } else {
        OMLX_NAX_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[i * kElemCols + j] = T(0);
        }
      }
    }
  }

  template <
      typename T,
      typename SrcPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename LimY,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void load_safe(
      thread dtype_frag_t<T>& dst,
      SrcPtrType src,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      LimY lim_y,
      OffX off_x = {},
      OffY off_y = {}) {
    const short2 sc = get_coord();
    src += sc.y * str_x + sc.x * str_y;
    auto lx = lim_x - sc.y;
    auto ly = lim_y - sc.x;

    OMLX_NAX_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;
      OMLX_NAX_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        if ((r < lx) && ((c + j) < ly)) {
          dst[i * kElemCols + j] =
              static_cast<T>(src[r * str_x + (c + j) * str_y]);
        } else {
          dst[i * kElemCols + j] = T(0);
        }
      }
    }
  }

  template <
      typename T,
      typename DstPtrType,
      typename StrX,
      typename StrY,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void store(
      const thread dtype_frag_t<T>& src,
      DstPtrType dst,
      StrX str_x,
      StrY str_y,
      OffX off_x = {},
      OffY off_y = {}) {
    using U = pointer_element_t<DstPtrType>;

    const short2 sc = get_coord();
    dst += sc.y * str_x + sc.x * str_y;

    OMLX_NAX_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;

      if constexpr (metal::is_same_v<StrY, Int<1>>) {
        OMLX_NAX_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[r * str_x + c + j] = static_cast<U>(src[i * kElemCols + j]);
        }
      } else {
        OMLX_NAX_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[r * str_x + (c + j) * str_y] =
              static_cast<U>(src[i * kElemCols + j]);
        }
      }
    }
  }

  template <
      typename T,
      typename DstPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void store_rows(
      const thread dtype_frag_t<T>& src,
      DstPtrType dst,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      OffX off_x = {},
      OffY off_y = {}) {
    using U = pointer_element_t<DstPtrType>;

    const short2 sc = get_coord();
    dst += sc.y * str_x + sc.x * str_y;
    auto lx = lim_x - sc.y;

    OMLX_NAX_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;

      if (r < lx) {
        if constexpr (metal::is_same_v<StrY, Int<1>>) {
          OMLX_NAX_UNROLL
          for (short j = 0; j < kElemCols; j++) {
            dst[r * str_x + c + j] = static_cast<U>(src[i * kElemCols + j]);
          }
        } else {
          OMLX_NAX_UNROLL
          for (short j = 0; j < kElemCols; j++) {
            dst[r * str_x + (c + j) * str_y] =
                static_cast<U>(src[i * kElemCols + j]);
          }
        }
      }
    }
  }

  template <
      typename T,
      typename DstPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename LimY,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void store_safe(
      const thread dtype_frag_t<T>& src,
      DstPtrType dst,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      LimY lim_y,
      OffX off_x = {},
      OffY off_y = {}) {
    using U = pointer_element_t<DstPtrType>;

    const short2 sc = get_coord();
    dst += sc.y * str_x + sc.x * str_y;
    auto lx = lim_x - sc.y;
    auto ly = lim_y - sc.x;

    OMLX_NAX_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;

      OMLX_NAX_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        if (r < lx && (c + j) < ly) {
          dst[r * str_x + (c + j) * str_y] =
              static_cast<U>(src[i * kElemCols + j]);
        }
      }
    }
  }

  template <typename Op, typename T>
  METAL_FUNC static constexpr void row_reduce(
      thread const dtype_frag_t<T>& inp_vals,
      thread T* reduced_vals) {
    OMLX_NAX_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      T thr_reduce = Op::apply(
          Op::apply(inp_vals[i * kElemCols + 0], inp_vals[i * kElemCols + 1]),
          Op::apply(inp_vals[i * kElemCols + 2], inp_vals[i * kElemCols + 3]));

      T qgr_reduce = simd_shuffle_xor(thr_reduce, ushort(1));
      qgr_reduce = Op::apply(thr_reduce, qgr_reduce);

      T sgr_reduce = simd_shuffle_xor(qgr_reduce, ushort(8));
      sgr_reduce = Op::apply(qgr_reduce, sgr_reduce);

      reduced_vals[i] = Op::apply(reduced_vals[i], sgr_reduce);
    }
  }

  template <typename Op, typename T>
  METAL_FUNC static constexpr void row_bin_op(
      thread dtype_frag_t<T>& inp_vals,
      thread T* row_vals) {
    OMLX_NAX_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      OMLX_NAX_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        inp_vals[i * kElemCols + j] =
            Op::apply(inp_vals[i * kElemCols + j], row_vals[i]);
      }
    }
  }

  template <
      typename CType,
      typename AType,
      typename BType,
      bool transpose_a = false,
      bool transpose_b = false>
  METAL_FUNC static constexpr void mma(
      thread dtype_frag_t<CType>& Cn0,
      thread dtype_frag_t<CType>& Cn1,
      const thread dtype_frag_t<AType>& A,
      metal::bool_constant<transpose_a>,
      const thread dtype_frag_t<BType>& Bn0,
      const thread dtype_frag_t<BType>& Bn1,
      metal::bool_constant<transpose_b>) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16,
        32,
        16,
        transpose_a,
        transpose_b,
        true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);

    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;

    auto ct_a =
        gemm_op
            .template get_left_input_cooperative_tensor<AType, BType, CType>();
    auto ct_b =
        gemm_op
            .template get_right_input_cooperative_tensor<AType, BType, CType>();

    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        CType>();

    OMLX_NAX_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_a[i] = A[i];
    }

    OMLX_NAX_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_b[i] = Bn0[i];
      ct_b[kElemsPerFrag + i] = Bn1[i];
    }

    OMLX_NAX_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_c[i] = Cn0[i];
      ct_c[kElemsPerFrag + i] = Cn1[i];
    }

    gemm_op.run(ct_a, ct_b, ct_c);

    OMLX_NAX_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      Cn0[i] = ct_c[i];
      Cn1[i] = ct_c[kElemsPerFrag + i];
    }
  }

  template <
      typename CType,
      typename AType,
      typename BType,
      bool transpose_a = false,
      bool transpose_b = false>
  METAL_FUNC static constexpr void mma(
      thread dtype_frag_t<CType>& Cm0,
      thread dtype_frag_t<CType>& Cm1,
      const thread dtype_frag_t<AType>& Am0,
      const thread dtype_frag_t<AType>& Am1,
      metal::bool_constant<transpose_a>,
      const thread dtype_frag_t<BType>& B,
      metal::bool_constant<transpose_b>) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16,
        32,
        16,
        transpose_a,
        transpose_b,
        true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);

    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;

    auto ct_a =
        gemm_op
            .template get_left_input_cooperative_tensor<AType, BType, CType>();
    auto ct_b =
        gemm_op
            .template get_right_input_cooperative_tensor<AType, BType, CType>();

    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        CType>();

    OMLX_NAX_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_a[i] = Am0[i];
      ct_a[kElemsPerFrag + i] = Am1[i];
    }

    OMLX_NAX_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_b[i] = B[i];
    }

    OMLX_NAX_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_c[i] = Cm0[i];
      ct_c[kElemsPerFrag + i] = Cm1[i];
    }

    gemm_op.run(ct_a, ct_b, ct_c);

    OMLX_NAX_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      Cm0[i] = ct_c[i];
      Cm1[i] = ct_c[kElemsPerFrag + i];
    }
  }
};

template <
    typename T,
    short kTileRows_,
    short kTileCols_,
    class NAXFrag_ = BaseNAXFrag>
struct NAXTile {
  using NAXFrag_t = NAXFrag_;
  using elem_type = T;

  OMLX_NAX_CONST short kFragRows = NAXFrag_t::kFragRows;
  OMLX_NAX_CONST short kFragCols = NAXFrag_t::kFragCols;
  OMLX_NAX_CONST short kElemsPerFrag = NAXFrag_t::kElemsPerFrag;

  OMLX_NAX_CONST short kTileRows = kTileRows_;
  OMLX_NAX_CONST short kTileCols = kTileCols_;

  OMLX_NAX_CONST short kRows = kTileRows * kFragRows;
  OMLX_NAX_CONST short kCols = kTileCols * kFragCols;

  OMLX_NAX_CONST short kNumFrags = kTileRows * kTileCols;
  OMLX_NAX_CONST short kElemsPerTile = kNumFrags * kElemsPerFrag;

  OMLX_NAX_CONST short kFragThrRows = NAXFrag_t::kElemRows;
  OMLX_NAX_CONST short kFragThrCols = NAXFrag_t::kElemCols;
  OMLX_NAX_CONST short kFragRowsJump = NAXFrag_t::kElemRowsJump;

  OMLX_NAX_CONST short kRowsPerThread = kTileRows * NAXFrag_t::kElemRows;
  OMLX_NAX_CONST short kColsPerThread = kTileCols * NAXFrag_t::kElemCols;

  typedef typename NAXFrag_t::template dtype_frag_t<T> frag_type;

  frag_type val_frags[kNumFrags];

  METAL_FUNC NAXTile() thread {}

  METAL_FUNC constexpr void clear() thread {
    OMLX_NAX_UNROLL
    for (short i = 0; i < kNumFrags; ++i) {
      val_frags[i] = frag_type(0);
    }
  }

  METAL_FUNC constexpr thread frag_type& frag_at(const short i, const short j)
      thread {
    return val_frags[i * kTileCols + j];
  }

  METAL_FUNC constexpr const thread frag_type& frag_at(
      const short i,
      const short j) const thread {
    return val_frags[i * kTileCols + j];
  }

  template <int i, int j>
  METAL_FUNC constexpr thread frag_type& frag_at() thread {
    return val_frags[i * kTileCols + j];
  }

  template <int i, int j>
  METAL_FUNC constexpr const thread frag_type& frag_at() const thread {
    return val_frags[i * kTileCols + j];
  }

  template <bool transpose>
  METAL_FUNC constexpr thread frag_type& frag_at(
      const short i,
      const short j,
      metal::bool_constant<transpose>) thread {
    if constexpr (transpose) {
      return frag_at(j, i);
    } else {
      return frag_at(i, j);
    }
  }

  template <bool transpose>
  METAL_FUNC constexpr const thread frag_type& frag_at(
      const short i,
      const short j,
      metal::bool_constant<transpose>) const thread {
    if constexpr (transpose) {
      return frag_at(j, i);
    } else {
      return frag_at(i, j);
    }
  }

  METAL_FUNC thread elem_type* elems() thread {
    return reinterpret_cast<thread elem_type*>(val_frags);
  }

  METAL_FUNC const thread elem_type* elems() const thread {
    return reinterpret_cast<const thread elem_type*>(val_frags);
  }

  template <typename Op>
  METAL_FUNC void row_reduce(
      thread metal::vec<T, kRowsPerThread>& vals) const thread {
    auto vptr = (thread T*)(&vals);
    OMLX_NAX_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      OMLX_NAX_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        NAXFrag_t::template row_reduce<Op>(
            frag_at(i, j), &vptr[i * kFragThrRows]);
      }
    }
  }

  template <typename Op>
  METAL_FUNC void row_bin_op(
      thread metal::vec<T, kRowsPerThread>& vals) thread {
    auto vptr = (thread T*)(&vals);
    OMLX_NAX_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      OMLX_NAX_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        NAXFrag_t::template row_bin_op<Op>(
            frag_at(i, j), &vptr[i * kFragThrRows]);
      }
    }
  }

  template <typename U, int str_x, int str_y>
  METAL_FUNC void load(const threadgroup U* src) thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::load(
            frag_at<idx_row.value, idx_col.value>(),
            src,
            Int<str_x>{},
            Int<str_y>{},
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void load(const device U* src, const int ld) thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::load(
            frag_at<idx_row.value, idx_col.value>(),
            src,
            ld,
            Int<1>{},
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void store(device U* dst, const int ld) const thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::store(
            frag_at<idx_row.value, idx_col.value>(),
            dst,
            ld,
            Int<1>{},
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void
  load_rows(const device U* src, const int ld, const short n_rows) thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::load_rows(
            frag_at<idx_row.value, idx_col.value>(),
            src,
            ld,
            Int<1>{},
            n_rows,
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void load_safe(
      const device U* src,
      const int ld,
      const short2 src_tile_dims) thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::load_safe(
            frag_at<idx_row.value, idx_col.value>(),
            src,
            ld,
            Int<1>{},
            src_tile_dims.y,
            src_tile_dims.x,
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void store_rows(device U* dst, const int ld, const short n_rows)
      const thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::store_rows(
            frag_at<idx_row.value, idx_col.value>(),
            dst,
            ld,
            Int<1>{},
            n_rows,
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void store_safe(
      device U* dst,
      const int ld,
      const short2 dst_tile_dims) const thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::store_safe(
            frag_at<idx_row.value, idx_col.value>(),
            dst,
            ld,
            Int<1>{},
            dst_tile_dims.y,
            dst_tile_dims.x,
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }
};

template <
    class CTile,
    class ATile,
    class BTile,
    bool transpose_a,
    bool transpose_b>
METAL_FUNC void tile_matmad_nax(
    thread CTile& C,
    thread ATile& A,
    metal::bool_constant<transpose_a>,
    thread BTile& B,
    metal::bool_constant<transpose_b>) {
  constexpr short TMa = transpose_a ? ATile::kTileCols : ATile::kTileRows;
  constexpr short TM = CTile::kTileRows;
  static_assert(TMa == TM, "MXU tile matmul: M dimensions do not match");

  constexpr short TNb = transpose_b ? BTile::kTileRows : BTile::kTileCols;
  constexpr short TN = CTile::kTileCols;
  static_assert(TNb == TN, "MXU tile matmul: N dimensions do not match");

  constexpr short TKa = transpose_a ? ATile::kTileRows : ATile::kTileCols;
  constexpr short TK = transpose_b ? BTile::kTileCols : BTile::kTileRows;
  static_assert(TKa == TK, "MXU tile matmul: K dimensions do not match");

  constexpr auto ta = metal::bool_constant<transpose_a>{};
  constexpr auto tb = metal::bool_constant<transpose_b>{};

  if constexpr (TN == 1 && TM % 2 == 0) {
    OMLX_NAX_UNROLL
    for (short mm = 0; mm < TM; mm += 2) {
      OMLX_NAX_UNROLL
      for (short nn = 0; nn < TN; ++nn) {
        OMLX_NAX_UNROLL
        for (short kk = 0; kk < TK; ++kk) {
          CTile::NAXFrag_t::mma(
              C.frag_at(mm, nn),
              C.frag_at(mm + 1, nn),
              A.frag_at(mm, kk, ta),
              A.frag_at(mm + 1, kk, ta),
              metal::bool_constant<transpose_a>{},
              B.frag_at(kk, nn, tb),
              metal::bool_constant<transpose_b>{});
        }
      }
    }
  } else if constexpr (TN % 2 == 0) {
    OMLX_NAX_UNROLL
    for (short mm = 0; mm < TM; ++mm) {
      OMLX_NAX_UNROLL
      for (short nn = 0; nn < TN; nn += 2) {
        OMLX_NAX_UNROLL
        for (short kk = 0; kk < TK; ++kk) {
          CTile::NAXFrag_t::mma(
              C.frag_at(mm, nn),
              C.frag_at(mm, nn + 1),
              A.frag_at(mm, kk, ta),
              metal::bool_constant<transpose_a>{},
              B.frag_at(kk, nn, tb),
              B.frag_at(kk, nn + 1, tb),
              metal::bool_constant<transpose_b>{});
        }
      }
    }
  }
}

} // namespace omlx_nax

#endif // OMLX_NAX_TILES

constant float FP4_VALUES[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                 -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
inline float e8m0(uchar s) { return s == 0 ? 0x1p-127f : as_type<float>(uint(s) << 23); }
inline float e4m3(uint code) {
    const uint a = code & 127u, e = a >> 3, m = a & 7u;
    const float v = e == 0 ? float(m) * 0x1p-9f : as_type<float>(((e + 120u) << 23) | (m << 20));
    return (code & 128u) ? -v : v;
}
// act_quant scale for an amax already floored at 1e-4 (kernel.py fast_round_scale).
inline float act_scale(float amax) {
    const uint b = as_type<uint>(amax * (1.0f / 448.0f));
    const int e = int((b >> 23) & 0xFFu) - 127 + int((b & 0x7FFFFFu) != 0u);
    return as_type<float>(uint(e + 127) << 23);
}
// E4M3FN round-to-nearest-even of a value already clamped to [-448, 448].
inline float round_e4m3(float v) {
    const float a = abs(v);
    const int step_e = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_e + 127) << 23);
    const float q = min(rint(a / step) * step, 448.0f);
    return v < 0.0f ? -q : q;
}
// One act_quant(inplace) element: x / s clamped, cast to fp8, times s, cast to bf16.
inline float act_quant_value(float x, float s) {
    return float(bfloat16_t(round_e4m3(clamp(x / s, -448.0f, 448.0f)) * s));
}
inline void store_aq(device float& dst, float v) { dst = v; }
inline void store_aq(device bfloat16_t& dst, float v) { dst = bfloat16_t(v); }
// Exact FP8 E4M3 / FP4 E2M1 decode via fp16 bit patterns: shifting the code's exponent and
// mantissa bits into an fp16 encoding gives value * 2^-8 (E4M3) or value * 2^-14 (E2M1) for
// normal and subnormal codes alike. Products with act_quant-ed inputs (<= 4 significant bits,
// magnitude >= 2^-31) are exact in fp32 either way, and multiplying the group partial by 2^8 /
// 2^14 before the e8m0 scale is exact (no overflow or underflow at these magnitudes), so the
// per-group partial equals the reference's partial * scale for the same summation order.
// Codes are decoded two at a time: two codes 16 bits apart in a packed word become the two
// fp16 halves of one half2 with the same 32-bit masks and shifts, half the integer work of
// decoding them one by one (decode issue bounds these GEMVs: B=1..8 decode +4..9%).
// v[j] = E2M1 code j (bits 4j..4j+3) of p, times 2^-14.
inline void fp4_decode8(uint p, thread float* v) {
    for (int j = 0; j < 4; ++j) {
        const uint q = p >> (4 * j);
        const float2 f = float2(as_type<half2>(((q & 0x00080008u) << 12) | ((q & 0x00070007u) << 9)));
        v[j] = f.x; v[j + 4] = f.y;
    }
}
// v[j] = E4M3 code j (bits 8j..8j+7) of p, times 2^-8.
inline void fp8_decode4(uint p, thread float* v) {
    const float2 f02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7)));
    const uint q = p >> 8;
    const float2 f13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7)));
    v[0] = f02.x; v[1] = f13.x; v[2] = f02.y; v[3] = f13.y;
}

inline void nax_fp8_decode4(uint p, thread bfloat16_t* out) {
    float v[4];
    fp8_decode4(p, v);
    out[0] = bfloat16_t(v[0]); out[1] = bfloat16_t(v[1]);
    out[2] = bfloat16_t(v[2]); out[3] = bfloat16_t(v[3]);
}
// Exact decode of 16 contiguous BITS-bit affine codes (2 * BITS bytes) into bfloat16_t.
template <int BITS>
inline void nax_aff_decode16(const device uchar* p, thread bfloat16_t* out) {
    constexpr uint MASK = (1u << BITS) - 1u;
    if constexpr (BITS == 2) {
        const uint v = *(const device uint*)p;
        OMLX_NAX_UNROLL
        for (int c = 0; c < 16; ++c) out[c] = bfloat16_t(float((v >> (2 * c)) & 3u));
    } else if constexpr (BITS == 6) {
        const device uint* pu = (const device uint*)p;
        const uint wv[3] = {pu[0], pu[1], pu[2]};
        OMLX_NAX_UNROLL
        for (int k = 0; k < 16; ++k) {
            const int bit = 6 * k, wi = bit >> 5, sh = bit & 31;
            uint v = wv[wi] >> sh;
            if (sh + 6 > 32) v |= wv[wi + 1] << (32 - sh);
            out[k] = bfloat16_t(float(v & MASK));
        }
    } else if constexpr (BITS == 5) {
        const device ushort* hp = (const device ushort*)p;
        const uint wv[3] = {
            uint(hp[0]) | (uint(hp[1]) << 16),
            uint(hp[2]) | (uint(hp[3]) << 16),
            uint(hp[4]),
        };
        OMLX_NAX_UNROLL
        for (int k = 0; k < 16; ++k) {
            const int bit = 5 * k, wi = bit >> 5, sh = bit & 31;
            uint v = wv[wi] >> sh;
            if (sh + 5 > 32) v |= wv[wi + 1] << (32 - sh);
            out[k] = bfloat16_t(float(v & MASK));
        }
    } else { // BITS == 3: 6 bytes
        const device ushort* hp = (const device ushort*)p;
        const uint wv[2] = {uint(hp[0]) | (uint(hp[1]) << 16), uint(hp[2])};
        OMLX_NAX_UNROLL
        for (int k = 0; k < 16; ++k) {
            const int bit = 3 * k, wi = bit >> 5, sh = bit & 31;
            uint v = wv[wi] >> sh;
            if (sh + 3 > 32) v |= wv[wi + 1] << (32 - sh);
            out[k] = bfloat16_t(float(v & MASK));
        }
    }
}
// Exact decode of 8 contiguous BITS-bit affine codes (BITS bytes, for GS == 32).
template <int BITS>
inline void nax_aff_decode8(const device uchar* p, thread bfloat16_t* out) {
    constexpr uint MASK = (1u << BITS) - 1u;
    if constexpr (BITS == 8) {
        const device uchar4* p4 = (const device uchar4*)p;
        const uchar4 u0 = p4[0], u1 = p4[1];
        out[0] = bfloat16_t(float(u0[0])); out[1] = bfloat16_t(float(u0[1]));
        out[2] = bfloat16_t(float(u0[2])); out[3] = bfloat16_t(float(u0[3]));
        out[4] = bfloat16_t(float(u1[0])); out[5] = bfloat16_t(float(u1[1]));
        out[6] = bfloat16_t(float(u1[2])); out[7] = bfloat16_t(float(u1[3]));
    } else if constexpr (BITS == 4) {
        const uint v = *(const device uint*)p;
        OMLX_NAX_UNROLL
        for (int c = 0; c < 8; ++c) out[c] = bfloat16_t(float((v >> (4 * c)) & 15u));
    } else if constexpr (BITS == 2) {
        const uint v = uint(*(const device ushort*)p);
        OMLX_NAX_UNROLL
        for (int c = 0; c < 8; ++c) out[c] = bfloat16_t(float((v >> (2 * c)) & 3u));
    } else {
        uint lo = 0, hi = 0;
        OMLX_NAX_UNROLL
        for (int i = 0; i < (BITS < 4 ? BITS : 4); ++i) lo |= uint(p[i]) << (8 * i);
        OMLX_NAX_UNROLL
        for (int i = 4; i < BITS; ++i) hi |= uint(p[i]) << (8 * (i - 4));
        OMLX_NAX_UNROLL
        for (int k = 0; k < 8; ++k) {
            const int bit = BITS * k;
            const uint v = bit + BITS <= 32 ? (lo >> bit) : bit >= 32 ? (hi >> (bit - 32)) : ((lo >> bit) | (hi << (32 - bit)));
            out[k] = bfloat16_t(float(v & MASK));
        }
    }
}

// Affine NAX accumulator: 32 output rows starting at n0, NB <= 16 input vectors,
// K split across S simdgroups. Exact per-group scale * (A @ Q^T) + bias * sum(x) in FP32.
template <int K, int BITS, int GS, int S, int NB, typename W_PTR, typename S_PTR, typename B_PTR>
__attribute__((always_inline)) inline void aff_nax_accum(
    const device bfloat16_t* x, W_PTR w, S_PTR sc, B_PTR bi,
    int n0, int sg, int fm, int fn, int q4,
    thread omlx_nax::BaseNAXFrag::dtype_frag_t<float> (&acc)[2])
{
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    static_assert(NB >= 1 && NB <= 16, "NB must fit in one 16-row NAX tile");
    constexpr int GROUPS = K / GS;
    constexpr int ROW_BYTES = K * BITS / 8;

    acc[0] = Frag::dtype_frag_t<float>(0);
    acc[1] = Frag::dtype_frag_t<float>(0);

    if constexpr (GS == 32) {
        const device uchar* wrow[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f)
            for (int i = 0; i < 2; ++i)
                wrow[f][i] = (const device uchar*)w + ulong(n0 + 16 * f + fm + 8 * i) * ROW_BYTES + BITS * q4;
        const device bfloat16_t* xrow[2];
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i)
            xrow[i] = x + ulong(min(fm + 8 * i, NB - 1)) * K + 8 * q4;

        for (int g = sg; g < GROUPS; g += S) {
            bfloat16_t wq[2][2][8];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int i = 0; i < 2; ++i)
                    nax_aff_decode8<BITS>(wrow[f][i] + g * (4 * BITS), wq[f][i]);
            Frag::dtype_frag_t<float> part[2];
            part[0] = Frag::dtype_frag_t<float>(0);
            part[1] = Frag::dtype_frag_t<float>(0);
            float xsum[2] = {0.0f, 0.0f};
            OMLX_NAX_UNROLL
            for (int j = 0; j < 2; ++j) {
                Frag::dtype_frag_t<bfloat16_t> A;
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const vec<bfloat16_t, 4> xv = *(const device vec<bfloat16_t, 4>*)(xrow[i] + 32 * g + 4 * j);
                    xsum[i] += (float(xv[0]) + float(xv[1])) + (float(xv[2]) + float(xv[3]));
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) A[4 * i + c] = xv[c];
                }
                Frag::dtype_frag_t<bfloat16_t> B[2];
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int i = 0; i < 2; ++i)
                        for (int c = 0; c < 4; ++c) B[f][4 * i + c] = wq[f][i][4 * j + c];
                Frag::mma(part[0], part[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
            }
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                float xs = xsum[i];
                xs += simd_shuffle_xor(xs, 1u);
                xs += simd_shuffle_xor(xs, 8u);
                xsum[i] = xs;
            }
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                float sc4[4], bi4[4];
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    const ulong gi = ulong(n0 + 16 * f + fn + c) * GROUPS + g;
                    sc4[c] = float(sc[gi]); bi4[c] = float(bi[gi]);
                }
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i)
                    for (int c = 0; c < 4; ++c)
                        acc[f][4 * i + c] = fma(sc4[c], part[f][4 * i + c], fma(bi4[c], xsum[i], acc[f][4 * i + c]));
            }
        }
    } else { // GS == 64 or 128
        constexpr int SUBS = GS / 64;
        const device uchar* wrow[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f)
            for (int i = 0; i < 2; ++i)
                wrow[f][i] = (const device uchar*)w + ulong(n0 + 16 * f + fm + 8 * i) * ROW_BYTES + (2 * BITS) * q4;
        const device bfloat16_t* xrow[2];
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i)
            xrow[i] = x + ulong(min(fm + 8 * i, NB - 1)) * K + 16 * q4;

        for (int g = sg; g < GROUPS; g += S) {
            Frag::dtype_frag_t<float> part[2];
            part[0] = Frag::dtype_frag_t<float>(0);
            part[1] = Frag::dtype_frag_t<float>(0);
            float xsum[2] = {0.0f, 0.0f};
            OMLX_NAX_UNROLL
            for (int sb = 0; sb < SUBS; ++sb) {
                const int kbase = g * GS + sb * 64;
                const int woff = (g * SUBS + sb) * (8 * BITS);
                if constexpr (BITS == 8) {
                    uchar4 wv[2][2][4];
                    OMLX_NAX_UNROLL
                    for (int f = 0; f < 2; ++f)
                        for (int i = 0; i < 2; ++i) {
                            const device uchar4* p4 = (const device uchar4*)(wrow[f][i] + woff);
                            wv[f][i][0] = p4[0]; wv[f][i][1] = p4[1]; wv[f][i][2] = p4[2]; wv[f][i][3] = p4[3];
                        }
                    OMLX_NAX_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        Frag::dtype_frag_t<bfloat16_t> A;
                        OMLX_NAX_UNROLL
                        for (int i = 0; i < 2; ++i) {
                            const vec<bfloat16_t, 4> xv = *(const device vec<bfloat16_t, 4>*)(xrow[i] + kbase + 4 * j);
                            xsum[i] += (float(xv[0]) + float(xv[1])) + (float(xv[2]) + float(xv[3]));
                            OMLX_NAX_UNROLL
                            for (int c = 0; c < 4; ++c) A[4 * i + c] = xv[c];
                        }
                        Frag::dtype_frag_t<bfloat16_t> B[2];
                        OMLX_NAX_UNROLL
                        for (int f = 0; f < 2; ++f)
                            for (int i = 0; i < 2; ++i) {
                                const uchar4 u = wv[f][i][j];
                                B[f][4 * i + 0] = bfloat16_t(float(u[0]));
                                B[f][4 * i + 1] = bfloat16_t(float(u[1]));
                                B[f][4 * i + 2] = bfloat16_t(float(u[2]));
                                B[f][4 * i + 3] = bfloat16_t(float(u[3]));
                            }
                        Frag::mma(part[0], part[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
                    }
                } else if constexpr (BITS == 4) {
                    uint2 wv[2][2];
                    OMLX_NAX_UNROLL
                    for (int f = 0; f < 2; ++f)
                        for (int i = 0; i < 2; ++i)
                            wv[f][i] = *(const device uint2*)(wrow[f][i] + woff);
                    OMLX_NAX_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        Frag::dtype_frag_t<bfloat16_t> A;
                        OMLX_NAX_UNROLL
                        for (int i = 0; i < 2; ++i) {
                            const vec<bfloat16_t, 4> xv = *(const device vec<bfloat16_t, 4>*)(xrow[i] + kbase + 4 * j);
                            xsum[i] += (float(xv[0]) + float(xv[1])) + (float(xv[2]) + float(xv[3]));
                            OMLX_NAX_UNROLL
                            for (int c = 0; c < 4; ++c) A[4 * i + c] = xv[c];
                        }
                        Frag::dtype_frag_t<bfloat16_t> B[2];
                        OMLX_NAX_UNROLL
                        for (int f = 0; f < 2; ++f)
                            for (int i = 0; i < 2; ++i) {
                                const uint word = (j < 2) ? wv[f][i].x : wv[f][i].y;
                                const int sh0 = (j & 1) * 16;
                                OMLX_NAX_UNROLL
                                for (int c = 0; c < 4; ++c)
                                    B[f][4 * i + c] = bfloat16_t(float((word >> (sh0 + 4 * c)) & 15u));
                            }
                        Frag::mma(part[0], part[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
                    }
                } else {
                    bfloat16_t wq[2][2][16];
                    OMLX_NAX_UNROLL
                    for (int f = 0; f < 2; ++f)
                        for (int i = 0; i < 2; ++i)
                            nax_aff_decode16<BITS>(wrow[f][i] + woff, wq[f][i]);
                    OMLX_NAX_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        Frag::dtype_frag_t<bfloat16_t> A;
                        OMLX_NAX_UNROLL
                        for (int i = 0; i < 2; ++i) {
                            const vec<bfloat16_t, 4> xv = *(const device vec<bfloat16_t, 4>*)(xrow[i] + kbase + 4 * j);
                            xsum[i] += (float(xv[0]) + float(xv[1])) + (float(xv[2]) + float(xv[3]));
                            OMLX_NAX_UNROLL
                            for (int c = 0; c < 4; ++c) A[4 * i + c] = xv[c];
                        }
                        Frag::dtype_frag_t<bfloat16_t> B[2];
                        OMLX_NAX_UNROLL
                        for (int f = 0; f < 2; ++f)
                            for (int i = 0; i < 2; ++i)
                                for (int c = 0; c < 4; ++c) B[f][4 * i + c] = wq[f][i][4 * j + c];
                        Frag::mma(part[0], part[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
                    }
                }
            }
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                float xs = xsum[i];
                xs += simd_shuffle_xor(xs, 1u);
                xs += simd_shuffle_xor(xs, 8u);
                xsum[i] = xs;
            }
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                float sc4[4], bi4[4];
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    const ulong gi = ulong(n0 + 16 * f + fn + c) * GROUPS + g;
                    sc4[c] = float(sc[gi]); bi4[c] = float(bi[gi]);
                }
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i)
                    for (int c = 0; c < 4; ++c)
                        acc[f][4 * i + c] = fma(sc4[c], part[f][4 * i + c], fma(bi4[c], xsum[i], acc[f][4 * i + c]));
            }
        }
    }
}

// MXFP8 NAX accumulator (group_size = 32): supports both dense (x_stride = K, x_off = 0)
// and grouped projections like wo_a (x_stride = G * K, x_off = grp * K).
template <int K, int S, int NB, typename W_PTR, typename S_PTR>
__attribute__((always_inline)) inline void mxfp8_nax_accum(
    const device bfloat16_t* x, W_PTR w, S_PTR sc,
    int n0, int sg, int fm, int fn, int q4,
    ulong x_stride, ulong x_off,
    thread omlx_nax::BaseNAXFrag::dtype_frag_t<float> (&acc)[2])
{
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    static_assert(NB >= 1 && NB <= 16, "NB must fit in one 16-row NAX tile");
    constexpr int GROUPS = K / 32;

    const device uchar* wrow[2][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f)
        for (int i = 0; i < 2; ++i)
            wrow[f][i] = (const device uchar*)w + ulong(n0 + 16 * f + fm + 8 * i) * K + 8 * q4;
    const device bfloat16_t* xrow[2];
    OMLX_NAX_UNROLL
    for (int i = 0; i < 2; ++i)
        xrow[i] = x + ulong(min(fm + 8 * i, NB - 1)) * x_stride + x_off + 8 * q4;

    acc[0] = Frag::dtype_frag_t<float>(0);
    acc[1] = Frag::dtype_frag_t<float>(0);

    for (int g = sg; g < GROUPS; g += S) {
        uint2 wv[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f)
            for (int i = 0; i < 2; ++i)
                wv[f][i] = *(const device uint2*)(wrow[f][i] + g * 32);
        Frag::dtype_frag_t<float> part[2];
        part[0] = Frag::dtype_frag_t<float>(0);
        part[1] = Frag::dtype_frag_t<float>(0);
        OMLX_NAX_UNROLL
        for (int j = 0; j < 2; ++j) {
            Frag::dtype_frag_t<bfloat16_t> A;
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv = *(const device vec<bfloat16_t, 4>*)(xrow[i] + 32 * g + 4 * j);
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) A[4 * i + c] = xv[c];
            }
            Frag::dtype_frag_t<bfloat16_t> B[2];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int i = 0; i < 2; ++i) {
                    bfloat16_t tmp[4];
                    nax_fp8_decode4((j == 0) ? wv[f][i].x : wv[f][i].y, tmp);
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) B[f][4 * i + c] = tmp[c];
                }
            Frag::mma(part[0], part[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
        }
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            float sc4[4];
            OMLX_NAX_UNROLL
            for (int c = 0; c < 4; ++c) {
                const ulong gi = ulong(n0 + 16 * f + fn + c) * GROUPS + g;
                sc4[c] = e8m0(sc[gi]) * 256.0f;
            }
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i)
                for (int c = 0; c < 4; ++c)
                    acc[f][4 * i + c] += part[f][4 * i + c] * sc4[c];
        }
    }
}

// Reduce S K-split accumulators into simdgroup 0.
template <int S>
__attribute__((always_inline)) inline void nax_reduce_tile(
    int sg, uint lane,
    thread omlx_nax::BaseNAXFrag::dtype_frag_t<float> (&acc)[2],
    threadgroup float* red)
{
    if constexpr (S > 1) {
        if (sg > 0) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int e = 0; e < 8; ++e)
                    red[(((sg - 1) * 2 + f) * 8 + e) * 32 + lane] = acc[f][e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (int o = 0; o < S - 1; ++o)
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int e = 0; e < 8; ++e)
                        acc[f][e] += red[((o * 2 + f) * 8 + e) * 32 + lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#define A_NAX(K_, S_, NB_, x_, w_, s_, b_, n0_, sg_, fm_, fn_, q4_, acc_) mxfp8_nax_accum<K_, S_, NB_>(x_, w_, s_, n0_, sg_, fm_, fn_, q4_, ulong(K_), 0ul, acc_)
#define B_NAX(K_, S_, NB_, x_, w_, s_, b_, n0_, sg_, fm_, fn_, q4_, acc_) mxfp8_nax_accum<K_, S_, NB_>(x_, w_, s_, n0_, sg_, fm_, fn_, q4_, ulong(K_), 0ul, acc_)

#include <metal_stdlib>
using namespace metal;
using bfloat16_t=bfloat;
using float16_t=half;
inline float ds_e4(float h){
    float m=max(simd_max(abs(h)),1.e-4f);
    uint u=as_type<uint>(m*(1.f/448.f));
    float scale=as_type<float>(((u>>23)+uint((u&0x7fffffu)!=0))<<23);
    float y=clamp(h/scale,-448.f,448.f);
    int e=max(int(as_type<uint>(abs(y))>>23)-3,118);
    float step=as_type<float>(uint(e)<<23);
    float q=min(rint(abs(y)/step)*step,448.f);
    return float(bfloat((y<0.f ? -q:q)*scale));
}
// With 3-bit affine codes the old kernel rounds twice at byte crossings.
// Keep both FMAs. Expand corresponding bytes of two octets in parallel.
// 1024+h is an exact half for h in [0,1023]. The powers of two in the
// activation compensate for each code's bit position in the original byte.
inline half2 unbias(uint pair,uint mask) {
    return as_type<half2>((pair & (mask*65537u))|0x64006400u)-half2(1024);
}
template<int Q,typename T>
inline T chunkDot(device const uint *w,uint block,thread const T *v) {
    T z=T(0);
    if constexpr(Q==2){
        uint word=w[block];
        for(uint h=0;h<2;h++){
            #pragma clang loop unroll(full)
            for(uint j=0;j<8;j++){
                half2 q=unbias(j<5?word:word>>10,3u<<(2*(j%5)));
                z=fma(v[h*8+j],T(float(q[h])),z);
            }
        }
    }else{
        device const ushort *p=((device const ushort*)w)+3ul*block;
        uint lo=p[0],mid=p[1],hi=p[2];
        uint a=(lo&255u)|((mid&0xff00u)<<8);
        uint b=(lo>>8)|((hi&255u)<<16);
        uint c=(mid&255u)|((hi&0xff00u)<<8);
        half2 codes[10]={
            unbias(a,7),unbias(a,56),unbias(a,192),unbias(b<<8,256),
            unbias(b,14),unbias(b,112),unbias(b,128),unbias(c<<8,768),
            unbias(c,28),unbias(c,224)
        };
        constexpr uint order[]={0,1,2,2,3,4,5,5,6,7};
        #pragma clang loop unroll(full)
        for(uint h=0;h<2;h++)
          for(uint j=0;j<10;j++)z=fma(v[8*h+order[j]],T(float(codes[j][h])),z);
    }
    return z;
}
template<int Q,typename T>
inline void adjust(thread T *v){
    constexpr uint q3[]={0,3,6,1,4,7,2,5};
    for(uint j=0;j<16;j++)
        v[j]*=1.f/float(1u<<(Q==3?q3[j%8]:2*((j%8)%5)));
}
// Share activation reads, sums, and code normalization for both gate and up.
// For a paired occurrence T is float2, with an independent FMA chain per token.
template<int Q,int K,int R,typename T>
inline void rowsFma(device const uint *w,device const bfloat* sc,device const bfloat* bias,
                   uint row,uint k,thread const T* v,T sum,thread T* accum){
    for(uint r=0;r<R;r++){
        uint block=(row+r)*(K/16)+k/16;
        T p=chunkDot<Q,T>(w,block,v);
        accum[r]=fma(T(float(sc[block/4])),p,fma(T(float(bias[block/4])),sum,accum[r]));
    }
}
template<int QA_,int QB_,int K,int R,typename T,typename X>
inline void matrixFma(device const uint* w,device const bfloat* s,device const bfloat* b,
                      device const uint* w3,device const bfloat* s3,device const bfloat* b3,
                      uint row,X x,X y,uint lane,thread T* gate,thread T* up){
    for(uint r=0;r<R;r++){gate[r]=0;if constexpr(QB_!=0)up[r]=0;}
    for(uint k=16*lane;k<K;k+=512){
        T v[16],sum=T(0);
        for(uint j=0;j<16;j++){
            if constexpr(sizeof(T)==4)v[j]=float(x[k+j]);
            else v[j]=float2(float(x[k+j]),float(y[k+j]));
            sum+=v[j];
        }
        adjust<QA_>(v);
        rowsFma<QA_,K,R>(w,s,b,row,k,v,sum,gate);
        if constexpr(QB_!=0){
            if constexpr(QB_!=QA_){
                constexpr uint q3[]={0,3,6,1,4,7,2,5};
                for(uint j=0;j<16;j++)v[j]*=float(1u<<q3[j%8])/float(1u<<(2*((j%8)%5)));
            }
            rowsFma<QB_,K,R>(w3,s3,b3,row,k,v,sum,up);
        }
    }
    for(uint r=0;r<R;r++){
        gate[r]=simd_sum(gate[r]);
        if constexpr(QB_!=0)up[r]=simd_sum(up[r]);
    }
}
inline float activation(float a,float b,float rw,float lim){
    float g=min(float(bfloat(a)),lim),v=clamp(float(bfloat(b)),-lim,lim);
    return float(bfloat(rw*(g/(1.f+metal::precise::exp(-g))*v)));
}

// Equal work for each of the six route slots. A singleton computes 64
// outputs. A pair also uses the formerly idle partner slot, with each
// group computing one 32-channel block for both tokens.
kernel void residualUp222(device const int *ids,device const float *rw,constant float *lim,
    device const bfloat *x,device const uint *w1,device const bfloat *s1,device const bfloat *b1,
    device const uint *w3,device const bfloat *s3,device const bfloat *b3,device float *out,
    device const uint2 *pairs,uint2 tile[[threadgroup_position_in_grid]],
    uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint2 p=pairs[tile.x];
    if(p.x==~0u && p.y==0u)return;
    bool partner=p.x==~0u;
    if(partner)p=pairs[tile.x-1];
    uint first=tile.y*64+uint(partner)*32;
    uint base=uint(ids[p.x])*2304+first;
    auto l=x+(p.x/6)*5120;
    threadgroup float mem[64];
    if(p.y==~0u){
        float g[4],v[4];
        matrixFma<2,2,5120,4>(w1,s1,b1,w3,s3,b3,base+warp*4,l,l,lane,g,v);
        if(lane<4)mem[warp*4+lane]=activation(g[lane],v[lane],rw[p.x],lim[0]);
    }else{
        float2 g[2],v[2];
        matrixFma<2,2,5120,2>(w1,s1,b1,w3,s3,b3,base+warp*2,l,x+(p.y/6)*5120,lane,g,v);
        if(lane<2)for(uint j=0;j<2;j++)
            mem[32*j+warp*2+lane]=activation(g[lane][j],v[lane][j],rw[p[j]],lim[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(warp<2){
        uint pos=p.y==~0u?p.x*2304+warp*32:p[warp]*2304;
        out[pos+first+lane]=ds_e4(mem[warp*32+lane]);
    }
}

// At most six tokens, each with six distinct experts. Sort by expert and
// original slot. Preserve the paired plan for residual projections and audit.
struct Occurrences {uint size,expert,slot[6];};
kernel void groupTokens(device const uint *ids,device uint2 *pairs,device Occurrences *groups,
   device uint2 *other,constant uint &count,constant uint &cut,device uint *grid,
   uint i[[thread_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    threadgroup uint totals[2];
    uint id=i<count?ids[i]:~0u,n=0,prior=0,position=0,next=~0u;
    for(uint j=0;j<count;j++){
        uint e=ids[j];
        position+=uint(e<id||(e==id&&j<i));
        if(e==id){
            n++;
            prior+=uint(j<i);
            if(j>i)next=min(next,j);
        }
    }
    if(i<count){
        uint2 pair=(prior&1)?uint2(~0u):uint2(i,next);
        pairs[position]=pair;
        // An excluded slot is distinct from an active pair's second half.
        other[position]=n>=cut?uint2(~0u,0u):pair;
    }
    bool take=prior==0 && n>=cut;
    uint rank=simd_prefix_exclusive_sum(uint(take)),sum=simd_sum(uint(take));
    if(!lane)totals[i/32]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint active=totals[0]+totals[1];
    if(!i) {
        for(uint d=0;d<3;d++){
            grid[3*d]=active;
            grid[3*d+1]=d==0?144:(d==1?72:160);
            grid[3*d+2]=1;
        }
    }
    if(i>=active && i<count/cut)groups[i].size=0;
    if(!take)return;
    if(i>=32)rank+=totals[0];
    groups[rank].expert=id;
    groups[rank].size=n;
    uint r=0;
    for(uint j=0;j<count;j++)if(ids[j]==id)groups[rank].slot[r++]=j;
}
inline uint layoutAt(uint r,uint c,uint k){
   return (r*32+c)*32+(k^((r*4+(c>>2))&31));
}
using Tile=omlx_nax::BaseNAXFrag;
using BF=Tile::dtype_frag_t<bfloat>;
using Acc=Tile::dtype_frag_t<float>;
// One 16-element dot per matrix multiply. Each SIMD group owns exactly
// the K positions that one lane of the old kernel used to accumulate.
// Gate and up occupy the two output fragments. Down uses 32 adjacent rows.
template<bool Up,int K,int R,typename X>
inline void product(device const X* x,device const Occurrences& plan,
    device const uint *w,device const bfloat *s,device const bfloat *b,
    device const uint *w3,device const bfloat *s3,device const bfloat *b3,
    uint tile,uint sg,threadgroup float *scratch){
    short2 c=Tile::get_coord();
    uint row=c.y,offset=c.x,slot=plan.slot[min(row,plan.size-1)];
    uint base=plan.expert*R+tile*(Up?16:32);
    uint src=(Up?slot/6:slot)*K;
    float4 sum[2]={float4(0),float4(0)};
    for(uint k=sg*16;k<K;k+=512){
        BF a=BF(0),m0,m1;
        float t=0;
        for(uint j=0;j<4;j++){
            a[j]=bfloat(x[src+k+offset+j]);
            t+=float(a[j]);
        }
        // Inputs are E4M3 values sharing a power-of-two scale over 32
        // elements. These sums of 16 terms are exact in FP32.
        t+=simd_shuffle_xor(t,1);
        t+=simd_shuffle_xor(t,8);
        for(uint h=0;h<2;h++){
            uint index=(base+row+8*h)*(K/16)+k/16;
            uint v0=w[index]>>(offset*2);
            uint v1=(Up?w3[index]:w[index+K])>>(offset*2);
            for(uint j=0;j<4;j++){
                m0[h*4+j]=bfloat(float((v0>>(2*j))&3u));
                m1[h*4+j]=bfloat(float((v1>>(2*j))&3u));
            }
        }
        Acc d0=Acc(0),d1=Acc(0);
        Tile::mma(d0,d1,a,metal::false_type{},m0,m1,metal::true_type{});
        for(uint j=0;j<4;j++){
            uint g=(base+offset+j)*(K/64)+k/64;
            sum[0][j]=fma(float(s[g]),d0[j],fma(float(b[g]),t,sum[0][j]));
            float sc=Up?float(s3[g]):float(s[g+K/4]);
            float bias=Up?float(b3[g]):float(b[g+K/4]);
            sum[1][j]=fma(sc,d1[j],fma(bias,t,sum[1][j]));
        }
    }
    if(row<plan.size)for(uint j=0;j<4;j++){
        scratch[layoutAt(row,offset+j,sg)]=sum[0][j];
        scratch[layoutAt(row,16+offset+j,sg)]=sum[1][j];
    }
}
kernel void multiUp(device const Occurrences* plans,device const float* rw,constant uint& cut,
   device const bfloat* x,device const uint *w,device const bfloat *s,device const bfloat *b,
   device const uint *w3,device const bfloat *s3,device const bfloat *b3,device bfloat *out,
   uint2 tile[[threadgroup_position_in_grid]], uint sg[[simdgroup_index_in_threadgroup]],
   uint lane[[thread_index_in_simdgroup]]){
    device const Occurrences& plan=plans[tile.x];
    if(plan.size<cut)return;
    threadgroup float scratch[6144];
    product<true,5120,2304>(x,plan,w,s,b,w3,s3,b3,tile.y,sg,scratch);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=sg;i<16*plan.size;i+=32){
        uint r=i/16,j=i%16,slot=plan.slot[r];
        float g=simd_sum(scratch[layoutAt(r,j,lane)]);
        float v=simd_sum(scratch[layoutAt(r,j+16,lane)]);
        if(!lane)out[slot*2304+tile.y*16+j]=bfloat(activation(g,v,rw[slot],10.f));
    }
}
kernel void multiQuant(device const Occurrences* plans,device const bfloat *mid,device float *out,
   constant uint& cut,uint2 tile[[threadgroup_position_in_grid]],uint lane[[thread_index_in_simdgroup]]){
    device const Occurrences& plan=plans[tile.x];
    if(plan.size<cut)return;
    for(uint j=0;j<plan.size;j++){
        uint pos=plan.slot[j]*2304+tile.y*32+lane;
        out[pos]=ds_e4(float(mid[pos]));
    }
}
kernel void multiDown(device const Occurrences* plans,device const float* x,
    device const uint *w,device const bfloat *s,device const bfloat *b,
    device bfloat *out,constant uint& cut,uint2 tile[[threadgroup_position_in_grid]],
    uint sg[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    device const Occurrences& plan=plans[tile.x];
    if(plan.size<cut)return;
    threadgroup float scratch[6144];
    product<false,2304,5120>(x,plan,w,s,b,w,s,b,tile.y,sg,scratch);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=0;i<plan.size;i++){
        float d=simd_sum(scratch[layoutAt(i,sg,lane)]);
        if(!lane)out[plan.slot[i]*5120+tile.y*32+sg]=bfloat(d);
    }
}
