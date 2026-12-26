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

#include <metal_stdlib>
using namespace metal;
inline float rounded_fp4(uchar code) {
    const float table[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (code & 8 ? -1.0f : 1.0f) * table[code & 7];
}
inline float rounded_fp8(uchar code) {
    const uint a = code & 127, exponent = a >> 3, mantissa = a & 7;
    const float value = exponent == 0 ? float(mantissa) * 0x1p-9f
        : as_type<float>(((exponent + 120u) << 23) | (mantissa << 20));
    return code & 128 ? -value : value;
}
template <typename W, typename P>
inline float read_kv(W window, P pooled,
                     int row, int d, int dim, bool compressed, float pooled_scale, int window_exp, bool reuse) {
    if (compressed) {
        const size_t base = size_t(row) * (dim / 2 + dim / 16);
        const uchar code = (pooled[base + d / 2] >> ((d % 2) * 4)) & 15;
        return rounded_fp4(code) * (reuse ? pooled_scale : rounded_fp8(pooled[base + dim / 2 + d / 16]));
    }
    const size_t base = size_t(row) * (dim + dim / 32);
    return ldexp(rounded_fp8(window[base + d]), reuse ? window_exp : int(window[base + dim + d / 32]) - 127);
}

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

template <typename W_PTR, typename P_PTR>
inline void nax_read_kv_run32_bf16(
    W_PTR window, P_PTR pooled, int row, int d0, int dim, bool compressed,
    threadgroup bfloat16_t* dst)
{
    if (compressed) {
        const size_t base = size_t(row) * (dim / 2 + dim / 16);
        const device uint* c = (const device uint*)(pooled + base + d0 / 2);
        for (int g = 0; g < 4; ++g) {
            const float sc = rounded_fp8(pooled[base + dim / 2 + (d0 + 8 * g) / 16]) * 0x1p14f;
            float v[8];
            fp4_decode8(c[g], v);
            for (int j = 0; j < 8; ++j) dst[8 * g + j] = bfloat16_t(v[j] * sc);
        }
    } else {
        const size_t base = size_t(row) * (dim + dim / 32);
        const float sc = as_type<float>(uint(window[base + dim + d0 / 32] + 8) << 23);
        const device uint* c = (const device uint*)(window + base + d0);
        for (int g = 0; g < 8; ++g) {
            float v[4];
            fp8_decode4(c[g], v);
            for (int j = 0; j < 4; ++j) dst[4 * g + j] = bfloat16_t(v[j] * sc);
        }
    }
}

kernel void B5(device const bfloat *q_all [[buffer(0)]], device const uchar *window_all [[buffer(1)]], device const uchar *pooled_all [[buffer(2)]], device const int *wi_all [[buffer(3)]], device const int *ci_all [[buffer(4)]], device const int *meta_all [[buffer(5)]], constant float *scalep [[buffer(6)]], device float *PV_all [[buffer(7)]], device float *DEN_all [[buffer(8)]], device float *BMAX_all [[buffer(9)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int D=512;
constexpr int H=64;
constexpr int WIS=0;
constexpr int SUBS=8;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int BK = SUBS * 16;

    const uint REQ = threadgroup_position_in_grid.z;
    const device int* meta = meta_all + REQ * 9;
    const uint b = threadgroup_position_in_grid.y;
    if (int(b) >= meta[4]) return;
    const uint hg = threadgroup_position_in_grid.x;

    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x;

    const int W_LEN = meta[0], C_LEN = meta[1], NW = meta[2], NC = meta[3];
    const int count = W_LEN + C_LEN;
    const size_t cmax = size_t(meta[6]), nbmax = size_t(meta[7]);

    auto q = q_all + (size_t(REQ) * size_t(H) + size_t(hg) * 32) * size_t(D);
    auto window = window_all;
    auto pooled = pooled_all;
    auto wi = wi_all + size_t(REQ) * size_t(WIS);
    auto ci = ci_all + size_t(REQ) * cmax;
    auto PV = PV_all + (size_t(REQ) * size_t(H) + size_t(hg) * 32) * nbmax * size_t(D);
    auto DEN = DEN_all + (size_t(REQ) * size_t(H) + size_t(hg) * 32) * nbmax;
    auto BMAX = BMAX_all + (size_t(REQ) * size_t(H) + size_t(hg) * 32) * nbmax;

    threadgroup int rowidx[BK];
    threadgroup uchar iscomp[BK];
    threadgroup bfloat16_t KV[16][D];      // 16 KB for D = 512
    threadgroup float s_red[4][32][16];    // 8 KB
    threadgroup bfloat16_t P[32][16];      // 1 KB
    threadgroup float m_cur[32];
    threadgroup float den_cur[32];
    threadgroup float corr_tg[32];

// meta[2] is the logical depth, REQ the physical row. A side leaf
// consumes the same ancestor window as its sibling, then only its own KV.
// meta[5] is the private compressed-row index, zero for the linear path.
if(tid<128){
    int j=int(b*128+tid);
    bool compressed=j>=W_LEN;
    int old=W_LEN-1-meta[2];
    int r=-1;
    if(j<count){
        if(compressed){
            int id=ci[j-W_LEN];
            if(id>=0 && id<NC)r=(meta[5] && id==NC-1)?meta[5]:id;
        }else if(j>=old) r=128+(j==W_LEN-1?int(REQ):j-old);
        else r=(meta[8]+j)&127;
    }
    rowidx[tid]=r;
    iscomp[tid]=uchar(compressed);
}
    if (tid < 32) {
        m_cur[tid] = -1e30f;
        den_cur[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Frag::dtype_frag_t<float> pv_acc[2][2][2];
    OMLX_NAX_UNROLL
    for (int hh = 0; hh < 2; ++hh)
        for (int cp = 0; cp < 2; ++cp) {
            pv_acc[hh][cp][0] = Frag::dtype_frag_t<float>(0);
            pv_acc[hh][cp][1] = Frag::dtype_frag_t<float>(0);
        }

    const int d_base = int(sg) * 64;
    const float sc_val = scalep[0];

    for (int sub = 0; sub < SUBS; ++sub) {
        if (int(b) * BK + sub * 16 >= count) break;
        const int k_local = int(tid >> 4);
        const int d0 = int(tid & 15u) * 32;
        const int r = rowidx[sub * 16 + k_local];
        if (r >= 0) {
            nax_read_kv_run32_bf16(window, pooled, r, d0, D, iscomp[sub * 16 + k_local] != 0, KV[k_local] + d0);
        } else {
            for (int j = 0; j < 32; ++j) KV[k_local][d0 + j] = bfloat16_t(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        Frag::dtype_frag_t<float> s_acc[2];
        s_acc[0] = Frag::dtype_frag_t<float>(0);
        s_acc[1] = Frag::dtype_frag_t<float>(0);
        OMLX_NAX_UNROLL
        for (int kk = 0; kk < 64; kk += 16) {
            Frag::dtype_frag_t<bfloat16_t> A;
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i)
                for (int c = 0; c < 4; ++c)
                    A[4 * i + c] = KV[fm + 8 * i][d_base + kk + fn + c];
            Frag::dtype_frag_t<bfloat16_t> B[2];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int i = 0; i < 2; ++i) {
                    const device bfloat16_t* qp = q + (16 * f + fm + 8 * i) * D + d_base + kk + fn;
                    const vec<bfloat16_t, 4> qv = *(const device vec<bfloat16_t, 4>*)qp;
                    for (int c = 0; c < 4; ++c) B[f][4 * i + c] = qv[c];
                }
            Frag::mma(s_acc[0], s_acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
        }
        if (sg >= 4) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int i = 0; i < 2; ++i)
                    for (int c = 0; c < 4; ++c)
                        s_red[sg - 4][16 * f + fn + c][fm + 8 * i] = s_acc[f][4 * i + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 4) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int i = 0; i < 2; ++i)
                    for (int c = 0; c < 4; ++c)
                        s_red[sg][16 * f + fn + c][fm + 8 * i] += s_acc[f][4 * i + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k16 = lane & 15u;
        const bool k_valid = rowidx[sub * 16 + k16] >= 0;
        OMLX_NAX_UNROLL
        for (int hp = 0; hp < 2; ++hp) {
            const uint head = sg * 4 + hp * 2 + (lane >> 4);
            const float dot = (s_red[0][head][k16] + s_red[1][head][k16]) + (s_red[2][head][k16] + s_red[3][head][k16]);
            const float sv = k_valid ? dot * sc_val : -INFINITY;
            float m_sub = sv;
            m_sub = max(m_sub, simd_shuffle_xor(m_sub, 8u));
            m_sub = max(m_sub, simd_shuffle_xor(m_sub, 4u));
            m_sub = max(m_sub, simd_shuffle_xor(m_sub, 2u));
            m_sub = max(m_sub, simd_shuffle_xor(m_sub, 1u));
            const float m_old = m_cur[head];
            const float m_new = max(m_old, m_sub);
            const float corr = (m_old > -1e29f && m_new > -1e29f) ? exp(m_old - m_new) : 0.0f;
            const float p = (k_valid && m_new > -1e29f) ? exp(sv - m_new) : 0.0f;
            float psum = p;
            psum += simd_shuffle_xor(psum, 8u);
            psum += simd_shuffle_xor(psum, 4u);
            psum += simd_shuffle_xor(psum, 2u);
            psum += simd_shuffle_xor(psum, 1u);
            P[head][k16] = bfloat16_t(p);
            if (k16 == 0) {
                m_cur[head] = m_new;
                den_cur[head] = den_cur[head] * corr + psum;
                corr_tg[head] = corr;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        OMLX_NAX_UNROLL
        for (int hh = 0; hh < 2; ++hh) {
            if (sub > 0) {
                const float c0 = corr_tg[16 * hh + fm];
                const float c1 = corr_tg[16 * hh + fm + 8];
                OMLX_NAX_UNROLL
                for (int cp = 0; cp < 2; ++cp)
                    for (int f = 0; f < 2; ++f)
                        for (int c = 0; c < 4; ++c) {
                            pv_acc[hh][cp][f][c] *= c0;
                            pv_acc[hh][cp][f][4 + c] *= c1;
                        }
            }
            Frag::dtype_frag_t<bfloat16_t> A;
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i)
                for (int c = 0; c < 4; ++c)
                    A[4 * i + c] = P[16 * hh + fm + 8 * i][fn + c];
            OMLX_NAX_UNROLL
            for (int cp = 0; cp < 2; ++cp) {
                const int d_cp = d_base + cp * 32;
                Frag::dtype_frag_t<bfloat16_t> B[2];
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int i = 0; i < 2; ++i)
                        for (int c = 0; c < 4; ++c)
                            B[f][4 * i + c] = KV[fm + 8 * i][d_cp + 16 * f + fn + c];
                Frag::mma(pv_acc[hh][cp][0], pv_acc[hh][cp][1], A, metal::false_type{}, B[0], B[1], metal::false_type{});
            }
        }
        if (sub + 1 < SUBS) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    OMLX_NAX_UNROLL
    for (int hh = 0; hh < 2; ++hh)
        for (int i = 0; i < 2; ++i) {
            const uint head = uint(16 * hh + fm + 8 * i);
            const size_t base = (size_t(head) * nbmax + b) * D + d_base;
            OMLX_NAX_UNROLL
            for (int cp = 0; cp < 2; ++cp)
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c)
                        PV[base + cp * 32 + 16 * f + fn + c] = pv_acc[hh][cp][f][4 * i + c];
        }
    if (tid < 32) {
        const float mm = m_cur[tid];
        BMAX[tid * nbmax + b] = mm > -1e29f ? mm : -INFINITY;
        DEN[tid * nbmax + b] = den_cur[tid];
    }

}

kernel void D6(device const bfloat *q_all [[buffer(0)]], device const uchar *window_all [[buffer(1)]], device const uchar *pooled_all [[buffer(2)]], device const int *wi_all [[buffer(3)]], device const int *ci_all [[buffer(4)]], device const int *meta_all [[buffer(5)]], constant float *scalep [[buffer(6)]], device float *PV_all [[buffer(7)]], device float *DEN_all [[buffer(8)]], device float *BMAX_all [[buffer(9)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int D=512;
constexpr int H=64;
constexpr int WIS=0;
constexpr int SUBS=8;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int BK = SUBS * 16;

    const uint REQ = threadgroup_position_in_grid.z;
    const device int* meta = meta_all + REQ * 9;
    const uint b = threadgroup_position_in_grid.y;
    if (int(b) >= meta[4]) return;
    const uint hg = threadgroup_position_in_grid.x;

    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x;

    const int W_LEN = meta[0], C_LEN = meta[1], NW = meta[2], NC = meta[3];
    const int count = W_LEN + C_LEN;
    const size_t cmax = size_t(meta[6]), nbmax = size_t(meta[7]);

    auto q = q_all + (size_t(REQ) * size_t(H) + size_t(hg) * 32) * size_t(D);
    auto window = window_all + size_t(meta[8]) * size_t(D + D / 32);
    auto pooled = pooled_all + size_t(meta[5]) * size_t(D / 2 + D / 16);
    auto wi = wi_all + size_t(REQ) * size_t(WIS);
    auto ci = ci_all + size_t(REQ) * cmax;
    auto PV = PV_all + (size_t(REQ) * size_t(H) + size_t(hg) * 32) * nbmax * size_t(D);
    auto DEN = DEN_all + (size_t(REQ) * size_t(H) + size_t(hg) * 32) * nbmax;
    auto BMAX = BMAX_all + (size_t(REQ) * size_t(H) + size_t(hg) * 32) * nbmax;

    threadgroup int rowidx[BK];
    threadgroup uchar iscomp[BK];
    threadgroup bfloat16_t KV[16][D];      // 16 KB for D = 512
    threadgroup float s_red[4][32][16];    // 8 KB
    threadgroup bfloat16_t P[32][16];      // 1 KB
    threadgroup float m_cur[32];
    threadgroup float den_cur[32];
    threadgroup float corr_tg[32];

    if (tid < uint(BK)) {
        const int j = int(b) * BK + int(tid);
        const bool compressed = j >= W_LEN;
        const int row = j >= count ? -1 : compressed ? ci[j - W_LEN] : wi[j];
        const bool ok = row >= 0 && row < (compressed ? NC : NW);
        rowidx[tid] = ok ? row : -1;
        iscomp[tid] = compressed ? 1 : 0;
    }
    if (tid < 32) {
        m_cur[tid] = -1e30f;
        den_cur[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Frag::dtype_frag_t<float> pv_acc[2][2][2];
    OMLX_NAX_UNROLL
    for (int hh = 0; hh < 2; ++hh)
        for (int cp = 0; cp < 2; ++cp) {
            pv_acc[hh][cp][0] = Frag::dtype_frag_t<float>(0);
            pv_acc[hh][cp][1] = Frag::dtype_frag_t<float>(0);
        }

    const int d_base = int(sg) * 64;
    const float sc_val = scalep[0];

    for (int sub = 0; sub < SUBS; ++sub) {
        if (int(b) * BK + sub * 16 >= count) break;
        const int k_local = int(tid >> 4);
        const int d0 = int(tid & 15u) * 32;
        const int r = rowidx[sub * 16 + k_local];
        if (r >= 0) {
            nax_read_kv_run32_bf16(window, pooled, r, d0, D, iscomp[sub * 16 + k_local] != 0, KV[k_local] + d0);
        } else {
            for (int j = 0; j < 32; ++j) KV[k_local][d0 + j] = bfloat16_t(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        Frag::dtype_frag_t<float> s_acc[2];
        s_acc[0] = Frag::dtype_frag_t<float>(0);
        s_acc[1] = Frag::dtype_frag_t<float>(0);
        OMLX_NAX_UNROLL
        for (int kk = 0; kk < 64; kk += 16) {
            Frag::dtype_frag_t<bfloat16_t> A;
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i)
                for (int c = 0; c < 4; ++c)
                    A[4 * i + c] = KV[fm + 8 * i][d_base + kk + fn + c];
            Frag::dtype_frag_t<bfloat16_t> B[2];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int i = 0; i < 2; ++i) {
                    const device bfloat16_t* qp = q + (16 * f + fm + 8 * i) * D + d_base + kk + fn;
                    const vec<bfloat16_t, 4> qv = *(const device vec<bfloat16_t, 4>*)qp;
                    for (int c = 0; c < 4; ++c) B[f][4 * i + c] = qv[c];
                }
            Frag::mma(s_acc[0], s_acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
        }
        if (sg >= 4) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int i = 0; i < 2; ++i)
                    for (int c = 0; c < 4; ++c)
                        s_red[sg - 4][16 * f + fn + c][fm + 8 * i] = s_acc[f][4 * i + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 4) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int i = 0; i < 2; ++i)
                    for (int c = 0; c < 4; ++c)
                        s_red[sg][16 * f + fn + c][fm + 8 * i] += s_acc[f][4 * i + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k16 = lane & 15u;
        const bool k_valid = rowidx[sub * 16 + k16] >= 0;
        OMLX_NAX_UNROLL
        for (int hp = 0; hp < 2; ++hp) {
            const uint head = sg * 4 + hp * 2 + (lane >> 4);
            const float dot = (s_red[0][head][k16] + s_red[1][head][k16]) + (s_red[2][head][k16] + s_red[3][head][k16]);
            const float sv = k_valid ? dot * sc_val : -INFINITY;
            float m_sub = sv;
            m_sub = max(m_sub, simd_shuffle_xor(m_sub, 8u));
            m_sub = max(m_sub, simd_shuffle_xor(m_sub, 4u));
            m_sub = max(m_sub, simd_shuffle_xor(m_sub, 2u));
            m_sub = max(m_sub, simd_shuffle_xor(m_sub, 1u));
            const float m_old = m_cur[head];
            const float m_new = max(m_old, m_sub);
            const float corr = (m_old > -1e29f && m_new > -1e29f) ? exp(m_old - m_new) : 0.0f;
            const float p = (k_valid && m_new > -1e29f) ? exp(sv - m_new) : 0.0f;
            float psum = p;
            psum += simd_shuffle_xor(psum, 8u);
            psum += simd_shuffle_xor(psum, 4u);
            psum += simd_shuffle_xor(psum, 2u);
            psum += simd_shuffle_xor(psum, 1u);
            P[head][k16] = bfloat16_t(p);
            if (k16 == 0) {
                m_cur[head] = m_new;
                den_cur[head] = den_cur[head] * corr + psum;
                corr_tg[head] = corr;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        OMLX_NAX_UNROLL
        for (int hh = 0; hh < 2; ++hh) {
            if (sub > 0) {
                const float c0 = corr_tg[16 * hh + fm];
                const float c1 = corr_tg[16 * hh + fm + 8];
                OMLX_NAX_UNROLL
                for (int cp = 0; cp < 2; ++cp)
                    for (int f = 0; f < 2; ++f)
                        for (int c = 0; c < 4; ++c) {
                            pv_acc[hh][cp][f][c] *= c0;
                            pv_acc[hh][cp][f][4 + c] *= c1;
                        }
            }
            Frag::dtype_frag_t<bfloat16_t> A;
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i)
                for (int c = 0; c < 4; ++c)
                    A[4 * i + c] = P[16 * hh + fm + 8 * i][fn + c];
            OMLX_NAX_UNROLL
            for (int cp = 0; cp < 2; ++cp) {
                const int d_cp = d_base + cp * 32;
                Frag::dtype_frag_t<bfloat16_t> B[2];
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int i = 0; i < 2; ++i)
                        for (int c = 0; c < 4; ++c)
                            B[f][4 * i + c] = KV[fm + 8 * i][d_cp + 16 * f + fn + c];
                Frag::mma(pv_acc[hh][cp][0], pv_acc[hh][cp][1], A, metal::false_type{}, B[0], B[1], metal::false_type{});
            }
        }
        if (sub + 1 < SUBS) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    OMLX_NAX_UNROLL
    for (int hh = 0; hh < 2; ++hh)
        for (int i = 0; i < 2; ++i) {
            const uint head = uint(16 * hh + fm + 8 * i);
            const size_t base = (size_t(head) * nbmax + b) * D + d_base;
            OMLX_NAX_UNROLL
            for (int cp = 0; cp < 2; ++cp)
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c)
                        PV[base + cp * 32 + 16 * f + fn + c] = pv_acc[hh][cp][f][4 * i + c];
        }
    if (tid < 32) {
        const float mm = m_cur[tid];
        BMAX[tid * nbmax + b] = mm > -1e29f ? mm : -INFINITY;
        DEN[tid * nbmax + b] = den_cur[tid];
    }

}
