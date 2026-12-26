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

kernel void B13_2(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=2304;
constexpr int NB_ROWS=2304;
constexpr int K=5120;
constexpr int NB=2;
constexpr int S=4;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}

kernel void B13_3(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=2304;
constexpr int NB_ROWS=2304;
constexpr int K=5120;
constexpr int NB=3;
constexpr int S=4;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}

kernel void B13_4(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=2304;
constexpr int NB_ROWS=2304;
constexpr int K=5120;
constexpr int NB=4;
constexpr int S=4;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}

kernel void B13_5(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=2304;
constexpr int NB_ROWS=2304;
constexpr int K=5120;
constexpr int NB=5;
constexpr int S=4;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}

kernel void B13_6(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=2304;
constexpr int NB_ROWS=2304;
constexpr int K=5120;
constexpr int NB=6;
constexpr int S=4;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}

kernel void D2(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=1280;
constexpr int NB_ROWS=512;
constexpr int K=5120;
constexpr int NB=5;
constexpr int S=8;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}

kernel void D9(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=5120;
constexpr int NB_ROWS=0;
constexpr int K=8192;
constexpr int NB=5;
constexpr int S=4;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}

kernel void context5120(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=512;
constexpr int NB_ROWS=0;
constexpr int K=5120;
constexpr int NB=6;
constexpr int S=4;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}

kernel void context15360(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=5120;
constexpr int NB_ROWS=0;
constexpr int K=15360;
constexpr int NB=6;
constexpr int S=4;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}

kernel void B46_2(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=4096;
constexpr int NB_ROWS=0;
constexpr int K=1280;
constexpr int NB=2;
constexpr int S=8;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}

kernel void B46_3(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=4096;
constexpr int NB_ROWS=0;
constexpr int K=1280;
constexpr int NB=3;
constexpr int S=8;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}

kernel void B46_4(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=4096;
constexpr int NB_ROWS=0;
constexpr int K=1280;
constexpr int NB=4;
constexpr int S=8;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}

kernel void B46_5(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=4096;
constexpr int NB_ROWS=0;
constexpr int K=1280;
constexpr int NB=5;
constexpr int S=8;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}

kernel void B46_6(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=4096;
constexpr int NB_ROWS=0;
constexpr int K=1280;
constexpr int NB=6;
constexpr int S=8;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}

kernel void B13_16(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=2304;
constexpr int NB_ROWS=2304;
constexpr int K=5120;
constexpr int NB=16;
constexpr int S=4;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}

kernel void B46_16(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=4096;
constexpr int NB_ROWS=0;
constexpr int K=1280;
constexpr int NB=16;
constexpr int S=8;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}

kernel void wideD2(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=1280;
constexpr int NB_ROWS=512;
constexpr int K=5120;
constexpr int NB=16;
constexpr int S=8;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}

kernel void wideD9(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=5120;
constexpr int NB_ROWS=0;
constexpr int K=8192;
constexpr int NB=16;
constexpr int S=4;

    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }

}
