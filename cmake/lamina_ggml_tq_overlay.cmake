# cmake/lamina_ggml_tq_overlay.cmake - the pinned ggml's MMQ prompt kernels as the engine builds them: Gyro-L's trellis types
# (TQP5, TQP6, TQP7) added, the kernels a CUDA build never launches left out, each expert's matrix read where it lies.
#
# The agentionai llama.cpp fork has the trellis types in its ggml (ggml.h enum, ggml-cuda/tq.cuh, a tile loader, MMQ configs and
# routing, template instances).  Upstream does not.  This script writes, at configure time, a small OVERLAY of the pinned ggml-cuda
# headers into the build tree: copies of ggml.h, mmq.cuh, mmq-load-tiles.cuh and the mmq-config-*.cuh with the trellis types added
# the way IQ2_XS is handled (the same Q8_0_16 tile layout, dot kernels and configs: the fork's own numbers for them are copies of
# IQ2_XS's), plus tq.cuh / tq-mmq-tiles.cuh from third_party/ggml-tq and three template instances.  mmq.cuh's copy also leaves out
# two kinds of mul_mat_q instances no launch of this engine reaches: those of the fused gate/up/GLU, which the engine never asks
# for, and those of launch_mul_mat_q's force_tiling branch, which AMD's GPUs alone take; and mul_mat_q takes a base address
# per expert (mmq_args.x_tab), so the prompt path reads an expert's matrix in a cache slot or staging, not a gathered copy.
# Every MMQ instance, ggml's own included, is compiled from the overlay's copies; only the lamina_mmq target and its FP4 objects
# see the overlay (it comes first on their include path).
#
# Every edit is anchored on pinned text; if an anchor is missing (another ggml), the script says so and the overlay stays off
# (LAMINA_TQ_OVERLAY_OK=OFF): the engine then reads trellis prompts through the FP16 path, and ggml's instances are built from its
# own files, every variant in.
#
#   lamina_ggml_tq_overlay(<ggml dir> <out dir>)  ->  LAMINA_TQ_OVERLAY_OK (parent scope)

function(lamina_ggml_tq_overlay GGML OUT)
  set(LAMINA_TQ_OVERLAY_OK OFF PARENT_SCOPE)
  set(_cu "${GGML}/src/ggml-cuda")
  set(_inc "${GGML}/include")
  set(_tq "${CMAKE_SOURCE_DIR}/third_party/ggml-tq")
  foreach(_f "${_inc}/ggml.h" "${_cu}/mmq.cuh" "${_cu}/mmq-load-tiles.cuh" "${_cu}/common.cuh")
    if(NOT EXISTS "${_f}")
      message(STATUS "ggml-cuda overlay: ${_f} is missing: off")
      return()
    endif()
  endforeach()

  # ---- helpers: read a file with LF line ends; insert text before / after the single occurrence of an anchor, or put
  # text in its place; write a file only when its text changes (a configure then leaves the MMQ instances that include it
  # alone) ---------------------------------------------------------------------------------------------------------------
  function(_tq_write PATH TEXT)   # a function: the text is a variable here, never read again as CMake code
    file(WRITE "${PATH}.tmp" "${TEXT}")
    file(COPY_FILE "${PATH}.tmp" "${PATH}" ONLY_IF_DIFFERENT)
    file(REMOVE "${PATH}.tmp")
  endfunction()
  macro(_tq_read VAR PATH)
    file(READ "${PATH}" ${VAR})
    string(REPLACE "\r\n" "\n" ${VAR} "${${VAR}}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PATH}")
  endmacro()
  macro(_tq_edit VAR WHERE ANCHOR TEXT)   # WHERE = BEFORE | AFTER | REPLACE; the anchor must occur exactly once
    string(FIND "${${VAR}}" "${ANCHOR}" _p)
    if(_p LESS 0)
      set(_tq_fail "anchor not found: ${ANCHOR}")
    else()
      string(LENGTH "${ANCHOR}" _alen)
      math(EXPR _after "${_p} + ${_alen}")
      string(SUBSTRING "${${VAR}}" ${_after} -1 _tail)
      string(FIND "${_tail}" "${ANCHOR}" _p2)
      if(NOT _p2 LESS 0)
        set(_tq_fail "anchor is not unique: ${ANCHOR}")
      else()
        string(SUBSTRING "${${VAR}}" 0 ${_p} _head)
        if("${WHERE}" STREQUAL "AFTER")
          set(${VAR} "${_head}${ANCHOR}${TEXT}${_tail}")
        elseif("${WHERE}" STREQUAL "REPLACE")
          set(${VAR} "${_head}${TEXT}${_tail}")
        else()
          set(${VAR} "${_head}${TEXT}${ANCHOR}${_tail}")
        endif()
      endif()
    endif()
  endmacro()
  macro(_tq_edit_all VAR ANCHOR TEXT COUNT)   # every occurrence of the anchor replaced; it must occur COUNT times
    string(LENGTH "${ANCHOR}" _alen)
    set(_rest "${${VAR}}")
    set(_n 0)
    string(FIND "${_rest}" "${ANCHOR}" _p)
    while(NOT _p LESS 0)
      math(EXPR _n "${_n} + 1")
      math(EXPR _p "${_p} + ${_alen}")
      string(SUBSTRING "${_rest}" ${_p} -1 _rest)
      string(FIND "${_rest}" "${ANCHOR}" _p)
    endwhile()
    if(NOT _n EQUAL ${COUNT})
      set(_tq_fail "anchor found ${_n} times, not ${COUNT}: ${ANCHOR}")
    else()
      string(REPLACE "${ANCHOR}" "${TEXT}" ${VAR} "${${VAR}}")
    endif()
  endmacro()
  set(_tq_fail "")

  file(MAKE_DIRECTORY "${OUT}/include" "${OUT}/template-instances")

  # ---- the whole header set of ggml-cuda and ggml/include is copied: quote includes resolve next to the including file,
  # so a header left in the pinned directory would pull the pinned mmq.cuh / ggml.h back in beside the patched ones -------
  file(GLOB _all_cu "${_cu}/*.cuh" "${_cu}/*.h")
  foreach(_f IN LISTS _all_cu)
    get_filename_component(_n "${_f}" NAME)
    if(_n STREQUAL "mmq.cuh" OR _n STREQUAL "mmq-load-tiles.cuh" OR _n MATCHES "^mmq-config-.*\\.cuh$")
      continue()   # written edited below
    endif()
    configure_file("${_f}" "${OUT}/${_n}" COPYONLY)
  endforeach()
  configure_file("${_cu}/quantize.cu" "${OUT}/quantize.cu" COPYONLY)   # compiled from here: it includes mmq.cuh
  if(IS_DIRECTORY "${_cu}/vendors")
    file(COPY "${_cu}/vendors" DESTINATION "${OUT}")
  endif()
  file(GLOB _all_inc "${_inc}/*.h")
  foreach(_f IN LISTS _all_inc)
    get_filename_component(_n "${_f}" NAME)
    if(NOT _n STREQUAL "ggml.h")   # written edited below
      configure_file("${_f}" "${OUT}/include/${_n}" COPYONLY)
    endif()
  endforeach()

  # ---- ggml.h: the enumerators (values above GGML_TYPE_COUNT: ggml's own tables never see them) --------------------------
  _tq_read(_h "${_inc}/ggml.h")
  _tq_edit(_h BEFORE "        GGML_TYPE_COUNT   = 44,"
    "        GGML_TYPE_TQP5    = 147, // Gyro-L's pair trellis (the agentionai fork's ids; this engine's overlay)
        GGML_TYPE_TQP6    = 148,
        GGML_TYPE_TQP7    = 149,
")
  _tq_write("${OUT}/include/ggml.h" "${_h}")

  # ---- mmq.cuh: routing of the trellis types as IQ2_XS ----------------------------------------------------------------
  _tq_read(_m "${_cu}/mmq.cuh")
  _tq_edit(_m AFTER "        case GGML_TYPE_IQ2_XXS:\n        case GGML_TYPE_IQ2_XS:\n"
    "        case GGML_TYPE_TQP5:\n        case GGML_TYPE_TQP6:\n        case GGML_TYPE_TQP7:\n")
  _tq_edit(_m AFTER "        case GGML_TYPE_IQ2_XS:  return MMQ_DP4A_TXS_Q8_0_16;\n"
    "        case GGML_TYPE_TQP5:    return MMQ_DP4A_TXS_Q8_0_16;\n        case GGML_TYPE_TQP6:    return MMQ_DP4A_TXS_Q8_0_16;\n        case GGML_TYPE_TQP7:    return MMQ_DP4A_TXS_Q8_0_16;\n")
  _tq_edit(_m BEFORE "            case GGML_TYPE_IQ3_XXS:\n                return ggml_cuda_mmq_util_funcs(\n                    VDR_IQ3_XXS_Q8_1_MMQ,"
    "            case GGML_TYPE_TQP5:\n            case GGML_TYPE_TQP6:\n            case GGML_TYPE_TQP7:\n                return ggml_cuda_mmq_util_funcs(\n                    VDR_IQ2_XS_Q8_1_MMQ,\n                    ggml_cuda_mmq_load_tiles_tq<type, J, fallback>,\n                    ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_dp4a<type, J, fallback>,\n                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);\n")
  _tq_edit(_m BEFORE "        case GGML_TYPE_IQ3_XXS:\n            return ggml_cuda_mmq_util_funcs(\n                -1,\n                ggml_cuda_mmq_load_tiles_iq3_xxs<type, J, fallback>,"
    "        case GGML_TYPE_TQP5:\n        case GGML_TYPE_TQP6:\n        case GGML_TYPE_TQP7:\n            return ggml_cuda_mmq_util_funcs(\n                -1,\n                ggml_cuda_mmq_load_tiles_tq<type, J, fallback>,\n                ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, fallback, prec_src1>,\n                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);\n")
  _tq_edit(_m AFTER "extern DECL_MMQ_CASE(GGML_TYPE_IQ4_XS);\n"
    "extern DECL_MMQ_CASE(GGML_TYPE_TQP5);\nextern DECL_MMQ_CASE(GGML_TYPE_TQP6);\nextern DECL_MMQ_CASE(GGML_TYPE_TQP7);\n")

  # ---- mmq.cuh: the mul_mat_q instances no launch of this engine reaches ---------------------------------------------
  # launch_mul_mat_q's force_tiling branch runs where multi_block_cu, on AMD's GCN and CDNA alone: the cc an NVIDIA GPU
  # gets (src/prefill/ggml_cuda_host.cu: 100 * major + 10 * minor) is never in AMD's range, so under CUDA the branch is
  # dead, yet it instantiates a second mul_mat_q a type, tile width and row layout.  It is compiled under HIP alone.
  # For AMD's GPUs, which the engine does not support yet: a HIP build defines GGML_USE_HIP and gets the branch back once
  # ggml_cuda_info() gives AMD's cc (GGML_CUDA_CC_OFFSET_AMD and the gfx id, as ggml-cuda.cu does).
  _tq_edit(_m BEFORE "    const bool force_tiling = multi_block_cu &&\n"
    "#if defined(GGML_USE_HIP) // GCN and CDNA's force_tiling: no NVIDIA GPU takes it (lamina_ggml_tq_overlay.cmake)\n")
  _tq_edit(_m BEFORE "    GGML_ASSERT(ntiles_dst * blocks_per_ne00_fd.z < (1 << 30));" "#endif // defined(GGML_USE_HIP)\n\n")
  # the fused gate/up/GLU (a gate in mmq_args.fusion) the engine never asks for, and every type that has it (Q4_K, Q5_K,
  # Q6_K, Q8_0, IQ4_XS, NVFP4) would build mul_mat_q again with it; the assert that refuses a gate stays
  _tq_edit(_m REPLACE
    "    if constexpr (!fallback && ggml_cuda_mmq_fusion_supported(type)) {\n        if (args.fusion.gate) {\n            mul_mat_q_switch_J<type, fallback, prec_src1, true>(ctx, args, stream);\n            return;\n        }\n    }\n"
    "    // no fused gate/up/GLU: the engine passes no gate (lamina_ggml_tq_overlay.cmake)\n")

  # ---- mmq.cuh: x as 16 bases, so the prompt's experts are read where they lie (src/prefill/moe_mmq.cu) --------------
  # mul_mat_q takes x as 16 `const char * __restrict__` parameters, and a channel's matrix starts at the one its index
  # picks (the last for the channels past it) plus the channel's stride: mmq_args.x_tab's bases with a stride of 0, each
  # expert where its blob lies, or x sixteen times.  The pick reads kernel parameters, so the weights keep their
  # non-coherent global loads; an array parameter indexed at run time would be copied to local memory and read through
  # generic loads (measured: products 1.2-2.5x slower).
  set(_xparams "const char * __restrict__ x0")
  set(_xargs "(b)[0]")
  set(_xpick "(")
  foreach(_i RANGE 1 15)
    string(APPEND _xparams ", const char * __restrict__ x${_i}")
    string(APPEND _xargs ", (b)[${_i}]")
    math(EXPR _prev "${_i} - 1")
    string(APPEND _xpick "(c) == ${_prev} ? x${_prev} : ")
  endforeach()
  string(APPEND _xpick "x15)")
  _tq_edit(_m BEFORE
    "template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion, bool force_tiling = false>\n__launch_bounds__"
    "// LAMINA: x as 16 bases (lamina_ggml_tq_overlay.cmake)\n#define LAMINA_MMQ_X_PARAMS ${_xparams}\n#define LAMINA_MMQ_X_PICK(c) ${_xpick}\n#define LAMINA_MMQ_X_ARGS(b) ${_xargs}\n\n")
  _tq_edit(_m REPLACE "static __global__ void mul_mat_q(\n        const char * __restrict__ x, const char * __restrict__ x_gate,"
    "static __global__ void mul_mat_q(\n        LAMINA_MMQ_X_PARAMS, const char * __restrict__ x_gate,")
  set(_xoff "const int offset_x = fastdiv(wt, sample_ratio)*stride_sample_x + fastdiv(zt, channel_ratio)*stride_channel_x + it*")
  set(_xbase "const char * x = dense ? x0 : LAMINA_MMQ_X_PICK(fastdiv(zt, channel_ratio));")
  _tq_edit(_m BEFORE "        ${_xoff}I_dst*stride_row_x;" "        ${_xbase}\n")   # one tile, tiling
  _tq_edit(_m BEFORE "\n        ${_xoff}I*stride_row_x;" "\n        ${_xbase}")      # stream-k, the tiles it finishes
  _tq_edit(_m BEFORE "\n    ${_xoff}I*stride_row_x;" "\n    ${_xbase}")              # stream-k, its last tile's part
  _tq_edit(_m AFTER "    ggml_cuda_mm_fusion_args_device fusion = {}; // gate != nullptr selects the fused gate/up/GLU path\n"
    "    const char * const * x_tab = nullptr; // LAMINA: 16 channels' own bases (LAMINA_MMQ_X_PARAMS), else x for each\n")
  _tq_edit(_m AFTER "static void launch_mul_mat_q(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {\n"
    "    GGML_ASSERT(!args.x_tab || args.nchannels_x <= 16); // LAMINA: the kernel's 16 bases\n    const char * xb[16];\n    for (int i = 0; i < 16; ++i) {\n        xb[i] = args.x_tab ? args.x_tab[i] : args.x;\n    }\n")
  _tq_edit_all(_m "(args.x, (const char *) args.fusion.gate," "(LAMINA_MMQ_X_ARGS(xb), (const char *) args.fusion.gate," 3)

  # ---- mmq.cuh: a dense product's kernel, without the experts' pick and row map ---------------------------------------
  # The picked base takes registers through the whole tile: on an RTX 3090 a dense model's Q4_0 prompt products ran 2%
  # longer than ggml's kernel, Q6_K's and Q8_0's up to 1% on an RTX 5070 Ti.  An instance of its own for those types at
  # the widest tile, which every chunk of 113 rows or more takes, reads the one matrix; the other types and widths, where
  # it measured no gain or runs short, keep the one kernel and the program its size.
  _tq_edit(_m BEFORE "// LAMINA: x as 16 bases (lamina_ggml_tq_overlay.cmake)\n"
    "// LAMINA: whether dense products have a kernel of their own (lamina_ggml_tq_overlay.cmake)\ntemplate <ggml_type type, int J, bool fallback, bool has_fusion>\nstatic constexpr bool lamina_mmq_dense = J == 128 && !fallback && !has_fusion &&\n    (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0);\n\n")
  _tq_edit(_m REPLACE "bool has_fusion, bool force_tiling = false>\n__launch_bounds__"
    "bool has_fusion, bool force_tiling = false, bool dense = false>\n__launch_bounds__")
  _tq_edit_all(_m "if (ids_dst) {" "if (!dense && ids_dst) {" 3)
  _tq_edit(_m AFTER "    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, J, fallback, prec_src1, has_fusion>), nbytes_shared);\n"
    "    auto * kernel = mul_mat_q<type, J, fallback, prec_src1, has_fusion>;\n    if constexpr (lamina_mmq_dense<type, J, fallback, has_fusion>) { // LAMINA\n        if (!args.ids_dst && !args.x_tab) {\n            kernel = mul_mat_q<type, J, fallback, prec_src1, has_fusion, false, true>;\n            CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes_shared);\n        }\n    }\n")
  _tq_edit_all(_m "    mul_mat_q<type, J, fallback, prec_src1, has_fusion><<<" "    kernel<<<" 2)

  # ---- mmq.cuh: the stream-k fixup instantiated once per distinct body (src/prefill/mmq_fixup.cu) ---------------------
  # mul_mat_q_stream_k_fixup is a template of the type, yet its code reads only the tile's width, the row layout, its
  # threads, the tile's rows and the k loop's blocks a step, which the types share: every type's TU compiled the same
  # bodies again.  It becomes a template of those, the launcher calls lamina_mmq_fixup, and that TU alone has the kernels.
  _tq_edit(_m REPLACE
    "template <ggml_type type, int J, bool fallback, ggml_prec prec_src1>\n__launch_bounds__((mul_mat_q_stream_k_fixup_nthreads<type, J, fallback, prec_src1>()), 1)\nstatic __global__ void mul_mat_q_stream_k_fixup("
    "template <int J, bool fallback, int nthreads, int I, int blocks_per_iter> // LAMINA: lamina_mmq_fixup's\n__launch_bounds__(nthreads, 1)\nstatic __global__ void mul_mat_q_stream_k_fixup(")
  _tq_edit(_m REPLACE
    "    constexpr int nwarps          = mul_mat_q_stream_k_fixup_nthreads<type, J, fallback, prec_src1>() / warp_size;\n    constexpr int I               = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);\n    constexpr int qk              = ggml_cuda_type_traits<type>::qk;\n    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(type, J, fallback, prec_src1);\n    constexpr int blocks_per_iter = ITER_K / qk;\n"
    "    constexpr int nwarps          = nthreads / warp_size;\n")
  _tq_edit(_m BEFORE "struct mmq_args {\n"
    "// LAMINA: mul_mat_q_stream_k_fixup's launch: its arguments, and the one TU that instantiates it (src/prefill/mmq_fixup.cu)
struct lamina_mmq_fixup_args {
    const int32_t * ids_dst; const ggml_cuda_mm_id_tile_spec * tile_spec; float * dst; float * tmp_last_tile;
    uint3 blocks_per_ne00; int nrows_x; int ncols_dst; int stride_col_dst; uint3 nchannels_y; int stride_channel_dst;
    uint3 nsamples_y; int stride_sample_dst; uint3 ntj;
};
void lamina_mmq_fixup(int J, bool fallback, int nthreads, int I, int blocks_per_iter, dim3 grid, dim3 block,
        cudaStream_t stream, const lamina_mmq_fixup_args & a);

")
  _tq_edit(_m REPLACE
    "    mul_mat_q_stream_k_fixup<type, J, fallback, prec_src1><<<block_nums_fixup, block_dims_fixup, 0, stream>>>\n        (args.ids_dst, args.tile_spec, args.dst, tmp_fixup.ptr, blocks_per_ne00_fd, args.nrows_x, args.ncols_dst,\n         args.nrows_dst, nchannels_y_fd, args.stride_channel_dst, nsamples_y_fd, args.stride_sample_dst,\n         ntj_fd);"
    "    lamina_mmq_fixup(J, fallback, block_dims_fixup.x*block_dims_fixup.y, config.I, config.K_vram/ggml_cuda_type_traits<type>::qk,
        block_nums_fixup, block_dims_fixup, stream,
        {args.ids_dst, args.tile_spec, args.dst, tmp_fixup.ptr, blocks_per_ne00_fd, (int) args.nrows_x, (int) args.ncols_dst,
         (int) args.nrows_dst, nchannels_y_fd, (int) args.stride_channel_dst, nsamples_y_fd, (int) args.stride_sample_dst,
         ntj_fd});")
  _tq_write("${OUT}/mmq.cuh" "${_m}")

  # ---- mmq-load-tiles.cuh: the loader, at the end -------------------------------------------------------------------
  _tq_read(_l "${_cu}/mmq-load-tiles.cuh")
  _tq_write("${OUT}/mmq-load-tiles.cuh" "${_l}\n#include \"tq-mmq-tiles.cuh\"\n")
  foreach(_n tq.cuh tq-mmq-tiles.cuh ggml-common-tq.h tq_lut_i8.cuh tq_states8.cuh)
    configure_file("${_tq}/${_n}" "${OUT}/${_n}" COPYONLY)
  endforeach()

  # ---- mmq-config-*.cuh: every IQ2_XS CASE line gets one copy per trellis type ---------------------------------------
  file(GLOB _cfgs "${_cu}/mmq-config-*.cuh")
  foreach(_c ${_cfgs})
    get_filename_component(_cn "${_c}" NAME)
    _tq_read(_t "${_c}")
    string(REPLACE ";" "<SEMI>" _t "${_t}")   # the CASE lines hold semicolons; a CMake list would split them
    string(REGEX MATCHALL "[^\n]*CASE\\(GGML_TYPE_IQ2_XS,[^\n]*\n" _lines "${_t}")
    list(REMOVE_DUPLICATES _lines)
    foreach(_ln IN LISTS _lines)
      set(_add "")
      foreach(_ty TQP5 TQP6 TQP7)
        string(REPLACE "GGML_TYPE_IQ2_XS," "GGML_TYPE_${_ty}," _x "${_ln}")
        string(APPEND _add "${_x}")
      endforeach()
      _tq_edit(_t AFTER "${_ln}" "${_add}")
    endforeach()
    string(REPLACE "<SEMI>" ";" _t "${_t}")
    _tq_write("${OUT}/${_cn}" "${_t}")
  endforeach()

  # ---- template instances: ggml's copied (their "../mmq.cuh" then the copy above), the trellis types' written --------
  file(GLOB _insts "${_cu}/template-instances/mmq-instance-*.cu")
  foreach(_f IN LISTS _insts)
    get_filename_component(_n "${_f}" NAME)
    configure_file("${_f}" "${OUT}/template-instances/${_n}" COPYONLY)
  endforeach()
  foreach(_ty tqp5 tqp6 tqp7)
    string(TOUPPER "${_ty}" _TY)
    _tq_write("${OUT}/template-instances/mmq-instance-${_ty}.cu"
         "// the trellis overlay (cmake/lamina_ggml_tq_overlay.cmake)\n\n#include \"../mmq.cuh\"\n\nDECL_MMQ_CASE(GGML_TYPE_${_TY});\n")
  endforeach()

  if(_tq_fail)
    message(STATUS "ggml-cuda overlay off (trellis prompts through FP16, ggml's MMQ instances as they come): ${_tq_fail}")
    return()
  endif()
  set(LAMINA_TQ_OVERLAY_OK ON PARENT_SCOPE)
endfunction()
