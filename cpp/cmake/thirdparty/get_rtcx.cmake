# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

# librtcx: NVRTC compilation, caching and header embedding, as in cuDF. It fetches xxHash, zstd and
# NVTX itself.
function(find_and_configure_rtcx)
  # A shared libwholegraph absorbs librtcx. A static one needs it installed and found by consumers.
  set(_rtcx_export_args)
  if(NOT BUILD_SHARED_LIBS)
    set(RTCX_INSTALL ON)
    set(_rtcx_export_args BUILD_EXPORT_SET wholegraph-exports INSTALL_EXPORT_SET wholegraph-exports)
  endif()

  include(${rapids-cmake-dir}/cpm/rtcx.cmake)
  rapids_cpm_rtcx()

  # A librtcx built from source does not include its embedding functions automatically.
  if(rtcx_ADDED OR DEFINED CPM_rtcx_SOURCE)
    include("${rtcx_SOURCE_DIR}/cmake/modules/embed.cmake")
  endif()
endfunction()

find_and_configure_rtcx()
