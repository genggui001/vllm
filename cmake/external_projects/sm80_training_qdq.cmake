# The fixed-scale attention kernels use the CUTLASS headers they were qualified
# against. Keep their include directory private to these three modules.
FetchContent_Declare(sm80_qdq_cutlass
  GIT_REPOSITORY https://github.com/NVIDIA/cutlass.git
  GIT_TAG dc4817921edda44a549197ff3a9dcf5df0636e7b
  SOURCE_SUBDIR unused_headers_only)
FetchContent_MakeAvailable(sm80_qdq_cutlass)
set(SM80_QDQ_DIR "${CMAKE_SOURCE_DIR}/csrc/attention/sm80_training_qdq")
function(sm80_training_qdq_target target)
  set(srcs)
  foreach(src IN LISTS ARGN)
    set(path "${SM80_QDQ_DIR}/${src}")
    list(APPEND srcs "${path}")
    if(src MATCHES "[.]cu$")
      set_gencode_flags_for_srcs(SRCS "${path}" CUDA_ARCHS "8.0")
    endif()
  endforeach()
  define_gpu_extension_target(${target}
    DESTINATION vllm_flash_attn
    LANGUAGE CUDA
    SOURCES ${srcs}
    COMPILE_FLAGS --expt-relaxed-constexpr --expt-extended-lambda
    USE_SABI 3 WITH_SOABI)
  target_include_directories(${target} BEFORE PRIVATE
    "${sm80_qdq_cutlass_SOURCE_DIR}/include"
    "${SM80_QDQ_DIR}/flash"
    "${CMAKE_SOURCE_DIR}/csrc")
  set_target_properties(${target} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
endfunction()
sm80_training_qdq_target(_vllm_sm80_fixed_value_sectors_writer_C
  writer/fixed_value_sectors_writer.cu)
sm80_training_qdq_target(_vllm_sm80_packed_prefill_r166_C
  prefill/ops.cpp prefill/paged/qdq_fwd.cu)
sm80_training_qdq_target(_vllm_sm80_packed_decode_r169_C
  decode/ops.cpp decode/paged/qdq_fwd.cu decode/fallback/qdq_fwd.cu)
