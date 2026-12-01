# Build the same METIS/GKlib sources for the Arm processor inside the NPU.
# The kernel is embedded in libdgl, so the device needs no installed plugin.
set(_metis_root "${CMAKE_CURRENT_SOURCE_DIR}/third_party/METIS")
set(_gklib_root "${CMAKE_CURRENT_SOURCE_DIR}/third_party/GKlib")
set(_device_root "${CMAKE_CURRENT_SOURCE_DIR}/src/array/ascend/metis")
find_program(DGL_AICPU_CC NAMES aarch64-target-linux-gnu-gcc
             HINTS "${ASCEND_PATH}/tools/hcc/bin")
if(NOT DGL_AICPU_CC AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  set(DGL_AICPU_CC "${CMAKE_C_COMPILER}")
endif()
# Probe all ACL APIs used by the launcher against the selected SDK and
# runtime library. This is a compile/link check and works when cross-building.
function(_dgl_check_metis_acl)
  include(CheckCXXSourceCompiles)
  include(CMakePushCheckState)
  cmake_push_check_state(RESET)
  set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
  set(CMAKE_REQUIRED_INCLUDES "${ASCEND_PATH}/include")
  if(ASCENDCL_LIB)
    set(CMAKE_REQUIRED_LIBRARIES "${ASCENDCL_LIB}")
  else()
    set(CMAKE_REQUIRED_LIBRARIES ascendcl)
    list(APPEND CMAKE_REQUIRED_LINK_OPTIONS "-L${ASCEND_PATH}/lib64")
  endif()
  list(APPEND CMAKE_REQUIRED_LINK_OPTIONS "-Wl,-rpath-link,${ASCEND_PATH}/lib64")
  # CANN may change when a user reconfigures an existing build tree.
  unset(DGL_METIS_HAS_ACL_APIS CACHE)
  check_cxx_source_compiles([=[
    #include <acl/acl.h>
    int main(void) {
      aclrtBinaryLoadOption option{};
      option.type = ACL_RT_BINARY_LOAD_OPT_CPU_KERNEL_MODE;
      option.value.cpuKernelMode = 2;
      aclrtBinaryLoadOptions options = {&option, 1};
      aclrtBinHandle image = 0;
      aclrtFuncHandle kernel = 0;
      aclrtArgsHandle args = 0;
      aclrtParamHandle value = 0;
      char data = 0;
      aclrtBinaryLoadFromData(&data, 1, &options, &image);
      aclrtRegisterCpuFunc(image, "dgl", "dgl", &kernel);
      aclrtKernelArgsInit(kernel, &args);
      aclrtKernelArgsAppend(args, &data, 1, &value);
      aclrtKernelArgsFinalize(args);
      aclrtLaunchKernelWithConfig(kernel, 1, 0, 0, args, 0);
      return aclrtBinaryUnLoad(image);
    }
  ]=] DGL_METIS_HAS_ACL_APIS)
  cmake_pop_check_state()
endfunction()

set(_metis_unavailable "")
if(NOT DGL_AICPU_CC OR NOT EXISTS "${DGL_AICPU_CC}")
  set(_metis_unavailable "No Arm AI CPU compiler was found (CANN HCC or a native Arm compiler is required).")
elseif(NOT EXISTS "${_metis_root}/libmetis/kmetis.c" OR NOT EXISTS "${_gklib_root}/csr.c")
  set(_metis_unavailable "The bundled METIS and GKlib device sources are required.")
else()
  _dgl_check_metis_acl()
  if(NOT DGL_METIS_HAS_ACL_APIS)
    set(_metis_unavailable "The selected CANN SDK and runtime lack the custom AI CPU binary loading and launch APIs.")
  endif()
endif()
if(_metis_unavailable)
  message(STATUS "NPU METIS disabled: ${_metis_unavailable}")
  set_source_files_properties(src/array/ascend/metis.cc PROPERTIES
      COMPILE_DEFINITIONS "DGL_ASCEND_METIS_UNAVAILABLE=\"${_metis_unavailable}\"")
  return()
endif()
message(STATUS "NPU METIS enabled with ${DGL_AICPU_CC}")
file(GLOB _metis_sources "${_metis_root}/libmetis/*.c" "${_gklib_root}/*.c")
file(GLOB _metis_headers "${_metis_root}/libmetis/*.h" "${_gklib_root}/*.h" "${_metis_root}/include/*.h")
set(_metis_image "${CMAKE_CURRENT_BINARY_DIR}/dgl_metis_aicpu.so")
add_custom_command(
  OUTPUT "${_metis_image}"
  COMMAND "${DGL_AICPU_CC}" -std=gnu99 -O2 -fPIC -shared -march=armv8-a
          -fvisibility=hidden -ffunction-sections -fdata-sections -Wl,--gc-sections
          -fno-strict-aliasing -DNDEBUG -DNDEBUG2 -DLINUX
          -DIDXTYPEWIDTH=64 -DREALTYPEWIDTH=32 -D_FILE_OFFSET_BITS=64
          "-I${_metis_root}/include" "-I${_metis_root}/libmetis" "-I${_gklib_root}"
          "${_device_root}/device.c" ${_metis_sources} -lm -o "${_metis_image}"
  DEPENDS "${_device_root}/device.c" "${_device_root}/device.h" "${_device_root}/build.cmake"
          ${_metis_sources} ${_metis_headers}
  COMMENT "Building the Ascend AI CPU METIS partitioner"
  VERBATIM)
set_source_files_properties(src/array/ascend/metis.cc PROPERTIES
    OBJECT_DEPENDS "${_metis_image}"
    COMPILE_DEFINITIONS "DGL_ASCEND_METIS_IMAGE=\"${_metis_image}\"")
