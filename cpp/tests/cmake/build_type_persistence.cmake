set(
  configure_command
  "${CMAKE_COMMAND}"
  -S "${SOURCE_DIR}"
  -B "${TEST_BINARY_DIR}"
  "-DCMAKE_C_COMPILER=${C_COMPILER}"
  "-DCMAKE_CXX_COMPILER=${CXX_COMPILER}"
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON
  "-DFETCHCONTENT_SOURCE_DIR_OPEN_SPIEL=${OPEN_SPIEL_SOURCE_DIR}"
  "-DFETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_ABSEIL=${ABSEIL_SOURCE_DIR}"
  "-DFETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_JSON=${JSON_SOURCE_DIR}"
  "-DFETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_PYBIND11=${PYBIND11_SOURCE_DIR}"
  "-DFETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_PYBIND11_JSON=${PYBIND11_JSON_SOURCE_DIR}"
  "-DFETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_PYBIND11_ABSEIL=${PYBIND11_ABSEIL_SOURCE_DIR}"
  "-DFETCHCONTENT_SOURCE_DIR_OPEN_SPIEL_DDS=${DDS_SOURCE_DIR}"
)

file(REMOVE_RECURSE "${TEST_BINARY_DIR}")
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env BUILD_TYPE=Release -- ${configure_command}
  RESULT_VARIABLE first_result
  OUTPUT_VARIABLE first_output
  ERROR_VARIABLE first_error
)
if(NOT first_result EQUAL 0)
  message(FATAL_ERROR "Initial Release configure failed:\n${first_output}\n${first_error}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env --unset=BUILD_TYPE -- ${configure_command}
  RESULT_VARIABLE second_result
  OUTPUT_VARIABLE second_output
  ERROR_VARIABLE second_error
)
if(NOT second_result EQUAL 0)
  message(FATAL_ERROR "Release reconfigure failed:\n${second_output}\n${second_error}")
endif()

file(
  STRINGS "${TEST_BINARY_DIR}/CMakeCache.txt" persisted_build_type
  REGEX "^BUILD_TYPE:STRING="
)
if(NOT persisted_build_type STREQUAL "BUILD_TYPE:STRING=Release")
  message(FATAL_ERROR "Expected persisted Release, got ${persisted_build_type}")
endif()

set(cmake_build_type_dir "${TEST_BINARY_DIR}-cmake-build-type")
file(REMOVE_RECURSE "${cmake_build_type_dir}")
execute_process(
  COMMAND
    "${CMAKE_COMMAND}" -E env --unset=BUILD_TYPE -- ${configure_command}
    "-B${cmake_build_type_dir}"
    -DCMAKE_BUILD_TYPE=Release
  RESULT_VARIABLE cmake_build_type_result
  OUTPUT_VARIABLE cmake_build_type_output
  ERROR_VARIABLE cmake_build_type_error
)
if(NOT cmake_build_type_result EQUAL 0)
  message(
    FATAL_ERROR
    "CMAKE_BUILD_TYPE Release configure failed:\n${cmake_build_type_output}\n${cmake_build_type_error}"
  )
endif()

file(
  STRINGS "${cmake_build_type_dir}/CMakeCache.txt" cmake_open_spiel_build_type
  REGEX "^BUILD_TYPE:STRING="
)
if(NOT cmake_open_spiel_build_type STREQUAL "BUILD_TYPE:STRING=Release")
  message(
    FATAL_ERROR
    "Expected CMAKE_BUILD_TYPE to select OpenSpiel Release, got ${cmake_open_spiel_build_type}"
  )
endif()
