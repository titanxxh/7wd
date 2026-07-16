include(FetchContent)

FetchContent_Declare(
  open_spiel
  URL https://codeload.github.com/google-deepmind/open_spiel/tar.gz/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f
  URL_HASH SHA256=7abee3bbf59ec61f2a2291088244ba9ebe0e4d71c0eb6c9feef10ef696dc7d48
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_Declare(
  open_spiel_abseil
  URL https://codeload.github.com/abseil/abseil-cpp/tar.gz/d38452e1ee03523a208362186fd42248ff2609f6
  URL_HASH SHA256=d1abe9da2003e6cbbd7619b0ced3e52047422f4f4ac6c66a9bef5d2e99fea837
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_Declare(
  open_spiel_json
  URL https://codeload.github.com/nlohmann/json/tar.gz/9cca280a4d0ccf0c08f47a99aa71d1b0e52f8d03
  URL_HASH SHA256=0dbc5e40a01ff142e7e68c03e85247a4dcede2f592d12d3677dee3664d17975a
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_Declare(
  open_spiel_pybind11
  URL https://codeload.github.com/pybind/pybind11/tar.gz/f5fbe867d2d26e4a0a9177a51f6e568868ad3dc8
  URL_HASH SHA256=2b57710b0c1f64eef81825042754cf517839d9a546addd7e5eb1c342f57cf308
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_Declare(
  open_spiel_pybind11_json
  URL https://codeload.github.com/pybind/pybind11_json/tar.gz/d0bf434be9d287d73a963ff28745542daf02c08f
  URL_HASH SHA256=6c1b5973e9afd788ea3d9f59e142cdf022e8331a482c192bc4d23a406bfdbb77
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_Declare(
  open_spiel_pybind11_abseil
  URL https://codeload.github.com/pybind/pybind11_abseil/tar.gz/73992b54e7d40dfada5e5cd998cad60917f0b3d1
  URL_HASH SHA256=b909980db9e7d86bc0826dce84f208fa93c1cbb85c95d4ae07aca44613758801
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_Declare(
  open_spiel_dds
  URL https://codeload.github.com/jblespiau/dds/tar.gz/091ea94358a4016d4fb6069dea5c452cdc98d0bd
  URL_HASH SHA256=059f5a0a5f782c39a5d6ff82e956df3e89b8ebd0d8e81a9ac77ad1482bc09d61
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)

macro(_seven_wonders_duel_populate name)
  FetchContent_GetProperties(${name})
  if(NOT ${name}_POPULATED)
    FetchContent_Populate(${name})
  endif()
endmacro()

function(_seven_wonders_duel_link source destination)
  file(CREATE_LINK "${source}" "${destination}" SYMBOLIC RESULT result)
  if(NOT result STREQUAL "0")
    message(FATAL_ERROR "Cannot link ${source} to ${destination}: ${result}")
  endif()
endfunction()

function(_seven_wonders_duel_overlay_directory source destination)
  file(MAKE_DIRECTORY "${destination}")
  file(GLOB entries LIST_DIRECTORIES TRUE "${source}/*")
  foreach(entry IN LISTS entries)
    get_filename_component(name "${entry}" NAME)
    if(name IN_LIST ARGN)
      continue()
    endif()
    _seven_wonders_duel_link("${entry}" "${destination}/${name}")
  endforeach()
endfunction()

function(seven_wonders_duel_add_openspiel)
  _seven_wonders_duel_populate(open_spiel)
  _seven_wonders_duel_populate(open_spiel_abseil)
  _seven_wonders_duel_populate(open_spiel_json)
  _seven_wonders_duel_populate(open_spiel_pybind11)
  _seven_wonders_duel_populate(open_spiel_pybind11_json)
  _seven_wonders_duel_populate(open_spiel_pybind11_abseil)
  _seven_wonders_duel_populate(open_spiel_dds)

  if(NOT EXISTS "${open_spiel_SOURCE_DIR}/open_spiel/CMakeLists.txt")
    message(FATAL_ERROR "OpenSpiel source must contain open_spiel/CMakeLists.txt")
  endif()

  set(overlay "${CMAKE_BINARY_DIR}/open_spiel-overlay")
  file(REMOVE_RECURSE "${overlay}")
  _seven_wonders_duel_overlay_directory(
    "${open_spiel_SOURCE_DIR}/open_spiel"
    "${overlay}/open_spiel"
    abseil-cpp json pybind11_abseil pybind11_json games
  )
  _seven_wonders_duel_overlay_directory(
    "${open_spiel_SOURCE_DIR}/open_spiel/games"
    "${overlay}/open_spiel/games"
    bridge
  )
  _seven_wonders_duel_overlay_directory(
    "${open_spiel_SOURCE_DIR}/open_spiel/games/bridge"
    "${overlay}/open_spiel/games/bridge"
    double_dummy_solver
  )
  _seven_wonders_duel_link(
    "${open_spiel_abseil_SOURCE_DIR}"
    "${overlay}/open_spiel/abseil-cpp"
  )
  _seven_wonders_duel_link(
    "${open_spiel_json_SOURCE_DIR}"
    "${overlay}/open_spiel/json"
  )
  _seven_wonders_duel_link(
    "${open_spiel_pybind11_json_SOURCE_DIR}"
    "${overlay}/open_spiel/pybind11_json"
  )
  _seven_wonders_duel_link(
    "${open_spiel_pybind11_abseil_SOURCE_DIR}"
    "${overlay}/open_spiel/pybind11_abseil"
  )
  _seven_wonders_duel_link(
    "${open_spiel_dds_SOURCE_DIR}"
    "${overlay}/open_spiel/games/bridge/double_dummy_solver"
  )
  _seven_wonders_duel_link(
    "${open_spiel_pybind11_SOURCE_DIR}"
    "${overlay}/pybind11"
  )

  set(ENV{DEFAULT_OPTIONAL_DEPENDENCY} OFF)
  set(ENV{OPEN_SPIEL_BUILD_WITH_PYTHON} ON)
  set(ENV{OPEN_SPIEL_ENABLE_JAX} OFF)
  set(ENV{OPEN_SPIEL_ENABLE_PYTORCH} OFF)
  set(ENV{OPEN_SPIEL_ENABLE_PYTHON_MISC} OFF)
  if(DEFINED ENV{BUILD_TYPE} AND NOT "$ENV{BUILD_TYPE}" STREQUAL "")
    set(BUILD_TYPE "$ENV{BUILD_TYPE}" CACHE STRING "OpenSpiel build type" FORCE)
  elseif(CMAKE_BUILD_TYPE)
    set(
      BUILD_TYPE "${CMAKE_BUILD_TYPE}"
      CACHE STRING "OpenSpiel build type" FORCE
    )
    set(ENV{BUILD_TYPE} "${CMAKE_BUILD_TYPE}")
  elseif(BUILD_TYPE)
    set(ENV{BUILD_TYPE} "${BUILD_TYPE}")
  endif()
  set_property(
    GLOBAL PROPERTY
    SEVEN_WONDERS_DUEL_OPEN_SPIEL_TEST_ROOT "${overlay}/open_spiel"
  )
  function(add_test)
    get_property(
      open_spiel_test_root GLOBAL PROPERTY
      SEVEN_WONDERS_DUEL_OPEN_SPIEL_TEST_ROOT
    )
    string(FIND "${CMAKE_CURRENT_SOURCE_DIR}" "${open_spiel_test_root}" prefix)
    if(prefix EQUAL 0)
      _add_test(${ARGV})
      if(ARGV0 STREQUAL "NAME")
        set(test_name "${ARGV1}")
      else()
        set(test_name "${ARGV0}")
      endif()
      set_property(TEST "${test_name}" PROPERTY DISABLED TRUE)
      return()
    endif()
    _add_test(${ARGV})
  endfunction()
  add_subdirectory("${overlay}/open_spiel" "${CMAKE_BINARY_DIR}/open_spiel-build")

  add_test(
    NAME cmake_build_type_persistence
    COMMAND
      "${CMAKE_COMMAND}"
      "-DSOURCE_DIR=${CMAKE_SOURCE_DIR}"
      "-DTEST_BINARY_DIR=${CMAKE_BINARY_DIR}/build-type-persistence-test"
      "-DOPEN_SPIEL_SOURCE_DIR=${open_spiel_SOURCE_DIR}"
      "-DC_COMPILER=${CMAKE_C_COMPILER}"
      "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DABSEIL_SOURCE_DIR=${open_spiel_abseil_SOURCE_DIR}"
      "-DJSON_SOURCE_DIR=${open_spiel_json_SOURCE_DIR}"
      "-DPYBIND11_SOURCE_DIR=${open_spiel_pybind11_SOURCE_DIR}"
      "-DPYBIND11_JSON_SOURCE_DIR=${open_spiel_pybind11_json_SOURCE_DIR}"
      "-DPYBIND11_ABSEIL_SOURCE_DIR=${open_spiel_pybind11_abseil_SOURCE_DIR}"
      "-DDDS_SOURCE_DIR=${open_spiel_dds_SOURCE_DIR}"
      -P "${CMAKE_SOURCE_DIR}/cpp/tests/cmake/build_type_persistence.cmake"
  )
endfunction()
