cmake_minimum_required(VERSION 3.25)
project(seven_wonders_duel LANGUAGES C CXX)

if(
  NOT CMAKE_C_COMPILER_ID STREQUAL "Clang"
  OR CMAKE_C_COMPILER_VERSION VERSION_LESS 17
  OR NOT CMAKE_C_COMPILER_VERSION VERSION_LESS 18
  OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
  OR CMAKE_CXX_COMPILER_VERSION VERSION_LESS 17
  OR NOT CMAKE_CXX_COMPILER_VERSION VERSION_LESS 18
)
  message(FATAL_ERROR "7 Wonders Duel requires Clang 17 for C and C++")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

enable_testing()
include(cpp/cmake/OpenSpiel.cmake)
seven_wonders_duel_add_openspiel()

target_sources(
  games
  PRIVATE
    cpp/game/seven_wonders_duel.cc
    cpp/generated/action_registry.cc
    cpp/generated/material_data.cc
)
target_include_directories(games PRIVATE "${CMAKE_SOURCE_DIR}")

add_executable(
  seven_wonders_duel_generated_test
  cpp/tests/generated_registry_test.cc
  cpp/generated/action_registry.cc
  cpp/generated/material_data.cc
)
target_include_directories(
  seven_wonders_duel_generated_test
  PRIVATE "${CMAKE_SOURCE_DIR}"
)
add_test(
  NAME seven_wonders_duel_generated_test
  COMMAND seven_wonders_duel_generated_test
)

add_executable(
  duel_state_test
  cpp/tests/duel_state_test.cc
  cpp/game/seven_wonders_duel.cc
  cpp/generated/action_registry.cc
  cpp/generated/material_data.cc
)
target_include_directories(
  duel_state_test
  PRIVATE
    "${CMAKE_SOURCE_DIR}"
    "${CMAKE_BINARY_DIR}/open_spiel-overlay"
    "${CMAKE_BINARY_DIR}/open_spiel-overlay/open_spiel/json/include"
)
target_link_libraries(
  duel_state_test
  PRIVATE
    open_spiel_core
    absl::algorithm
    absl::flags
    absl::flags_parse
    absl::flat_hash_map
    absl::optional
    absl::random_random
    absl::str_format
    absl::strings
    absl::time
)
add_test(NAME duel_state_test COMMAND duel_state_test)
