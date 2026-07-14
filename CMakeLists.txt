cmake_minimum_required(VERSION 3.25)
project(seven_wonders_duel LANGUAGES CXX)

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
