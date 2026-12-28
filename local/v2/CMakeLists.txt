# CPU-only engine module of the local table's V2 u81 opponents. It compiles the
# unchanged rules and search sources into its own Python extension.
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
add_library(
  duel_v2_engine MODULE
  native/module.cc
  native/frozen/depth.cc
  native/frozen/direct.cc
  native/frozen/fast_search.cc
  native/frozen/guard.cc
  native/frozen/halving.cc
  native/frozen/structured.cc
  "${CMAKE_SOURCE_DIR}/cpp/ai/ladder_search.cc"
  "${CMAKE_SOURCE_DIR}/cpp/ai/political_reply.cc"
  "${CMAKE_SOURCE_DIR}/cpp/bots/duel_belief.cc"
  "${CMAKE_SOURCE_DIR}/cpp/bots/duel_bots.cc"
  "${CMAKE_SOURCE_DIR}/cpp/bots/duel_heuristic.cc"
  "${CMAKE_SOURCE_DIR}/cpp/bots/duel_strategist.cc"
  "${CMAKE_SOURCE_DIR}/cpp/game/duel_rules.cc"
  "${CMAKE_SOURCE_DIR}/cpp/game/seven_wonders_duel.cc"
  "${CMAKE_SOURCE_DIR}/cpp/generated/action_registry.cc"
  "${CMAKE_SOURCE_DIR}/cpp/generated/material_data.cc"
  "${CMAKE_SOURCE_DIR}/cpp/testing/duel_subgame.cc"
  "${CMAKE_SOURCE_DIR}/cpp/testing/duel_subgame_fixtures.cc"
)
# As in the sealed Phase 3b-3 build: these files write out the two fused
# operations they need with std::fma, and every other one must stay unfused.
set_source_files_properties(
  native/frozen/fast_search.cc
  native/frozen/halving.cc
  PROPERTIES COMPILE_OPTIONS -ffp-contract=off
)
set_target_properties(
  duel_v2_engine
  PROPERTIES PREFIX "" SUFFIX ".so" POSITION_INDEPENDENT_CODE ON
             CXX_VISIBILITY_PRESET hidden
)
target_include_directories(
  duel_v2_engine
  PRIVATE
    native/frozen
    "${CMAKE_SOURCE_DIR}"
    "${CMAKE_BINARY_DIR}/open_spiel-overlay"
    "${CMAKE_BINARY_DIR}/open_spiel-overlay/open_spiel/json/include"
    "${CMAKE_BINARY_DIR}/open_spiel-overlay/pybind11/include"
)
target_link_libraries(
  duel_v2_engine
  PRIVATE
    Python3::Module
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
    Threads::Threads
)
