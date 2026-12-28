cmake_minimum_required(VERSION 3.25)
project(seven_wonders_duel LANGUAGES C CXX)

option(SEVEN_WONDERS_DUEL_BUILD_EVALUATION_RUNNER "Build the LibTorch evaluation runner" OFF)
option(SEVEN_WONDERS_DUEL_BUILD_LOCAL_V2 "Build the local table's CPU-only V2 engine module" OFF)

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
    cpp/bots/duel_belief.cc
    cpp/game/duel_rules.cc
    cpp/game/seven_wonders_duel.cc
    cpp/generated/action_registry.cc
    cpp/generated/material_data.cc
    cpp/testing/duel_subgame.cc
    cpp/testing/duel_subgame_fixtures.cc
)
target_include_directories(games PRIVATE "${CMAKE_SOURCE_DIR}")

target_sources(
  pyspiel
  PRIVATE
    cpp/ai/duel_ladder.cc
    cpp/ai/ladder_viewer.cc
    cpp/ai/ladder_search.cc
    cpp/ai/political_reply.cc
    cpp/ai/ladder_search_batch.cc
    cpp/bots/duel_bot_registration.cc
    cpp/bots/duel_bots.cc
    cpp/bots/duel_heuristic.cc
    cpp/bots/duel_strategist.cc
)
target_include_directories(pyspiel PRIVATE "${CMAKE_SOURCE_DIR}")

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

function(add_duel_test target source)
  add_executable(
    "${target}"
    "${source}"
    cpp/bots/duel_belief.cc
    cpp/game/duel_rules.cc
    cpp/game/seven_wonders_duel.cc
    cpp/generated/action_registry.cc
    cpp/generated/material_data.cc
  )
  target_include_directories(
    "${target}"
    PRIVATE
      "${CMAKE_SOURCE_DIR}"
      "${CMAKE_BINARY_DIR}/open_spiel-overlay"
      "${CMAKE_BINARY_DIR}/open_spiel-overlay/open_spiel/json/include"
  )
  target_compile_definitions(
    "${target}"
    PRIVATE DUEL_ENABLE_INVARIANT_CHECKS=1
  )
  target_link_libraries(
    "${target}"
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
  add_test(NAME "${target}" COMMAND "${target}")
endfunction()

add_duel_test(duel_state_test cpp/tests/duel_state_test.cc)
add_duel_test(duel_chance_test cpp/tests/duel_chance_test.cc)
add_duel_test(
  duel_evaluation_protocol_test
  cpp/tests/duel_evaluation_protocol_test.cc
)
target_sources(
  duel_evaluation_protocol_test
  PRIVATE
    cpp/bots/duel_bots.cc
    cpp/bots/duel_heuristic.cc
    cpp/bots/duel_strategist.cc
)
add_duel_test(duel_belief_test cpp/tests/duel_belief_test.cc)
target_sources(
  duel_belief_test
  PRIVATE
    cpp/testing/duel_subgame.cc
    cpp/testing/duel_subgame_fixtures.cc
)
add_duel_test(duel_ladder_search_test cpp/tests/ladder_search_test.cc)
target_sources(
  duel_ladder_search_test
  PRIVATE
    cpp/ai/ladder_search.cc
    cpp/ai/political_reply.cc
    cpp/bots/duel_bots.cc
    cpp/bots/duel_heuristic.cc
    cpp/bots/duel_strategist.cc
    cpp/testing/duel_subgame.cc
    cpp/testing/duel_subgame_fixtures.cc
)
add_duel_test(duel_bot_test cpp/tests/duel_bot_test.cc)
target_sources(
  duel_bot_test
  PRIVATE
    cpp/bots/duel_bots.cc
    cpp/bots/duel_heuristic.cc
    cpp/bots/duel_strategist.cc
    cpp/testing/duel_subgame.cc
    cpp/testing/duel_subgame_fixtures.cc
)
target_compile_definitions(duel_bot_test PRIVATE DUEL_ISMCTS_TESTING=1)
add_duel_test(duel_trajectory_test cpp/tests/duel_trajectory_test.cc)
target_sources(duel_trajectory_test PRIVATE $<TARGET_OBJECTS:tests>)
add_duel_test(duel_payment_test cpp/tests/duel_payment_test.cc)
add_duel_test(
  duel_buildings_progress_test
  cpp/tests/duel_buildings_progress_test.cc
)
add_duel_test(duel_base_game_test cpp/tests/duel_base_game_test.cc)
add_duel_test(duel_wonders_01_08_test cpp/tests/duel_wonders_01_08_test.cc)
add_duel_test(duel_wonders_09_12_test cpp/tests/duel_wonders_09_12_test.cc)
add_duel_test(duel_wonders_13_16_test cpp/tests/duel_wonders_13_16_test.cc)
add_duel_test(
  duel_wonder_contracts_01_08_test
  cpp/tests/duel_wonder_contracts_01_08_test.cc
)
add_duel_test(duel_pantheon_flow_test cpp/tests/duel_pantheon_flow_test.cc)
add_duel_test(duel_divinities_01_08_test cpp/tests/duel_divinities_01_08_test.cc)
add_duel_test(duel_divinities_09_16_test cpp/tests/duel_divinities_09_16_test.cc)
add_duel_test(duel_agora_flow_test cpp/tests/duel_agora_flow_test.cc)
add_duel_test(
  duel_conspiracies_01_08_test
  cpp/tests/duel_conspiracies_01_08_test.cc
)
add_duel_test(
  duel_conspiracies_09_16_test
  cpp/tests/duel_conspiracies_09_16_test.cc
)
add_duel_test(duel_decrees_test cpp/tests/duel_decrees_test.cc)
add_duel_test(duel_subgame_test cpp/tests/duel_subgame_test.cc)
target_sources(
  duel_subgame_test
  PRIVATE
    cpp/testing/duel_subgame.cc
    cpp/testing/duel_subgame_fixtures.cc
)
add_duel_test(
  duel_subgame_factory_test
  cpp/tests/duel_subgame_factory_test.cc
)
target_sources(
  duel_subgame_factory_test
  PRIVATE
    cpp/testing/duel_subgame.cc
    cpp/testing/duel_subgame_fixtures.cc
)

function(configure_open_spiel_algorithm_test target)
  target_include_directories(
    "${target}"
    PRIVATE
      "${CMAKE_BINARY_DIR}/open_spiel-overlay"
      "${CMAKE_BINARY_DIR}/open_spiel-overlay/open_spiel/json/include"
  )
  target_link_libraries(
    "${target}"
    PRIVATE
      algorithms
      bots
      bridge_double_dummy_solver
      evaluation
      game_transforms
      games
      open_spiel_core
      utils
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
  add_test(NAME "${target}" COMMAND "${target}")
endfunction()

add_executable(duel_mccfr_kuhn_test cpp/tests/duel_mccfr_kuhn_test.cc)
configure_open_spiel_algorithm_test(duel_mccfr_kuhn_test)

add_executable(
  duel_mccfr_subgame_test
  cpp/tests/duel_mccfr_subgame_test.cc
)
target_include_directories(duel_mccfr_subgame_test PRIVATE "${CMAKE_SOURCE_DIR}")
configure_open_spiel_algorithm_test(duel_mccfr_subgame_test)
set_tests_properties(
  duel_mccfr_subgame_test
  PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

find_package(Threads REQUIRED)
target_link_libraries(duel_mccfr_subgame_test PRIVATE Threads::Threads)

add_executable(
  duel_sampled_belief_subgame_test
  cpp/tests/duel_sampled_belief_subgame_test.cc
  cpp/ai/sampled_belief_subgame.cc
)
target_include_directories(
  duel_sampled_belief_subgame_test
  PRIVATE "${CMAKE_SOURCE_DIR}"
)
configure_open_spiel_algorithm_test(duel_sampled_belief_subgame_test)

if(SEVEN_WONDERS_DUEL_BUILD_EVALUATION_RUNNER)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  execute_process(
    COMMAND
      "${Python3_EXECUTABLE}"
      -c
      "import torch; print(torch.utils.cmake_prefix_path)"
    RESULT_VARIABLE torch_prefix_result
    OUTPUT_VARIABLE torch_prefix
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  if(NOT torch_prefix_result EQUAL 0)
    message(FATAL_ERROR "Cannot query the pinned PyTorch CMake prefix")
  endif()
  list(PREPEND CMAKE_PREFIX_PATH "${torch_prefix}")
  find_package(Torch REQUIRED CONFIG)
  add_executable(
    duel_evaluation_runner
    cpp/ai/frozen_policy_bundle.cc
    cpp/ai/unix_neural_inference_route.cc
    cpp/evaluation/duel_evaluation_runner.cc
    cpp/bots/duel_belief.cc
    cpp/bots/duel_bots.cc
    cpp/bots/duel_heuristic.cc
    cpp/bots/duel_strategist.cc
    cpp/game/duel_rules.cc
    cpp/game/seven_wonders_duel.cc
    cpp/generated/action_registry.cc
    cpp/generated/material_data.cc
    cpp/testing/duel_subgame.cc
    cpp/testing/duel_subgame_fixtures.cc
  )
  target_include_directories(
    duel_evaluation_runner
    PRIVATE
      "${CMAKE_SOURCE_DIR}"
      "${CMAKE_BINARY_DIR}/open_spiel-overlay"
      "${CMAKE_BINARY_DIR}/open_spiel-overlay/open_spiel/json/include"
  )
  separate_arguments(torch_cxx_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
  target_compile_options(duel_evaluation_runner PRIVATE ${torch_cxx_flags})
  target_link_libraries(
    duel_evaluation_runner
    PRIVATE
      ${TORCH_LIBRARIES}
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
  add_test(
    NAME duel_evaluation_runner_contract_test
    COMMAND
      "${Python3_EXECUTABLE}"
      "${CMAKE_SOURCE_DIR}/tools/ai/check_runner_policy_contracts.py"
      "$<TARGET_FILE:duel_evaluation_runner>"
  )
  add_test(
    NAME duel_frozen_policy_bundle_contract_test
    COMMAND
      "${Python3_EXECUTABLE}"
      "${CMAKE_SOURCE_DIR}/tools/ai/check_frozen_policy_bundle.py"
      "$<TARGET_FILE:duel_evaluation_runner>"
  )
endif()

add_executable(
  duel_benchmark
  cpp/benchmarks/duel_benchmark.cc
  cpp/bots/duel_belief.cc
  cpp/bots/duel_bots.cc
  cpp/bots/duel_heuristic.cc
  cpp/bots/duel_strategist.cc
  cpp/game/duel_rules.cc
  cpp/game/seven_wonders_duel.cc
  cpp/generated/action_registry.cc
  cpp/generated/material_data.cc
)
target_include_directories(
  duel_benchmark
  PRIVATE
    "${CMAKE_SOURCE_DIR}"
    "${CMAKE_BINARY_DIR}/open_spiel-overlay"
    "${CMAKE_BINARY_DIR}/open_spiel-overlay/open_spiel/json/include"
)
target_link_libraries(
  duel_benchmark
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
    Threads::Threads
)
add_test(
  NAME duel_benchmark_samples_test
  COMMAND duel_benchmark --check-samples
)
string(
  CONCAT duel_benchmark_samples_pattern
  "^sample_categories baseline=119 complex_payment=1 w06=1 w13=1 "
  "w16=1 senate_influence=1 immediate_victory=1 total=125[\r\n]*$"
)
set_tests_properties(
  duel_benchmark_samples_test
  PROPERTIES PASS_REGULAR_EXPRESSION
    "${duel_benchmark_samples_pattern}"
)
add_test(
  NAME duel_benchmark_missing_profile_test
  COMMAND duel_benchmark --ismcts-profile
)
add_test(
  NAME duel_benchmark_unknown_profile_test
  COMMAND duel_benchmark --ismcts-profile unknown
)
add_test(
  NAME duel_benchmark_uppercase_profile_test
  COMMAND duel_benchmark --ismcts-profile L0
)
set_tests_properties(
  duel_benchmark_missing_profile_test
  duel_benchmark_unknown_profile_test
  duel_benchmark_uppercase_profile_test
  PROPERTIES WILL_FAIL TRUE
)

if(SEVEN_WONDERS_DUEL_BUILD_LOCAL_V2)
  find_package(Threads REQUIRED)
  add_subdirectory(local/v2)
endif()
