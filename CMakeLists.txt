cmake_minimum_required(VERSION 3.25)
project(seven_wonders_duel LANGUAGES CXX)

enable_testing()
include(cpp/cmake/OpenSpiel.cmake)
seven_wonders_duel_add_openspiel()

target_sources(games PRIVATE cpp/game/seven_wonders_duel.cc)
