# SPDX-License-Identifier: BSL-1.0
# Negamix engine extension: new game rules (LP13) built against the pinned core headers in ../cpp (never modified).
# The core (ImplicitGame, Procedural, Materialized, PDCFR+, best responses, brute force) is used as is; the extension
# adds rules (include/negamix_ext) and its own Python module `negamix_ext_cpp` (python/ext_module.cpp).
cmake_minimum_required(VERSION 3.25)
project(negamix_ext VERSION 0.1.0 DESCRIPTION "Negamix engine extension: additional game rules" LANGUAGES CXX)

set(NEGAMIX_CORE ${CMAKE_CURRENT_SOURCE_DIR}/../cpp)
add_library(negamix_ext INTERFACE)
target_compile_features(negamix_ext INTERFACE cxx_std_23)
target_include_directories(negamix_ext INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include ${NEGAMIX_CORE}/include)
target_compile_options(negamix_ext INTERFACE -ffp-contract=off -fno-fast-math)

enable_testing()
add_executable(test_ext_games tests/test_ext_games.cpp)
target_link_libraries(test_ext_games PRIVATE negamix_ext)
target_compile_options(test_ext_games PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion)
add_test(NAME test_ext_games COMMAND test_ext_games)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
if(NOT pybind11_DIR)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
                  OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(negamix_ext_cpp python/ext_module.cpp)
target_link_libraries(negamix_ext_cpp PRIVATE negamix_ext)
