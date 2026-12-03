# SPDX-License-Identifier: BSL-1.0
# Negamix engine extension: new game rules (LP13) built against the pinned core headers in ../cpp (never modified).
# The core (ImplicitGame, Procedural, Materialized, PDCFR+, best responses, brute force) is used as is; the extension
# adds rules (include/negamix_ext) and its own Python module `negamix_ext_cpp` (python/ext_module.cpp).
cmake_minimum_required(VERSION 3.25)
# 0.2.0: native neural provider (include/negamix_ext/search/native_neural.hpp, python/native_neural_binding.hpp).
# Plans pin the extension by tree hash and binary provenance; this version string alone is never sufficient.
project(negamix_ext VERSION 0.2.0 DESCRIPTION "Negamix engine extension: additional game rules" LANGUAGES CXX)

set(NEGAMIX_CORE ${CMAKE_CURRENT_SOURCE_DIR}/../cpp)
add_library(negamix_ext INTERFACE)
target_compile_features(negamix_ext INTERFACE cxx_std_23)
target_include_directories(negamix_ext INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include ${NEGAMIX_CORE}/include)
target_compile_options(negamix_ext INTERFACE -ffp-contract=off -fno-fast-math)
target_compile_definitions(negamix_ext INTERFACE NEGAMIX_EXT_VERSION="${PROJECT_VERSION}")

enable_testing()
add_executable(test_ext_games tests/test_ext_games.cpp)
target_link_libraries(test_ext_games PRIVATE negamix_ext)
target_compile_options(test_ext_games PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion)
add_test(NAME test_ext_games COMMAND test_ext_games)
add_executable(test_streaming_memory tests/test_streaming_memory.cpp)
target_link_libraries(test_streaming_memory PRIVATE negamix_ext)
add_test(NAME test_streaming_memory COMMAND test_streaming_memory)
set_tests_properties(test_streaming_memory PROPERTIES TIMEOUT 300)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
if(NOT pybind11_DIR)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
                  OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(negamix_ext_cpp python/ext_module.cpp)
target_link_libraries(negamix_ext_cpp PRIVATE negamix_ext)

# Search binding for the extension games: the pinned cpp/python/search_module.cpp with declarative edits applied at
# build time (cmake/patch_search_binding.py; the pinned file is never modified, every edit must match exactly once).
set(NEGAMIX_SEARCH_EXT ${CMAKE_CURRENT_BINARY_DIR}/search_ext_module.cpp)
add_custom_command(
  OUTPUT ${NEGAMIX_SEARCH_EXT}
  COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/patch_search_binding.py
          ${NEGAMIX_CORE}/python/search_module.cpp ${NEGAMIX_SEARCH_EXT}
  DEPENDS ${NEGAMIX_CORE}/python/search_module.cpp ${CMAKE_CURRENT_SOURCE_DIR}/cmake/patch_search_binding.py
          ${CMAKE_CURRENT_SOURCE_DIR}/python/native_neural_binding.hpp
  COMMENT "Generating the extension search binding from the pinned search_module.cpp")
pybind11_add_module(negamix_search_ext ${NEGAMIX_SEARCH_EXT})
target_link_libraries(negamix_search_ext PRIVATE negamix_ext)
target_include_directories(negamix_search_ext PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/python)
