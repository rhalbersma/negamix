# SPDX-License-Identifier: BSL-1.0
cmake_minimum_required(VERSION 3.25)
project(negamix_cpp VERSION 0.1.1 DESCRIPTION "Negamix procedural and materialized CFR backend" LANGUAGES CXX)

option(NEGAMIX_BUILD_TESTS "Build the C++ unit tests (CTest)" ${PROJECT_IS_TOP_LEVEL})
option(NEGAMIX_BUILD_BENCHMARKS "Build the benchmark driver" ${PROJECT_IS_TOP_LEVEL})
option(NEGAMIX_BUILD_PYTHON "Build the pybind11 module negamix_cpp" OFF)
option(NEGAMIX_SANITIZE "Build tests with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

include(GNUInstallDirs)

# Header-only library target. Floating-point flags are part of the usage requirements because
# bitwise parity with the Python specification forbids contraction (FMA) and reassociation.
add_library(negamix INTERFACE)
add_library(negamix::negamix ALIAS negamix)
target_compile_features(negamix INTERFACE cxx_std_23)
target_include_directories(negamix INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_options(negamix INTERFACE
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off -fno-fast-math>
  $<$<CXX_COMPILER_ID:MSVC>:/fp:precise /Zc:__cplusplus /permissive- /bigobj>)

# Warnings for this project's own targets only.
add_library(negamix_warnings INTERFACE)
target_compile_options(negamix_warnings INTERFACE
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion>
  $<$<CXX_COMPILER_ID:MSVC>:/W4>)

if(NEGAMIX_SANITIZE)
  if(MSVC)
    add_compile_options(/fsanitize=address)
  else()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    add_link_options(-fsanitize=address,undefined)
  endif()
endif()

if(NEGAMIX_BUILD_TESTS)
  enable_testing()
  foreach(name IN ITEMS test_games test_optimizer test_parity test_beliefs test_allocations test_search test_subnormal)
    add_executable(${name} tests/${name}.cpp)
    target_link_libraries(${name} PRIVATE negamix::negamix negamix_warnings)
    add_test(NAME ${name} COMMAND ${name})
  endforeach()
  set_tests_properties(test_parity test_beliefs test_search PROPERTIES TIMEOUT 600)
  target_compile_definitions(test_subnormal PRIVATE NEGAMIX_PROJECT_VERSION="${PROJECT_VERSION}")
endif()

if(NEGAMIX_BUILD_BENCHMARKS)
  add_executable(negamix_bench bench/bench.cpp)
  target_link_libraries(negamix_bench PRIVATE negamix::negamix negamix_warnings)
endif()

if(NEGAMIX_BUILD_PYTHON)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  if(NOT pybind11_DIR)
    execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
                    OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
  endif()
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(negamix_cpp python/module.cpp)
  target_link_libraries(negamix_cpp PRIVATE negamix::negamix)
  install(TARGETS negamix_cpp LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/python)
  pybind11_add_module(negamix_search python/search_module.cpp)
  target_link_libraries(negamix_search PRIVATE negamix::negamix)
  install(TARGETS negamix_search LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/python)
endif()

# Installation with exported targets and a package configuration (find_package(negamix)).
include(CMakePackageConfigHelpers)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS negamix EXPORT negamixTargets)
install(EXPORT negamixTargets NAMESPACE negamix:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/negamix)
configure_package_config_file(cmake/negamixConfig.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/negamixConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/negamix)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/negamixConfigVersion.cmake
  COMPATIBILITY SameMinorVersion ARCH_INDEPENDENT)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/negamixConfig.cmake ${CMAKE_CURRENT_BINARY_DIR}/negamixConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/negamix)
