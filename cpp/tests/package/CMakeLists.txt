# SPDX-License-Identifier: BSL-1.0
# Consumer of an installed negamix package (find_package support check).
cmake_minimum_required(VERSION 3.25)
project(negamix_consumer LANGUAGES CXX)
find_package(negamix 0.1 CONFIG REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE negamix::negamix)
enable_testing()
add_test(NAME consumer COMMAND consumer)
