cmake_minimum_required(VERSION 3.16)
project(edgesyncdaqd LANGUAGES CXX)

# Read the version from the Python package single source of truth.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../../../src/edgesyncdaq/_version.py" EDGESYNCDAQ_VERSION_SOURCE)
string(REGEX MATCH "__version__[ ]*=[ ]*\"([^\"]+)\"" EDGESYNCDAQ_VERSION_MATCH "${EDGESYNCDAQ_VERSION_SOURCE}")
set(EDGESYNCDAQ_VERSION "${CMAKE_MATCH_1}")
if(EDGESYNCDAQ_VERSION STREQUAL "")
    message(FATAL_ERROR "Could not read __version__ from src/edgesyncdaq/_version.py")
endif()
message(STATUS "EdgeSyncDAQ version: ${EDGESYNCDAQ_VERSION}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ENABLE_ASAN_UBSAN "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(ENABLE_TSAN "Build with ThreadSanitizer" OFF)
if(ENABLE_ASAN_UBSAN AND ENABLE_TSAN)
    message(FATAL_ERROR "ENABLE_ASAN_UBSAN and ENABLE_TSAN are mutually exclusive")
endif()

find_package(Threads REQUIRED)
find_package(PNG REQUIRED)
find_path(TURBOJPEG_INCLUDE_DIR turbojpeg.h REQUIRED)
find_library(TURBOJPEG_LIBRARY NAMES turbojpeg REQUIRED)
find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp REQUIRED)

set(HAVE_PYLON 0)
if(EXISTS "/opt/pylon/include" AND EXISTS "/opt/pylon/lib")
    set(HAVE_PYLON 1)
    message(STATUS "Basler Pylon SDK detected at /opt/pylon")
else()
    message(STATUS "Basler Pylon SDK not found; building HIL fallback")
endif()

add_library(edgesyncdaq_core STATIC
    src/cpu_affinity.cpp
    src/slab_pool.cpp
    src/state_ipc.cpp
    src/spi0_handler.cpp
    src/gps_handler.cpp
    src/board_handler.cpp
    src/frame_encoder.cpp
    src/basler_handler.cpp
    src/lwir_handler.cpp
    src/data_writer.cpp
)
target_include_directories(edgesyncdaq_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${TURBOJPEG_INCLUDE_DIR}
    ${NLOHMANN_JSON_INCLUDE_DIR}
)
target_compile_definitions(edgesyncdaq_core PUBLIC HAVE_PYLON=${HAVE_PYLON})
target_compile_definitions(edgesyncdaq_core PUBLIC "EDGESYNCDAQ_VERSION=\"${EDGESYNCDAQ_VERSION}\"")
target_link_libraries(edgesyncdaq_core PUBLIC
    Threads::Threads
    PNG::PNG
    ${TURBOJPEG_LIBRARY}
)
if(HAVE_PYLON)
    target_include_directories(edgesyncdaq_core PUBLIC /opt/pylon/include)
    find_library(PYLON_LIBRARY NAMES pylonc PylonBase PylonUtility
        PATHS /opt/pylon/lib REQUIRED)
    target_link_libraries(edgesyncdaq_core PUBLIC ${PYLON_LIBRARY})
endif()

set(EDGESYNCDAQ_WARNINGS -Wall -Wextra -Werror -Wpedantic)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        list(APPEND EDGESYNCDAQ_WARNINGS -mcpu=cortex-a76 -O3)
    endif()
endif()
if(ENABLE_ASAN_UBSAN)
    target_compile_options(edgesyncdaq_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_link_options(edgesyncdaq_core PUBLIC -fsanitize=address,undefined)
elseif(ENABLE_TSAN)
    target_compile_options(edgesyncdaq_core PUBLIC -fsanitize=thread -fno-omit-frame-pointer -g)
    target_link_options(edgesyncdaq_core PUBLIC -fsanitize=thread)
endif()
target_compile_options(edgesyncdaq_core PUBLIC ${EDGESYNCDAQ_WARNINGS})

add_executable(edgesyncdaqd src/main.cpp)
target_link_libraries(edgesyncdaqd PRIVATE edgesyncdaq_core)
target_compile_options(edgesyncdaqd PRIVATE ${EDGESYNCDAQ_WARNINGS})

enable_testing()
foreach(test_name test_core_primitives test_sensors_protocol test_encoder_writer)
    add_executable(${test_name} tests/${test_name}.cpp)
    target_link_libraries(${test_name} PRIVATE edgesyncdaq_core)
    target_compile_options(${test_name} PRIVATE ${EDGESYNCDAQ_WARNINGS})
    target_compile_definitions(${test_name} PRIVATE
        "EDGESYNCDAQ_SUMMARY_SCHEMA_PATH=\"${CMAKE_CURRENT_SOURCE_DIR}/../summary_schema.json\"")
    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()
