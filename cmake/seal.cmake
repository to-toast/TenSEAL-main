# Try to use local SEAL copy first, fall back to FetchContent if not available
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/third_party/seal/CMakeLists.txt)
    message(STATUS "Using local SEAL from third_party/seal/ (version 4.1.2)")

    # Set SEAL options before adding subdirectory
    set(SEAL_BUILD_DEPS ON)
    set(SEAL_USE_MSGSL ON)
    set(SEAL_USE_INTEL_HEXL OFF)
    set(SEAL_USE_ZLIB OFF)
    set(SEAL_USE_ZSTD OFF)

    # Tell FetchContent to use local msgsl-src directory
    set(FETCHCONTENT_SOURCE_DIR_MSGSL ${CMAKE_CURRENT_SOURCE_DIR}/third_party/seal/thirdparty/msgsl-src CACHE PATH "" FORCE)
    set(msgsl_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/seal/thirdparty/msgsl-src)

    # Add SEAL as a subdirectory
    add_subdirectory(third_party/seal)

    # Set variables for compatibility with existing code
    set(com_microsoft_seal_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/seal)
    set(com_microsoft_seal_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/third_party/seal)

    # Include directories - SEAL should handle its own dependencies
    include_directories(${com_microsoft_seal_SOURCE_DIR}/native/src)
    include_directories(${com_microsoft_seal_SOURCE_DIR}/thirdparty/msgsl-src/include/)
    include_directories(${com_microsoft_seal_BINARY_DIR}/native/src)

    # Note: thirdparty dependencies (msgsl, hexl) are handled by SEAL's own CMake
    # via ExternalMSGSL.cmake and ExternalIntelHEXL.cmake
else()
    message(STATUS "Local SEAL not found, using FetchContent to download v4.1.1")

    include(FetchContent)

    set(SEAL_BUILD_DEPS ON)
    set(SEAL_USE_MSGSL ON)
    set(SEAL_USE_INTEL_HEXL OFF)
    set(SEAL_USE_ZLIB OFF)
    set(SEAL_USE_ZSTD OFF)

    FetchContent_Declare(
      com_microsoft_seal
      GIT_REPOSITORY https://github.com/microsoft/SEAL
      GIT_TAG        v4.1.1
    )
    FetchContent_MakeAvailable(com_microsoft_seal)

    include_directories(${com_microsoft_seal_SOURCE_DIR}/native/src)
    include_directories(${com_microsoft_seal_SOURCE_DIR}/thirdparty/msgsl-src/include/)
    include_directories(${com_microsoft_seal_SOURCE_DIR}/thirdparty/hexl-src/hexl/include/)
    include_directories(${com_microsoft_seal_BINARY_DIR}/native/src)
endif()
