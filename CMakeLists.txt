cmake_minimum_required(VERSION 3.27)
project(mlx_cpp LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(APPLE)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -stdlib=libc++")
endif()
# set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=undefined
# -fsanitize=address -g")

include(FetchContent)

# On macOS SDK >= 26.2, an installed MLX links its JACCL backend through
# jaccl::jaccl, but MLXConfig.cmake does not load the jacclTargets.cmake that
# MLX installs next to it, and JACCL has no package config of its own.
if(APPLE AND NOT TARGET jaccl::jaccl)
  set(MLX_JACCL_HINTS ${CMAKE_PREFIX_PATH} $ENV{CMAKE_PREFIX_PATH})
  if(MLX_DIR)
    list(APPEND MLX_JACCL_HINTS ${MLX_DIR}/../../..)
  endif()
  find_file(
    MLX_JACCL_TARGETS jacclTargets.cmake
    HINTS ${MLX_JACCL_HINTS}
    PATHS /usr/local /opt/homebrew
    PATH_SUFFIXES lib/cmake/jaccl
    NO_DEFAULT_PATH)
  if(MLX_JACCL_TARGETS)
    include(${MLX_JACCL_TARGETS})
  endif()
endif()
find_package(MLX 0.32.5 CONFIG QUIET)
if(MLX_FOUND)
  message(STATUS "Found MLX ${MLX_VERSION}: ${MLX_INCLUDE_DIRS}")
  # A static MLX links gguflib only as $<BUILD_INTERFACE:gguflib>, so an
  # installed libmlx.a leaves the gguf_* symbols undefined. Provide them from
  # the gguflib revision that MLX 0.32.5 pins. Shared builds and the
  # FetchContent build below already include it.
  get_target_property(MLX_LIBRARY_TYPE mlx TYPE)
  if(MLX_LIBRARY_TYPE STREQUAL "STATIC_LIBRARY")
    message(STATUS "Downloading gguflib for the static MLX library")
    FetchContent_Declare(
      gguflib
      GIT_REPOSITORY https://github.com/antirez/gguf-tools/
      GIT_TAG 8fa6eb65236618e28fd7710a0fba565f7faa1848)
    FetchContent_MakeAvailable(gguflib)
    add_library(gguflib STATIC ${gguflib_SOURCE_DIR}/fp16.c
                               ${gguflib_SOURCE_DIR}/gguflib.c)
    set_target_properties(gguflib PROPERTIES LINKER_LANGUAGE CXX)
    # Keep gguflib's tensor header asserts in release builds, as MLX does.
    target_compile_options(gguflib PRIVATE -UNDEBUG)
    set_property(
      TARGET mlx
      APPEND
      PROPERTY INTERFACE_LINK_LIBRARIES gguflib)
    # A static CUDA MLX does not export the CUDA runtime.
    if(TARGET CUDA::cudart_static)
      set_property(
        TARGET mlx
        APPEND
        PROPERTY INTERFACE_LINK_LIBRARIES CUDA::cudart_static)
    endif()
  endif()
else()
  message(STATUS "Downloading MLX source")
  FetchContent_Declare(
    mlx
    GIT_REPOSITORY https://github.com/ml-explore/mlx.git
    GIT_TAG cfc675e9e59cb6ee29a647cf8fe87ef844eff879 # v0.32.5
    GIT_SHALLOW FALSE)
  set(MLX_BUILD_GGUF ON)
  set(MLX_BUILD_TESTS OFF)
  set(MLX_BUILD_EXAMPLES OFF)
  set(MLX_BUILD_BENCHMARKS OFF)
  set(MLX_BUILD_PYTHON_BINDINGS OFF)
  set(BUILD_SHARED_LIBS OFF)
  FetchContent_MakeAvailable(mlx)
  message(STATUS "Downloading MLX source -- done")
endif()
find_package(ZLIB REQUIRED)

find_program(FFMPEG_EXECUTABLE ffmpeg)
if(NOT FFMPEG_EXECUTABLE)
  message(WARNING "ffmpeg not found. Audio loading functionality in whisper_transcribe.cpp requires ffmpeg CLI tool to be installed and available in PATH.")
else()
  message(STATUS "Found ffmpeg: ${FFMPEG_EXECUTABLE}")
endif()
add_library(
  mlx_cpp
  prompt/prompt.cpp
  model/llm/transformer.cpp
  model/llm/registry.cpp
  model/mllama/language.cpp
  model/mllama/vision.cpp
  model/mllama/mllama.cpp
  model/gemma3/language.cpp
  model/gemma3/vision.cpp
  model/gemma3/gemma3.cpp
  model/converter.cpp
  model/utils.cpp
  model/vlm_base.cpp
  model/vlm_sampling.cpp
  model/whisper/whisper.cpp
  model/whisper/tokenizer.cpp
  model/whisper/decoding.cpp
  model/whisper_transcribe.cpp
  model/qwen3_tts/config.cpp
  model/qwen3_tts/talker.cpp
  model/qwen3_tts/speech_tokenizer.cpp
  model/qwen3_tts/tokenizer.cpp
  model/qwen3_tts/qwen3_tts.cpp
  mlx/base.cpp
  mlx/linear.cpp
  mlx/convolution.cpp
  mlx/positional_encoding.cpp
  mlx/activations.cpp
  mlx/embedding.cpp
  mlx/normalization.cpp
  mlx/transformer.cpp
  mlx/pooling.cpp
  mlx/quantized.cpp)
target_compile_options(mlx_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(mlx_cpp PUBLIC mlx)
target_include_directories(mlx_cpp PUBLIC ${CMAKE_SOURCE_DIR}/mlx)
# Metal builds of an installed MLX also need metal_cpp from MLX_INCLUDE_DIRS.
target_include_directories(mlx_cpp PUBLIC ${MLX_INCLUDE_DIRS})
target_link_libraries(mlx_cpp PUBLIC ZLIB::ZLIB)

target_compile_options(
  mlx_cpp
  PRIVATE -Wall
          -Wextra
          -Wpedantic
          -Werror
          -Wno-unused-const-variable
          -fsanitize=undefined
          -fsanitize=address
          -g)

target_link_options(mlx_cpp PRIVATE -fsanitize=undefined -fsanitize=address)

target_link_libraries(mlx_cpp PRIVATE "-fsanitize=address"
                                      "-fsanitize=undefined"
                                      "-g")

find_package(simdjson 5.4.1 QUIET)
if(simdjson_FOUND)
  message(STATUS "Found simdjson ${simdjson_VERSION}")
else()
  message(STATUS "Downloading simdjson source")
  FetchContent_Declare(
    simdjson
    GIT_REPOSITORY https://github.com/simdjson/simdjson.git
    GIT_TAG e1aec421bdbb6c0c177ba2c7c8ebb353faa11f5b # v5.4.1
    GIT_SHALLOW FALSE)
  set(SIMDJSON_DEVELOPER_MODE
      OFF
      CACHE BOOL "SIMDJSON developer mode" FORCE)
  FetchContent_MakeAvailable(simdjson)
  set_property(TARGET simdjson PROPERTY POSITION_INDEPENDENT_CODE ON)
  message(STATUS "Downloading simdjson source -- done")
endif()
target_link_libraries(mlx_cpp PUBLIC simdjson::simdjson)

find_package(spdlog NO_CMAKE_PACKAGE_REGISTRY QUIET)

FetchContent_Declare(
  spdlog
  GIT_REPOSITORY https://github.com/gabime/spdlog.git
  GIT_TAG v1.15.3)
FetchContent_MakeAvailable(spdlog)
target_compile_options(spdlog INTERFACE -w)
target_link_libraries(mlx_cpp PUBLIC spdlog)
target_include_directories(mlx_cpp PUBLIC ${spdlog_INCLUDE_DIRS})

add_executable(vlm example/vlm.cpp)
target_include_directories(vlm PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(vlm PUBLIC mlx_cpp)
target_compile_options(vlm PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_executable(llm example/llm.cpp)
target_include_directories(llm PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(llm PUBLIC mlx_cpp)
target_compile_options(llm PRIVATE -Wall -Wextra -Wpedantic -Werror)

message(STATUS "Downloading tokenizers source")
FetchContent_Declare(
  tokenizers
  GIT_REPOSITORY https://github.com/mlc-ai/tokenizers-cpp.git
  GIT_TAG c586c52f93f7b060753bd2388eb96a105cb7374d
  GIT_SHALLOW FALSE)
FetchContent_MakeAvailable(tokenizers)
message(STATUS "Downloading tokenizers source -- done")
set_property(TARGET tokenizers_cpp PROPERTY POSITION_INDEPENDENT_CODE ON)
target_link_libraries(mlx_cpp PUBLIC tokenizers_cpp)
target_include_directories(mlx_cpp PUBLIC ${tokenizers_SOURCE_DIR}/include)

add_executable(whisper example/whisper.cpp)
target_include_directories(whisper PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(whisper PUBLIC mlx_cpp)
target_compile_options(whisper PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_executable(tts example/tts.cpp)
target_include_directories(tts PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(tts PUBLIC mlx_cpp)
target_compile_options(tts PRIVATE -Wall -Wextra -Wpedantic -Werror)
