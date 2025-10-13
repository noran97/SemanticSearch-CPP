cmake_minimum_required(VERSION 3.10)
project(SemanticSearch)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Options for optional dependencies
option(USE_FAISS "Build with FAISS support" OFF)
option(USE_HNSWLIB "Build with HNSW support" OFF)

# Find required packages
find_package(PkgConfig REQUIRED)

# Poppler
pkg_check_modules(POPPLER REQUIRED poppler-cpp)

# Tesseract
pkg_check_modules(TESSERACT REQUIRED tesseract)

# Leptonica
pkg_check_modules(LEPTONICA REQUIRED lept)

# OpenCV
find_package(OpenCV REQUIRED)

# Add source files
set(SOURCES
    main.cpp 
    enhanced.cpp
    vector_db.cpp
)

# Add executable
add_executable(semantic_search ${SOURCES})

# Include directories
target_include_directories(semantic_search PRIVATE
    ${POPPLER_INCLUDE_DIRS}
    ${TESSERACT_INCLUDE_DIRS}
    ${LEPTONICA_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# Link libraries
target_link_libraries(semantic_search
    ${POPPLER_LIBRARIES}
    ${TESSERACT_LIBRARIES}
    ${LEPTONICA_LIBRARIES}
    ${OpenCV_LIBS}
)

# Link filesystem library (needed for C++17 on older compilers)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9.0)
    target_link_libraries(semantic_search stdc++fs)
endif()

# Optional FAISS support
if(USE_FAISS)
    # Try pkg-config first
    pkg_check_modules(FAISS faiss)
    
    if(FAISS_FOUND)
        message(STATUS "FAISS found via pkg-config - enabling FAISS support")
        target_compile_definitions(semantic_search PRIVATE USE_FAISS)
        target_include_directories(semantic_search PRIVATE ${FAISS_INCLUDE_DIRS})
        target_link_libraries(semantic_search ${FAISS_LIBRARIES})
    else()
        # Try find_package
        find_package(faiss CONFIG QUIET)
        if(faiss_FOUND)
            message(STATUS "FAISS found via find_package - enabling FAISS support")
            target_compile_definitions(semantic_search PRIVATE USE_FAISS)
            target_link_libraries(semantic_search faiss)
        else()
            # Try manual search
            find_library(FAISS_LIB NAMES faiss)
            find_path(FAISS_INCLUDE faiss/IndexFlat.h)
            
            if(FAISS_LIB AND FAISS_INCLUDE)
                message(STATUS "FAISS found manually - enabling FAISS support")
                target_compile_definitions(semantic_search PRIVATE USE_FAISS)
                target_include_directories(semantic_search PRIVATE ${FAISS_INCLUDE})
                target_link_libraries(semantic_search ${FAISS_LIB})
            else()
                message(WARNING "FAISS requested but not found - FAISS support disabled")
                message(WARNING "Install with: sudo apt-get install libfaiss-dev")
            endif()
        endif()
    endif()
else()
    message(STATUS "FAISS support disabled (use -DUSE_FAISS=ON to enable)")
endif()

# Optional HNSW support (header-only library)
if(USE_HNSWLIB)
    find_path(HNSWLIB_INCLUDE_DIR hnswlib/hnswlib.h 
        PATHS 
        /usr/include
        /usr/local/include
        ${CMAKE_SOURCE_DIR}/external/hnswlib
    )
    
    if(HNSWLIB_INCLUDE_DIR)
        message(STATUS "hnswlib found at ${HNSWLIB_INCLUDE_DIR} - enabling HNSW support")
        target_compile_definitions(semantic_search PRIVATE USE_HNSWLIB)
        target_include_directories(semantic_search PRIVATE ${HNSWLIB_INCLUDE_DIR})
    else()
        message(WARNING "hnswlib requested but not found - HNSW support disabled")
        message(WARNING "Clone with: git clone https://github.com/nmslib/hnswlib.git external/hnswlib")
    endif()
else()
    message(STATUS "HNSW support disabled (use -DUSE_HNSWLIB=ON to enable)")
endif()

# Compiler flags
target_compile_options(semantic_search PRIVATE
    ${POPPLER_CFLAGS_OTHER}
    ${TESSERACT_CFLAGS_OTHER}
    ${LEPTONICA_CFLAGS_OTHER}
    -Wall
    -Wextra
)

# Print configuration summary
message(STATUS "")
message(STATUS "=== Configuration Summary ===")
message(STATUS "CMake version: ${CMAKE_VERSION}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "FAISS support: ${USE_FAISS}")
message(STATUS "HNSW support: ${USE_HNSWLIB}")
message(STATUS "=============================")
