cmake_minimum_required(VERSION 3.15)
project(RAG_System VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Options
option(USE_FAISS "Build with FAISS support" ON)
option(USE_HNSWLIB "Build with HNSW support" OFF)
option(BUILD_RAG_MAIN "Build RAG main executable" ON)

# Find required packages
find_package(PkgConfig REQUIRED)

# Poppler for PDF extraction
pkg_check_modules(POPPLER REQUIRED poppler-cpp)

# Tesseract for OCR
pkg_check_modules(TESSERACT REQUIRED tesseract)
pkg_check_modules(LEPTONICA REQUIRED lept)

# OpenCV for image processing
find_package(OpenCV REQUIRED)

# CURL for HTTP requests
find_package(CURL REQUIRED)

# Optional: FAISS
if(USE_FAISS)
    # Find FAISS dependencies first
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    endif()
    
    # Try to find BLAS/LAPACK (FAISS dependencies)
    find_package(BLAS)
    find_package(LAPACK)
    
    # Find FAISS
    find_package(FAISS CONFIG)
    
    if(FAISS_FOUND)
        add_definitions(-DUSE_FAISS)
        message(STATUS "FAISS support enabled")
        message(STATUS "FAISS include dirs: ${FAISS_INCLUDE_DIRS}")
        message(STATUS "FAISS libraries: ${FAISS_LIBRARIES}")
    else()
        message(WARNING "FAISS not found, disabling FAISS support")
        message(STATUS "Trying pkg-config for FAISS...")
        
        # Fallback: try pkg-config
        pkg_check_modules(FAISS_PKG faiss)
        if(FAISS_PKG_FOUND)
            set(FAISS_FOUND TRUE)
            set(FAISS_INCLUDE_DIRS ${FAISS_PKG_INCLUDE_DIRS})
            set(FAISS_LIBRARIES ${FAISS_PKG_LIBRARIES})
            set(FAISS_LIBRARY_DIRS ${FAISS_PKG_LIBRARY_DIRS})
            add_definitions(-DUSE_FAISS)
            message(STATUS "FAISS found via pkg-config")
        else()
            # Manual search as last resort
            find_path(FAISS_INCLUDE_DIR faiss/IndexFlat.h
                PATHS /usr/local/include /usr/include)
            find_library(FAISS_LIBRARY NAMES faiss
                PATHS /usr/local/lib /usr/lib)
            
            if(FAISS_INCLUDE_DIR AND FAISS_LIBRARY)
                set(FAISS_FOUND TRUE)
                set(FAISS_INCLUDE_DIRS ${FAISS_INCLUDE_DIR})
                set(FAISS_LIBRARIES ${FAISS_LIBRARY})
                add_definitions(-DUSE_FAISS)
                message(STATUS "FAISS found manually")
                message(STATUS "  Include: ${FAISS_INCLUDE_DIR}")
                message(STATUS "  Library: ${FAISS_LIBRARY}")
            else()
                set(USE_FAISS OFF)
                message(WARNING "FAISS not found, disabling FAISS support")
            endif()
        endif()
    endif()
endif()

# Optional: Hnswlib
if(USE_HNSWLIB)
    find_path(HNSWLIB_INCLUDE_DIR hnswlib/hnswlib.h)
    if(HNSWLIB_INCLUDE_DIR)
        add_definitions(-DUSE_HNSWLIB)
        message(STATUS "HNSW support enabled")
    else()
        message(WARNING "Hnswlib not found, disabling HNSW support")
        set(USE_HNSWLIB OFF)
    endif()
endif()

# Include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${POPPLER_INCLUDE_DIRS}
    ${TESSERACT_INCLUDE_DIRS}
    ${LEPTONICA_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
    ${CURL_INCLUDE_DIRS}
)

if(USE_FAISS)
    include_directories(${FAISS_INCLUDE_DIRS})
    if(FAISS_LIBRARY_DIRS)
        link_directories(${FAISS_LIBRARY_DIRS})
    endif()
endif()

if(USE_HNSWLIB)
    include_directories(${HNSWLIB_INCLUDE_DIR})
endif()

# Source files for vector database
set(VECTOR_DB_SOURCES
    vector_db.cpp
)

# Source files for enhanced features
set(ENHANCED_SOURCES
    enhanced.cpp
)

# Create library for vector database
add_library(vector_db STATIC ${VECTOR_DB_SOURCES})

target_link_libraries(vector_db
    PRIVATE
    ${CMAKE_THREAD_LIBS_INIT}
)

if(USE_FAISS)
    target_link_libraries(vector_db PRIVATE ${FAISS_LIBRARIES})
    if(OpenMP_CXX_FOUND)
        target_link_libraries(vector_db PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(BLAS_FOUND)
        target_link_libraries(vector_db PRIVATE ${BLAS_LIBRARIES})
    endif()
    if(LAPACK_FOUND)
        target_link_libraries(vector_db PRIVATE ${LAPACK_LIBRARIES})
    endif()
endif()

# Create library for enhanced features
add_library(enhanced STATIC ${ENHANCED_SOURCES})

target_link_libraries(enhanced
    PUBLIC
    vector_db
    ${POPPLER_LIBRARIES}
    ${TESSERACT_LIBRARIES}
    ${LEPTONICA_LIBRARIES}
    ${OpenCV_LIBS}
)

# Build RAG main executable
if(BUILD_RAG_MAIN)
    add_executable(rag_main rag_system.cpp)
    
    target_link_libraries(rag_main
        enhanced
        vector_db
        ${CURL_LIBRARIES}
        ${CMAKE_THREAD_LIBS_INIT}
    )
    
    # Installation
    install(TARGETS rag_main DESTINATION bin)
endif()

# Optional: Build simple indexing tool
add_executable(indexer main.cpp)

target_link_libraries(indexer
    enhanced
    vector_db
)

install(TARGETS indexer DESTINATION bin)

# Compiler warnings
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(vector_db PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(enhanced PRIVATE -Wall -Wextra -Wpedantic)
    if(BUILD_RAG_MAIN)
        target_compile_options(rag_main PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    target_compile_options(indexer PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Print configuration summary
message(STATUS "")
message(STATUS "Configuration Summary:")
message(STATUS "  C++ Standard:      ${CMAKE_CXX_STANDARD}")
message(STATUS "  FAISS support:     ${USE_FAISS}")
message(STATUS "  HNSW support:      ${USE_HNSWLIB}")
message(STATUS "  Build RAG main:    ${BUILD_RAG_MAIN}")
message(STATUS "  OpenMP found:      ${OpenMP_CXX_FOUND}")
message(STATUS "  BLAS found:        ${BLAS_FOUND}")
message(STATUS "  LAPACK found:      ${LAPACK_FOUND}")
message(STATUS "")