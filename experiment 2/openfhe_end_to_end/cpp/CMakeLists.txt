cmake_minimum_required(VERSION 3.16)
project(openfhe_cnn_replacement LANGUAGES CXX)

find_package(OpenFHE CONFIG REQUIRED)

set(CMAKE_CXX_STANDARD ${OpenFHE_CXX_STANDARD})
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenFHE_CXX_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${OpenFHE_EXE_LINKER_FLAGS}")

include_directories(
  ${OpenFHE_INCLUDE}
  ${OpenFHE_INCLUDE}/core
  ${OpenFHE_INCLUDE}/pke
  ${OpenFHE_INCLUDE}/binfhe
)
link_directories(${OpenFHE_LIBDIR})

add_executable(openfhe_ckks_bootstrap_micro openfhe_ckks_bootstrap_micro.cpp)
target_link_libraries(openfhe_ckks_bootstrap_micro ${OpenFHE_SHARED_LIBRARIES})

add_executable(openfhe_square_x1_e2e openfhe_square_x1_e2e.cpp)
target_link_libraries(openfhe_square_x1_e2e ${OpenFHE_SHARED_LIBRARIES})

add_executable(openfhe_square_x2_e2e openfhe_square_x2_e2e.cpp)
target_link_libraries(openfhe_square_x2_e2e ${OpenFHE_SHARED_LIBRARIES})

add_executable(openfhe_cheb_square_x2_e2e openfhe_cheb_square_x2_e2e.cpp)
target_link_libraries(openfhe_cheb_square_x2_e2e ${OpenFHE_SHARED_LIBRARIES})

if(OpenFHE_COMPILE_DEFINITIONS)
  target_compile_definitions(openfhe_ckks_bootstrap_micro PRIVATE ${OpenFHE_COMPILE_DEFINITIONS})
  target_compile_definitions(openfhe_square_x1_e2e PRIVATE ${OpenFHE_COMPILE_DEFINITIONS})
  target_compile_definitions(openfhe_square_x2_e2e PRIVATE ${OpenFHE_COMPILE_DEFINITIONS})
  target_compile_definitions(openfhe_cheb_square_x2_e2e PRIVATE ${OpenFHE_COMPILE_DEFINITIONS})
endif()
