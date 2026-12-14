cmake_minimum_required(VERSION 3.18)
project(ouster_installed_consumer LANGUAGES C CXX)

# Some PCL installations need this imported target when loading VTK.
find_package(jsoncpp CONFIG QUIET)
find_package(gz_sensors_ouster REQUIRED)

add_executable(ouster_consumer main.cpp)
target_compile_features(ouster_consumer PRIVATE cxx_std_20)
target_include_directories(ouster_consumer SYSTEM PRIVATE ${gz_sensors_ouster_INCLUDE_DIRS})
target_link_libraries(ouster_consumer PRIVATE ${gz_sensors_ouster_LIBRARIES})
