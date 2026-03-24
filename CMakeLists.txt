cmake_minimum_required(VERSION 3.15)
project(SteelMillSensor CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Main executable
add_executable(steel_mill_sensor
    src/cpp/main.cpp
    src/cpp/rs485_simulator.cpp
    src/cpp/realtime_processor.cpp
)
target_include_directories(steel_mill_sensor PRIVATE src/cpp)
target_compile_options(steel_mill_sensor PRIVATE -Wall -Wextra -O2)

# Enable CTest
enable_testing()
