cmake_minimum_required(VERSION 3.16)
project(hearing_aid_embedded C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

add_library(hearing_aid_core STATIC hearing_aid_core.c)
target_include_directories(hearing_aid_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(hearing_aid_core PUBLIC m)

add_executable(hearing_aid_wav_test wav_harness_main.c)
target_link_libraries(hearing_aid_wav_test PRIVATE hearing_aid_core)

find_package(ALSA QUIET)
if(ALSA_FOUND)
    add_executable(hearing_aid_raspi raspi_alsa_main.c)
    target_link_libraries(hearing_aid_raspi PRIVATE hearing_aid_core ALSA::ALSA)
endif()
