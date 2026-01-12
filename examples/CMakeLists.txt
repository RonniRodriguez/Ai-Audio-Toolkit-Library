# Examples CMakeLists.txt

# Real-time demo
add_executable(realtime_demo realtime_demo.cpp)
target_link_libraries(realtime_demo PRIVATE AudioAIToolkit)
target_include_directories(realtime_demo PRIVATE ${CMAKE_SOURCE_DIR}/include)

# File processing demo
add_executable(file_processing file_processing.cpp)
target_link_libraries(file_processing PRIVATE AudioAIToolkit)
target_include_directories(file_processing PRIVATE ${CMAKE_SOURCE_DIR}/include)

# Noise suppression demo
add_executable(noise_reduction_demo noise_reduction_demo.cpp)
target_link_libraries(noise_reduction_demo PRIVATE AudioAIToolkit)
target_include_directories(noise_reduction_demo PRIVATE ${CMAKE_SOURCE_DIR}/include)

# Beat detection demo
add_executable(beat_detection_demo beat_detection_demo.cpp)
target_link_libraries(beat_detection_demo PRIVATE AudioAIToolkit)
target_include_directories(beat_detection_demo PRIVATE ${CMAKE_SOURCE_DIR}/include)



