cmake_minimum_required(VERSION 3.8)
project(yolo_detector)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)

find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h PATHS /usr/local/include /usr/include /opt/onnxruntime/include)
find_library(ONNXRUNTIME_LIBRARY onnxruntime PATHS /usr/local/lib /usr/lib /opt/onnxruntime/lib)

add_executable(yolo_detector src/yolo_detector.cpp)
target_include_directories(yolo_detector PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${ONNXRUNTIME_INCLUDE_DIR}
)
target_compile_features(yolo_detector PUBLIC cxx_std_17)
ament_target_dependencies(yolo_detector
  rclcpp sensor_msgs vision_msgs cv_bridge OpenCV
)
if(ONNXRUNTIME_LIBRARY)
  target_link_libraries(yolo_detector ${OpenCV_LIBS} ${ONNXRUNTIME_LIBRARY})
else()
  target_link_libraries(yolo_detector ${OpenCV_LIBS} onnxruntime)
endif()

install(TARGETS yolo_detector DESTINATION lib/${PROJECT_NAME})

ament_package()
