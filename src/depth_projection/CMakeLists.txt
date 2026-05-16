cmake_minimum_required(VERSION 3.8)
project(depth_projection)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(pcl_ros REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(message_filters REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(PCL REQUIRED)
find_package(OpenCV REQUIRED)

add_executable(depth_projection src/depth_projection.cpp)
target_include_directories(depth_projection PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(depth_projection PUBLIC cxx_std_17)
ament_target_dependencies(depth_projection
  rclcpp sensor_msgs geometry_msgs vision_msgs
  cv_bridge pcl_ros pcl_conversions tf2_ros
  message_filters visualization_msgs)
target_link_libraries(depth_projection ${PCL_LIBRARIES} ${OpenCV_LIBS})

install(TARGETS depth_projection DESTINATION lib/${PROJECT_NAME})

ament_package()
