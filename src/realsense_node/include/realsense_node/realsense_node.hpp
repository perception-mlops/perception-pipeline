#ifndef REALSENSE_NODE_HPP
#define REALSENSE_NODE_HPP

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <opencv2/opencv.hpp>
#include <cv_bridge/cv_bridge.h>
#include <string>

class RealSenseNode : public rclcpp::Node {
public:
    RealSenseNode();
    ~RealSenseNode();

private:
    void timer_callback();

    std::string video_path_;
    int fps_;

    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr color_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr depth_pub_;
    rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_pub_;

    cv::VideoCapture cap_;
    rclcpp::TimerBase::SharedPtr timer_;
};

#endif // REALSENSE_NODE_HPP