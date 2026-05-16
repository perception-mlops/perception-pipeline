#include "realsense_node/realsense_node.hpp"
#include <chrono>

using namespace std::chrono_literals;

RealSenseNode::RealSenseNode() : Node("realsense_node") {
    this->declare_parameter("video_path", "/home/perception/data/video.mp4");
    this->declare_parameter("fps", 30);

    video_path_ = this->get_parameter("video_path").as_string();
    fps_ = this->get_parameter("fps").as_int();

    rclcpp::SensorDataQoS qos;
    qos.keep_last(10);
    qos.best_effort();

    color_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/camera/color/image_raw", qos);
    depth_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/camera/aligned_depth/image_raw", qos);
    camera_info_pub_ = this->create_publisher<sensor_msgs::msg::CameraInfo>("/camera/camera_info", qos);

    cap_.open(video_path_);
    if (!cap_.isOpened()) {
        RCLCPP_ERROR(this->get_logger(), "Failed to open video file: %s", video_path_.c_str());
    }

    int timer_ms = (fps_ > 0) ? (1000 / fps_) : 33;
    timer_ = this->create_wall_timer(
        std::chrono::milliseconds(timer_ms),
        std::bind(&RealSenseNode::timer_callback, this));
}

RealSenseNode::~RealSenseNode() {
    if (cap_.isOpened()) {
        cap_.release();
    }
}

void RealSenseNode::timer_callback() {
    if (!cap_.isOpened()) {
        return;
    }

    cv::Mat frame;
    cap_ >> frame;

    if (frame.empty()) {
        RCLCPP_INFO(this->get_logger(), "End of video reached. Looping...");
        cap_.set(cv::CAP_PROP_POS_FRAMES, 0);
        cap_ >> frame;
        if (frame.empty()) return;
    }

    auto now = this->now();

    // CameraInfo
    sensor_msgs::msg::CameraInfo info_msg;
    info_msg.header.stamp = now;
    info_msg.header.frame_id = "camera_link";
    info_msg.width = frame.cols;
    info_msg.height = frame.rows;
    double fx = 600.0, fy = 600.0, cx = frame.cols / 2.0, cy = frame.rows / 2.0;
    info_msg.k = {fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0};
    info_msg.d = {0.0, 0.0, 0.0, 0.0, 0.0};
    info_msg.distortion_model = "plumb_bob";
    camera_info_pub_->publish(info_msg);

    // RGB Image
    std_msgs::msg::Header header;
    header.stamp = now;
    header.frame_id = "camera_link";
    auto color_msg = cv_bridge::CvImage(header, "bgr8", frame).toImageMsg();
    color_pub_->publish(*color_msg);

    // Dummy Depth Image (zeroes)
    cv::Mat depth_frame = cv::Mat::zeros(frame.rows, frame.cols, CV_16UC1);
    auto depth_msg = cv_bridge::CvImage(header, "16UC1", depth_frame).toImageMsg();
    depth_pub_->publish(*depth_msg);
}

int main(int argc, char * argv[]) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<RealSenseNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}