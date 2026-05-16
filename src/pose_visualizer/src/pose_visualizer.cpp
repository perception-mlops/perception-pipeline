// Node 4: pose_visualizer
// Subscribes to /objects/poses (geometry_msgs/PoseArray).
// Publishes /visualization/markers (visualization_msgs/MarkerArray) for RViz2:
//   - Coloured coordinate axes (X=red, Y=green, Z=blue) at each pose
//   - Text label "object_<i>" above each pose

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Vector3.h>

#include <array>
#include <string>

class PoseVisualizer : public rclcpp::Node
{
public:
  PoseVisualizer()
  : Node("pose_visualizer")
  {
    sub_ = create_subscription<geometry_msgs::msg::PoseArray>(
      "/objects/poses", 10,
      std::bind(&PoseVisualizer::onPoses, this, std::placeholders::_1));

    pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
      "/visualization/markers", 10);

    RCLCPP_INFO(get_logger(), "pose_visualizer ready");
  }

private:
  // Helper: add a world-frame ARROW marker for one local axis
  void addAxisMarker(
    visualization_msgs::msg::MarkerArray & arr,
    const geometry_msgs::msg::Pose & pose,
    const std_msgs::msg::Header & header,
    int & id,
    const tf2::Vector3 & local_dir,
    float r, float g, float b)
  {
    const tf2::Quaternion q(
      pose.orientation.x, pose.orientation.y,
      pose.orientation.z, pose.orientation.w);

    // Rotate local direction into world frame
    const tf2::Vector3 world_dir = tf2::quatRotate(q, local_dir);

    geometry_msgs::msg::Point p0, p1;
    p0.x = pose.position.x;
    p0.y = pose.position.y;
    p0.z = pose.position.z;
    p1.x = p0.x + world_dir.x();
    p1.y = p0.y + world_dir.y();
    p1.z = p0.z + world_dir.z();

    visualization_msgs::msg::Marker m;
    m.header          = header;
    m.ns              = "axes";
    m.id              = id++;
    m.type            = visualization_msgs::msg::Marker::ARROW;
    m.action          = visualization_msgs::msg::Marker::ADD;
    m.scale.x         = 0.005;   // shaft diameter
    m.scale.y         = 0.010;   // head diameter
    m.scale.z         = 0.0;
    m.color.r         = r;
    m.color.g         = g;
    m.color.b         = b;
    m.color.a         = 1.0f;
    m.points          = {p0, p1};   // points override pose for ARROW type
    arr.markers.push_back(m);
  }

  void onPoses(const geometry_msgs::msg::PoseArray::SharedPtr msg)
  {
    visualization_msgs::msg::MarkerArray arr;

    // First marker: delete all previous markers
    visualization_msgs::msg::Marker del;
    del.action = visualization_msgs::msg::Marker::DELETEALL;
    arr.markers.push_back(del);

    int marker_id = 0;
    const double axis_len = 0.10;  // 10 cm axes

    for (size_t i = 0; i < msg->poses.size(); ++i) {
      const auto & pose = msg->poses[i];

      // ── Coordinate axes ───────────────────────────────────────────────
      // X axis → red
      addAxisMarker(arr, pose, msg->header, marker_id,
        tf2::Vector3(axis_len, 0, 0), 1.0f, 0.0f, 0.0f);
      // Y axis → green
      addAxisMarker(arr, pose, msg->header, marker_id,
        tf2::Vector3(0, axis_len, 0), 0.0f, 1.0f, 0.0f);
      // Z axis → blue
      addAxisMarker(arr, pose, msg->header, marker_id,
        tf2::Vector3(0, 0, axis_len), 0.0f, 0.0f, 1.0f);

      // ── Text label ────────────────────────────────────────────────────
      visualization_msgs::msg::Marker text;
      text.header          = msg->header;
      text.ns              = "labels";
      text.id              = marker_id++;
      text.type            = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
      text.action          = visualization_msgs::msg::Marker::ADD;
      text.pose            = pose;
      text.pose.position.z += 0.12;   // 12 cm above the pose origin
      text.scale.z         = 0.05;    // text height in metres
      text.color.r         = 1.0f;
      text.color.g         = 1.0f;
      text.color.b         = 1.0f;
      text.color.a         = 1.0f;
      text.text            = "object_" + std::to_string(i);
      arr.markers.push_back(text);
    }

    pub_->publish(arr);
  }

  rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr sub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr pub_;
};

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<PoseVisualizer>());
  rclcpp::shutdown();
  return 0;
}
