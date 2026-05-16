// Node 2: depth_projection
// Synchronises /detections/objects_2d + /camera/aligned_depth/image_raw +
// /camera/camera_info + /ground_truth/segmentation.
// For each detection, re-extracts the per-object mask from the mono16 seg image
// (pixel == obj_id), then back-projects depth pixels to 3D using the pinhole model:
//   X=(u-cx)*d/fx  Y=(v-cy)*d/fy  Z=d
// Publishes a labelled PointCloud2 (/objects/clusters) with XYZ + label=obj_id.

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <cv_bridge/cv_bridge.h>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <opencv2/opencv.hpp>

#include <cmath>
#include <memory>
#include <string>

class DepthProjection : public rclcpp::Node
{
  using DetMsg   = vision_msgs::msg::Detection2DArray;
  using ImgMsg   = sensor_msgs::msg::Image;
  using InfoMsg  = sensor_msgs::msg::CameraInfo;
  using SyncPolicy = message_filters::sync_policies::ApproximateTime<
    DetMsg, ImgMsg, InfoMsg, ImgMsg>;

public:
  DepthProjection()
  : Node("depth_projection")
  {
    // Use default (RELIABLE) QoS — matches segmentation_provider and bag
    det_sub_.subscribe(this, "/detections/objects_2d");
    depth_sub_.subscribe(this, "/camera/aligned_depth/image_raw");
    info_sub_.subscribe(this, "/camera/camera_info");
    seg_sub_.subscribe(this, "/ground_truth/segmentation");

    sync_ = std::make_shared<message_filters::Synchronizer<SyncPolicy>>(
      SyncPolicy(20), det_sub_, depth_sub_, info_sub_, seg_sub_);
    sync_->registerCallback(&DepthProjection::onSync, this);

    pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/objects/clusters", 10);

    RCLCPP_INFO(get_logger(), "depth_projection ready");
  }

private:
  void onSync(
    const DetMsg::ConstSharedPtr & dets,
    const ImgMsg::ConstSharedPtr & depth_msg,
    const InfoMsg::ConstSharedPtr & info,
    const ImgMsg::ConstSharedPtr & seg_msg)
  {
    if (dets->detections.empty()) {
      return;
    }

    // ── Camera intrinsics ─────────────────────────────────────────────────
    const double fx = info->k[0], fy = info->k[4];
    const double cx = info->k[2], cy = info->k[5];

    // ── Depth image (32FC1 = float metres) ────────────────────────────────
    cv_bridge::CvImageConstPtr cv_depth;
    try {
      cv_depth = cv_bridge::toCvShare(depth_msg, "32FC1");
    } catch (const cv_bridge::Exception & e) {
      RCLCPP_ERROR(get_logger(), "cv_bridge depth: %s", e.what());
      return;
    }
    const cv::Mat & D = cv_depth->image;

    // ── Segmentation image (mono16, pixel = obj_id) ───────────────────────
    cv_bridge::CvImageConstPtr cv_seg;
    try {
      cv_seg = cv_bridge::toCvShare(seg_msg, "mono16");
    } catch (const cv_bridge::Exception & e) {
      RCLCPP_ERROR(get_logger(), "cv_bridge seg: %s", e.what());
      return;
    }
    const cv::Mat & S = cv_seg->image;  // CV_16U

    // ── Build labelled point cloud (XYZ + label = obj_id) ─────────────────
    pcl::PointCloud<pcl::PointXYZL> cloud;
    cloud.header.frame_id = depth_msg->header.frame_id;

    for (const auto & det : dets->detections) {
      if (det.results.empty()) {
        continue;
      }

      const uint32_t obj_id =
        static_cast<uint32_t>(std::stoul(det.results[0].hypothesis.class_id));

      if (S.rows != D.rows || S.cols != D.cols) {
        RCLCPP_WARN(get_logger(),
          "Seg size %dx%d != depth size %dx%d — skipping obj %u",
          S.cols, S.rows, D.cols, D.rows, obj_id);
        continue;
      }

      // ── Back-project masked depth pixels ──────────────────────────────
      for (int r = 0; r < S.rows; ++r) {
        const uint16_t * srow = S.ptr<uint16_t>(r);
        const float    * drow = D.ptr<float>(r);
        for (int c = 0; c < S.cols; ++c) {
          if (srow[c] != static_cast<uint16_t>(obj_id)) {
            continue;
          }
          const float d = drow[c];
          if (!std::isfinite(d) || d <= 0.0f) {
            continue;
          }
          pcl::PointXYZL pt;
          pt.x     = static_cast<float>((c - cx) * d / fx);
          pt.y     = static_cast<float>((r - cy) * d / fy);
          pt.z     = d;
          pt.label = obj_id;
          cloud.push_back(pt);
        }
      }
    }

    // ── Publish ───────────────────────────────────────────────────────────
    sensor_msgs::msg::PointCloud2 out;
    pcl::toROSMsg(cloud, out);
    out.header = depth_msg->header;
    pub_->publish(out);

    RCLCPP_DEBUG(get_logger(),
      "Published cloud: %zu points, %zu objects",
      cloud.size(), dets->detections.size());
  }

  message_filters::Subscriber<DetMsg>  det_sub_;
  message_filters::Subscriber<ImgMsg>  depth_sub_;
  message_filters::Subscriber<InfoMsg> info_sub_;
  message_filters::Subscriber<ImgMsg>  seg_sub_;
  std::shared_ptr<message_filters::Synchronizer<SyncPolicy>> sync_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_;
};

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<DepthProjection>());
  rclcpp::shutdown();
  return 0;
}
