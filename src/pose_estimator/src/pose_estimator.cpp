// Node 3: pose_estimator
// Loads YCB-V .ply mesh models at startup (lazy, on first encounter of obj_id).
// For each incoming labelled PointCloud2:
//   1. Segment by label (obj_id)
//   2. Voxel-grid downsample + statistical outlier removal
//   3. ICP: source = model (object frame, metres), target = sensor cluster (camera frame)
//   4. Publish geometry_msgs/PoseArray and broadcast TF transforms
//
// Model filenames: <model_dir>/obj_<obj_id:06d>.ply  (YCB-V BOP convention)
// Models are in millimetres — converted to metres on load.

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/registration/icp.h>
#include <pcl/io/ply_io.h>
#include <pcl/common/centroid.h>

#include <map>
#include <memory>
#include <string>
#include <cstdio>

class PoseEstimator : public rclcpp::Node
{
public:
  PoseEstimator()
  : Node("pose_estimator")
  {
    declare_parameter("model_dir", "/home/ros/data/ycbv/models");
    model_dir_ = get_parameter("model_dir").as_string();

    sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      "/objects/clusters", 10,
      std::bind(&PoseEstimator::onCloud, this, std::placeholders::_1));

    pub_ = create_publisher<geometry_msgs::msg::PoseArray>("/objects/poses", 10);
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

    RCLCPP_INFO(get_logger(), "pose_estimator ready (model_dir: %s)", model_dir_.c_str());
  }

private:
  // ── Model loading ─────────────────────────────────────────────────────────
  pcl::PointCloud<pcl::PointXYZ>::Ptr loadModel(uint32_t obj_id)
  {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "obj_%06u.ply", obj_id);
    const std::string path = model_dir_ + "/" + buf;

    auto model = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
    if (pcl::io::loadPLYFile<pcl::PointXYZ>(path, *model) < 0 || model->empty()) {
      RCLCPP_ERROR(get_logger(), "Failed to load: %s", path.c_str());
      return nullptr;
    }

    // YCB-V models are in millimetres → convert to metres
    for (auto & pt : *model) {
      pt.x /= 1000.0f;
      pt.y /= 1000.0f;
      pt.z /= 1000.0f;
    }

    // Downsample model once at load time (5 mm voxels)
    pcl::VoxelGrid<pcl::PointXYZ> vg;
    vg.setLeafSize(0.005f, 0.005f, 0.005f);
    vg.setInputCloud(model);
    auto ds = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
    vg.filter(*ds);

    RCLCPP_INFO(get_logger(),
      "Loaded model %s → %zu pts (after voxel %zu→%zu)",
      buf, ds->size(), model->size(), ds->size());
    return ds;
  }

  pcl::PointCloud<pcl::PointXYZ>::Ptr getModel(uint32_t obj_id)
  {
    auto it = models_.find(obj_id);
    if (it != models_.end()) {
      return it->second;
    }
    auto m = loadModel(obj_id);
    if (m) {
      models_[obj_id] = m;
    }
    return m;
  }

  // ── Main callback ─────────────────────────────────────────────────────────
  void onCloud(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
  {
    // Convert ROS PointCloud2 → PCL labelled cloud
    pcl::PointCloud<pcl::PointXYZL> labeled;
    pcl::fromROSMsg(*msg, labeled);
    if (labeled.empty()) {
      return;
    }

    // Segment by label (obj_id)
    std::map<uint32_t, pcl::PointCloud<pcl::PointXYZ>::Ptr> segments;
    for (const auto & pt : labeled) {
      auto & seg = segments[pt.label];
      if (!seg) {
        seg = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
      }
      seg->push_back({pt.x, pt.y, pt.z});
    }

    geometry_msgs::msg::PoseArray poses;
    poses.header = msg->header;

    for (auto & [obj_id, seg] : segments) {
      auto model = getModel(obj_id);
      if (!model || model->empty()) {
        continue;
      }

      // ── Filter sensor cluster ─────────────────────────────────────────
      // Voxel downsample
      pcl::VoxelGrid<pcl::PointXYZ> vg;
      vg.setLeafSize(0.005f, 0.005f, 0.005f);
      vg.setInputCloud(seg);
      auto seg_ds = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
      vg.filter(*seg_ds);

      if (seg_ds->size() < 10) {
        RCLCPP_WARN(get_logger(), "obj %u: too few points after voxel (%zu)", obj_id, seg_ds->size());
        continue;
      }

      // Statistical outlier removal
      pcl::StatisticalOutlierRemoval<pcl::PointXYZ> sor;
      sor.setMeanK(20);
      sor.setStddevMulThresh(1.0);
      sor.setInputCloud(seg_ds);
      auto seg_clean = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
      sor.filter(*seg_clean);

      if (seg_clean->size() < 10) {
        RCLCPP_WARN(get_logger(), "obj %u: too few points after SOR (%zu)", obj_id, seg_clean->size());
        continue;
      }

      // ── Centroid-based initial alignment ─────────────────────────────
      // source = model (object frame), target = sensor cluster (camera frame)
      Eigen::Vector4f model_centroid, sensor_centroid;
      pcl::compute3DCentroid(*model, model_centroid);
      pcl::compute3DCentroid(*seg_clean, sensor_centroid);

      Eigen::Matrix4f init_guess = Eigen::Matrix4f::Identity();
      init_guess(0, 3) = sensor_centroid(0) - model_centroid(0);
      init_guess(1, 3) = sensor_centroid(1) - model_centroid(1);
      init_guess(2, 3) = sensor_centroid(2) - model_centroid(2);

      // ── ICP ───────────────────────────────────────────────────────────
      pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
      icp.setMaximumIterations(50);
      icp.setMaxCorrespondenceDistance(0.05);
      icp.setTransformationEpsilon(1e-6);
      icp.setEuclideanFitnessEpsilon(1e-6);
      icp.setInputSource(model);
      icp.setInputTarget(seg_clean);

      pcl::PointCloud<pcl::PointXYZ> aligned;
      icp.align(aligned, init_guess);

      if (!icp.hasConverged()) {
        RCLCPP_WARN(get_logger(), "obj %u: ICP did not converge", obj_id);
        continue;
      }

      // T maps model → camera frame = object pose in camera frame
      const Eigen::Matrix4f T = icp.getFinalTransformation();

      // ── Build pose ────────────────────────────────────────────────────
      geometry_msgs::msg::Pose pose;
      pose.position.x = T(0, 3);
      pose.position.y = T(1, 3);
      pose.position.z = T(2, 3);

      tf2::Matrix3x3 rot(
        T(0, 0), T(0, 1), T(0, 2),
        T(1, 0), T(1, 1), T(1, 2),
        T(2, 0), T(2, 1), T(2, 2));
      tf2::Quaternion q;
      rot.getRotation(q);
      q.normalize();
      pose.orientation.x = q.x();
      pose.orientation.y = q.y();
      pose.orientation.z = q.z();
      pose.orientation.w = q.w();

      poses.poses.push_back(pose);

      // ── Broadcast TF: camera_frame → object_<obj_id> ─────────────────
      geometry_msgs::msg::TransformStamped tf;
      tf.header           = msg->header;
      tf.child_frame_id   = "object_" + std::to_string(obj_id);
      tf.transform.translation.x = pose.position.x;
      tf.transform.translation.y = pose.position.y;
      tf.transform.translation.z = pose.position.z;
      tf.transform.rotation      = pose.orientation;
      tf_broadcaster_->sendTransform(tf);

      RCLCPP_INFO(get_logger(),
        "obj %u: ICP fitness=%.4f  t=(%.3f, %.3f, %.3f)",
        obj_id, icp.getFitnessScore(), T(0, 3), T(1, 3), T(2, 3));
    }

    pub_->publish(poses);
  }

  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr pub_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;

  std::map<uint32_t, pcl::PointCloud<pcl::PointXYZ>::Ptr> models_;
  std::string model_dir_;
};

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<PoseEstimator>());
  rclcpp::shutdown();
  return 0;
}
