#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <vision_msgs/msg/detection2_d.hpp>
#include <vision_msgs/msg/object_hypothesis_with_pose.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <memory>
#include <vector>
#include <string>
#include <fstream>
#include <algorithm>

class YoloDetector : public rclcpp::Node {
public:
    YoloDetector() : Node("yolo_detector") {
        // Declare parameters
        this->declare_parameter<std::string>("model_path", "models/yolo_detector.onnx");
        this->declare_parameter<double>("confidence_threshold", 0.5);
        this->declare_parameter<double>("nms_threshold", 0.45);
        this->declare_parameter<int>("input_size", 640);
        this->declare_parameter<std::string>("class_names_file", "config/classes.txt");

        // Get parameters
        model_path_ = this->get_parameter("model_path").as_string();
        conf_thresh_ = this->get_parameter("confidence_threshold").as_double();
        nms_thresh_ = this->get_parameter("nms_threshold").as_double();
        input_size_ = this->get_parameter("input_size").as_int();
        std::string class_names_file = this->get_parameter("class_names_file").as_string();

        load_classes(class_names_file);
        init_onnx();

        // QoS for image subscriber
        auto sensor_qos = rclcpp::SensorDataQoS();
        // QoS for publisher
        auto pub_qos = rclcpp::QoS(10);

        sub_image_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/camera/color/image_raw", sensor_qos,
            std::bind(&YoloDetector::image_callback, this, std::placeholders::_1)
        );

        pub_detections_ = this->create_publisher<vision_msgs::msg::Detection2DArray>(
            "/detections/2d", pub_qos
        );

        RCLCPP_INFO(this->get_logger(), "YoloDetector node initialized.");
    }

private:
    void load_classes(const std::string& file_path) {
        std::ifstream file(file_path);
        if (!file.is_open()) {
            RCLCPP_WARN(this->get_logger(), "Failed to open class names file: %s. Using default names.", file_path.c_str());
            return;
        }
        std::string line;
        while (std::getline(file, line)) {
            if (!line.empty()) {
                class_names_.push_back(line);
            }
        }
    }

    void init_onnx() {
        try {
            env_ = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "yolo_detector");
            Ort::SessionOptions session_options;
            session_options.SetIntraOpNumThreads(4);
            session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

            session_ = std::make_unique<Ort::Session>(env_, model_path_.c_str(), session_options);

            Ort::AllocatorWithDefaultOptions allocator;
            
            auto input_name_ptr = session_->GetInputNameAllocated(0, allocator);
            input_node_name_ = input_name_ptr.get();
            
            auto output_name_ptr = session_->GetOutputNameAllocated(0, allocator);
            output_node_name_ = output_name_ptr.get();

            RCLCPP_INFO(this->get_logger(), "ONNX model loaded successfully: %s", model_path_.c_str());
        } catch (const Ort::Exception& e) {
            RCLCPP_ERROR(this->get_logger(), "Failed to load ONNX model: %s", e.what());
        }
    }

    void image_callback(const sensor_msgs::msg::Image::SharedPtr msg) {
        if (!session_) {
            auto empty_msg = std::make_unique<vision_msgs::msg::Detection2DArray>();
            empty_msg->header = msg->header;
            pub_detections_->publish(std::move(empty_msg));
            return;
        }

        cv_bridge::CvImagePtr cv_ptr;
        try {
            cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
        } catch (cv_bridge::Exception& e) {
            RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
            return;
        }

        cv::Mat img = cv_ptr->image;
        int orig_height = img.rows;
        int orig_width = img.cols;

        cv::Mat resized_img;
        cv::resize(img, resized_img, cv::Size(input_size_, input_size_));
        cv::cvtColor(resized_img, resized_img, cv::COLOR_BGR2RGB);
        resized_img.convertTo(resized_img, CV_32FC3, 1.0 / 255.0);

        std::vector<cv::Mat> chw;
        cv::split(resized_img, chw);
        std::vector<float> input_tensor_values;
        input_tensor_values.reserve(3 * input_size_ * input_size_);
        for (int i = 0; i < 3; ++i) {
            input_tensor_values.insert(input_tensor_values.end(), (float*)chw[i].data, (float*)chw[i].data + input_size_ * input_size_);
        }

        std::vector<int64_t> input_shape = {1, 3, input_size_, input_size_};
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info, input_tensor_values.data(), input_tensor_values.size(), input_shape.data(), input_shape.size());

        const char* input_names[] = {input_node_name_.c_str()};
        const char* output_names[] = {output_node_name_.c_str()};

        auto output_tensors = session_->Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);

        float* output_data = output_tensors[0].GetTensorMutableData<float>();
        auto output_info = output_tensors[0].GetTensorTypeAndShapeInfo();
        auto output_shape = output_info.GetShape();
        
        int dimensions = output_shape[1];
        int num_anchors = output_shape[2];

        std::vector<cv::Rect> boxes;
        std::vector<float> confidences;
        std::vector<int> class_ids;

        float x_factor = static_cast<float>(orig_width) / input_size_;
        float y_factor = static_cast<float>(orig_height) / input_size_;

        cv::Mat output_mat(dimensions, num_anchors, CV_32F, output_data);
        output_mat = output_mat.t();

        for (int i = 0; i < num_anchors; ++i) {
            float* row_ptr = output_mat.ptr<float>(i);
            float* classes_scores = row_ptr + 4;
            cv::Mat scores(1, dimensions - 4, CV_32F, classes_scores);
            cv::Point class_id_point;
            double max_class_score;
            cv::minMaxLoc(scores, 0, &max_class_score, 0, &class_id_point);

            if (max_class_score > conf_thresh_) {
                float x = row_ptr[0];
                float y = row_ptr[1];
                float w = row_ptr[2];
                float h = row_ptr[3];

                int left = int((x - 0.5 * w) * x_factor);
                int top = int((y - 0.5 * h) * y_factor);
                int width = int(w * x_factor);
                int height = int(h * y_factor);

                boxes.emplace_back(left, top, width, height);
                confidences.push_back(max_class_score);
                class_ids.push_back(class_id_point.x);
            }
        }

        std::vector<int> nms_indices;
        cv::dnn::NMSBoxes(boxes, confidences, conf_thresh_, nms_thresh_, nms_indices);

        auto det_msg = std::make_unique<vision_msgs::msg::Detection2DArray>();
        det_msg->header = msg->header;

        for (int idx : nms_indices) {
            vision_msgs::msg::Detection2D det;
            det.header = msg->header;
            
            det.bbox.center.position.x = boxes[idx].x + boxes[idx].width / 2.0;
            det.bbox.center.position.y = boxes[idx].y + boxes[idx].height / 2.0;
            det.bbox.size_x = boxes[idx].width;
            det.bbox.size_y = boxes[idx].height;

            vision_msgs::msg::ObjectHypothesisWithPose hyp;
            int class_id = class_ids[idx];
            if (class_id >= 0 && class_id < class_names_.size()) {
                hyp.hypothesis.class_id = class_names_[class_id];
            } else {
                hyp.hypothesis.class_id = std::to_string(class_id);
            }
            hyp.hypothesis.score = confidences[idx];
            
            det.results.push_back(hyp);
            det_msg->detections.push_back(det);
        }

        pub_detections_->publish(std::move(det_msg));
    }

    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_image_;
    rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_detections_;

    std::string model_path_;
    double conf_thresh_;
    double nms_thresh_;
    int input_size_;
    std::vector<std::string> class_names_;

    Ort::Env env_{nullptr};
    std::unique_ptr<Ort::Session> session_;
    std::string input_node_name_;
    std::string output_node_name_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<YoloDetector>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
