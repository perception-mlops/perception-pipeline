#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from vision_msgs.msg import Detection2DArray
from cv_bridge import CvBridge
import cv2
import json
import os
import subprocess

class ConfidenceMonitorNode(Node):
    def __init__(self):
        super().__init__('confidence_monitor')
        
        self.declare_parameter('confidence_threshold', 0.6)
        self.declare_parameter('buffer_dir', '/tmp/hard_frames')
        self.declare_parameter('max_buffer_size', 500)
        self.declare_parameter('push_interval_sec', 3600)
        
        self.conf_thresh = self.get_parameter('confidence_threshold').value
        self.buffer_dir = self.get_parameter('buffer_dir').value
        self.max_buffer_size = self.get_parameter('max_buffer_size').value
        self.push_interval = float(self.get_parameter('push_interval_sec').value)
        
        os.makedirs(self.buffer_dir, exist_ok=True)
        
        self.bridge = CvBridge()
        
        self.total_frames = 0
        self.hard_frames = 0
        self.push_count = 0
        self.unpushed_frames = 0
        
        self.latest_rgb = None
        self.latest_depth = None
        self.latest_info = None
        
        self.create_subscription(Image, '/camera/color/image_raw', self.rgb_cb, 10)
        self.create_subscription(Image, '/camera/aligned_depth/image_raw', self.depth_cb, 10)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.info_cb, 10)
        self.create_subscription(Detection2DArray, '/detections/2d', self.det_cb, 10)
        
        self.timer = self.create_timer(self.push_interval, self.push_timer_callback)
        self.get_logger().info('Confidence Monitor Node started.')

    def rgb_cb(self, msg):
        self.latest_rgb = msg

    def depth_cb(self, msg):
        self.latest_depth = msg

    def info_cb(self, msg):
        self.latest_info = msg
        
    def det_cb(self, msg):
        self.total_frames += 1
        
        if self.latest_rgb is None or self.latest_depth is None or self.latest_info is None:
            return
            
        hard_frame = False
        for det in msg.detections:
            for res in det.results:
                if res.hypothesis.score < self.conf_thresh:
                    hard_frame = True
                    break
            if hard_frame:
                break
                
        if hard_frame:
            self.hard_frames += 1
            self.unpushed_frames += 1
            self.save_hard_frame(msg, self.latest_rgb, self.latest_depth, self.latest_info)
            
            if self.unpushed_frames >= self.max_buffer_size:
                self.push_to_git()
                
    def save_hard_frame(self, det_msg, rgb_msg, depth_msg, info_msg):
        try:
            ts_ns = det_msg.header.stamp.sec * 1000000000 + det_msg.header.stamp.nanosec
            
            # Save RGB
            cv_rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
            cv2.imwrite(os.path.join(self.buffer_dir, f"{ts_ns}_rgb.png"), cv_rgb)
            
            # Save Depth
            cv_depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='16UC1')
            cv2.imwrite(os.path.join(self.buffer_dir, f"{ts_ns}_depth.png"), cv_depth)
            
            # Save Info and Detections
            meta = {
                'camera_info': {
                    'height': info_msg.height,
                    'width': info_msg.width,
                    'distortion_model': info_msg.distortion_model,
                    'd': list(info_msg.d),
                    'k': list(info_msg.k),
                    'r': list(info_msg.r),
                    'p': list(info_msg.p)
                },
                'detections': []
            }
            
            for det in det_msg.detections:
                bbox = det.bbox
                for res in det.results:
                    meta['detections'].append({
                        'class_id': res.hypothesis.class_id,
                        'score': res.hypothesis.score,
                        'center_x': bbox.center.position.x,
                        'center_y': bbox.center.position.y,
                        'size_x': bbox.size_x,
                        'size_y': bbox.size_y
                    })
                    
            with open(os.path.join(self.buffer_dir, f"{ts_ns}_meta.json"), 'w') as f:
                json.dump(meta, f, indent=2)
                
            self.get_logger().info(f"Saved hard frame {ts_ns} (Score < {self.conf_thresh})")
            
        except Exception as e:
            self.get_logger().error(f"Error saving hard frame: {e}")
            
    def push_timer_callback(self):
        if self.unpushed_frames > 0:
            self.push_to_git()
            
    def push_to_git(self):
        self.get_logger().info(f"Pushing {self.unpushed_frames} hard frames to git...")
        try:
            subprocess.run("git add data/ && git commit -m 'Auto-push hard frames' && git push origin data", 
                           shell=True, check=True)
            self.push_count += 1
            self.unpushed_frames = 0
            self.get_logger().info(f"Stats - Total frames: {self.total_frames}, Hard frames: {self.hard_frames}, Pushes: {self.push_count}")
        except subprocess.CalledProcessError as e:
            self.get_logger().error(f"Git push failed: {e}")

def main(args=None):
    rclpy.init(args=args)
    node = ConfidenceMonitorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
