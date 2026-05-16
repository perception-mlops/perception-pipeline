from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
import os

def generate_launch_description():
    config_dir = os.path.join(os.path.dirname(__file__), '..', 'config')
    
    return LaunchDescription([
        DeclareLaunchArgument('use_sim', default_value='false'),
        
        Node(package='realsense_node', executable='realsense_node',
             parameters=[os.path.join(config_dir, 'camera_params.yaml')]),
        Node(package='yolo_detector', executable='yolo_detector',
             parameters=[os.path.join(config_dir, 'yolo_params.yaml')]),
        Node(package='depth_projection', executable='depth_projection'),
        Node(package='pose_estimator', executable='pose_estimator',
             parameters=[os.path.join(config_dir, 'pose_params.yaml')]),
        Node(package='pose_visualizer', executable='pose_visualizer'),
        Node(package='confidence_monitor', executable='confidence_monitor_node',
             parameters=[{'confidence_threshold': 0.6}]),
    ])
