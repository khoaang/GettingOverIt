"""The arm driver, with its config. Opening the port resets the board and the arm homes.

    ros2 launch goi_bringup robot.launch.py
"""
from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    config = PathJoinSubstitution([FindPackageShare('goi_bringup'), 'config', 'driver.yaml'])
    return LaunchDescription([
        Node(package='arm_driver', executable='driver_node', name='arm_driver',
             parameters=[config], output='screen'),
    ])
