"""Everything that runs in the ROS container: driver, camera, localization, perception,
locomotion, manipulation and the task planner.

    ros2 launch goi_bringup robot.launch.py [driver:=false] [planner:=false]

The YOLO detector runs on the host (host/detector_server.py); perception just polls it.
During bring-up it's often easier to run nodes one by one in separate terminals (README).
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    cfg = lambda name: PathJoinSubstitution([FindPackageShare('goi_bringup'), 'config', name])  # noqa: E731
    on = lambda arg: IfCondition(LaunchConfiguration(arg))  # noqa: E731
    params = cfg('nodes.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('driver', default_value='true'),
        DeclareLaunchArgument('camera', default_value='true'),
        DeclareLaunchArgument('planner', default_value='true'),
        Node(package='arm_driver', executable='driver_node', name='arm_driver',
             parameters=[cfg('driver.yaml')], output='screen', condition=on('driver')),
        Node(package='goi_perception', executable='camera_node', name='camera',
             output='screen', condition=on('camera')),
        Node(package='goi_perception', executable='localization_node', name='localization',
             parameters=[params], output='screen'),
        Node(package='goi_perception', executable='perception_node', name='perception',
             parameters=[params], output='screen'),
        Node(package='goi_control', executable='locomotion_node', name='locomotion',
             parameters=[params], output='screen'),
        Node(package='goi_control', executable='manipulation_node', name='manipulation',
             parameters=[params], output='screen'),
        Node(package='goi_control', executable='task_planner', name='task_planner',
             parameters=[params], output='screen', condition=on('planner')),
    ])
