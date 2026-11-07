"""Where is the carriage? AprilTag on the base plate -> base pose in the desk frame.

Publishes
  base_pose      geometry_msgs/PoseStamped  base in the desk frame (frame_id "desk")
  rail_position  std_msgs/Float64           s along the rail (m), see rail.yaml
  tf             desk -> base

Frames come from camera_node over HTTP (/frame.jpg): ROS images don't reliably cross between
terminals/sessions. The tag must be visible, so take readings with the arm parked (Arm.to_rest);
while it's hidden nothing is published, and consumers should check the message age.

Uses CameraModel.track_base: the tag's pose in the base frame was recorded by calibrate.py, and
the camera must not have moved since. TODO(team): fixed reference tags on the desk to detect /
correct camera motion.
"""
import json
import math
import urllib.request

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.node import Node
from std_msgs.msg import Float64
from tf2_ros import TransformBroadcaster

from goi_perception.camera_model import CameraModel
from goi_perception.rail import Rail, config_path


def fetch_frame(url, timeout=2.0):
    data = urllib.request.urlopen(url, timeout=timeout).read()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def post_overlay(frame_url, layer, annotations, ttl=1.0):
    """Draw into camera_node's live view (best effort)."""
    url = frame_url.replace('/frame.jpg', f'/annotations?layer={layer}&ttl={ttl}')
    req = urllib.request.Request(url, data=json.dumps(annotations).encode(),
                                 headers={'Content-Type': 'application/json'})
    try:
        urllib.request.urlopen(req, timeout=0.5).read()
    except OSError:
        pass


class Localization(Node):
    def __init__(self):
        super().__init__('localization')
        self.declare_parameter('frame_url', 'http://localhost:8080/frame.jpg')
        self.declare_parameter('rate', 5.0)
        self.declare_parameter('median_of', 3)
        self.declare_parameter('max_move', 1.2)
        self.url = self.get_parameter('frame_url').value
        self.cam = CameraModel(config_path('camera.yaml'))
        self.cam.set_base_offset(0.0, 0.0, 0.0)   # track_base answers in the calibrated (desk) frame
        self.rail = Rail()
        self.recent = []
        self.pose_pub = self.create_publisher(PoseStamped, 'base_pose', 10)
        self.s_pub = self.create_publisher(Float64, 'rail_position', 10)
        self.tf = TransformBroadcaster(self)
        self.create_timer(1.0 / self.get_parameter('rate').value, self.tick)

    def tick(self):
        try:
            img = fetch_frame(self.url)
        except OSError as e:
            self.get_logger().warn(f'no camera frame ({e}); is camera_node running?', throttle_duration_sec=10.0)
            return
        found = self.cam.track_base(img, max_move=self.get_parameter('max_move').value)
        self.cam.set_base_offset(0.0, 0.0, 0.0)   # track_base stores what it found; keep desk frame
        if found is None:
            self.recent.clear()
            return
        self.recent = (self.recent + [found])[-self.get_parameter('median_of').value:]
        x, y = (float(np.median([r[i] for r in self.recent])) for i in (0, 1))
        yaw = math.atan2(np.median([math.sin(r[2]) for r in self.recent]),
                         np.median([math.cos(r[2]) for r in self.recent]))
        s = self.rail.position(x, y)
        self.publish(x, y, yaw, s)
        post_overlay(self.url, 'localization', [{'type': 'text', 'xy': [30, 110],
                     'label': f'rail s = {s * 100:.1f} cm, yaw {math.degrees(yaw):+.1f} deg'}])

    def publish(self, x, y, yaw, s):
        stamp = self.get_clock().now().to_msg()
        msg = PoseStamped()
        msg.header.stamp, msg.header.frame_id = stamp, 'desk'
        msg.pose.position.x, msg.pose.position.y = x, y
        msg.pose.orientation.z, msg.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pose_pub.publish(msg)
        self.s_pub.publish(Float64(data=s))
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, 'desk', 'base'
        t.transform.translation.x, t.transform.translation.y = x, y
        t.transform.rotation = msg.pose.orientation
        self.tf.sendTransform(t)


def yaw_of(pose_msg):
    """PoseStamped (planar) -> (x, y, yaw), for subscribers."""
    q = pose_msg.pose.orientation
    return (pose_msg.pose.position.x, pose_msg.pose.position.y, 2 * math.atan2(q.z, q.w))


def main(args=None):
    rclpy.init(args=args)
    node = Localization()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
