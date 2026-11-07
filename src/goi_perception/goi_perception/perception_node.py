"""Objects on the desk, in the desk frame.

Polls the host-side YOLO-World detector (host/detector_server.py, GET /detect) and back-projects
each box centre onto the plane z = object_z with the calibrated camera. Publishes
  object_poses   goi_interfaces/DetectedObjectArray   (frame_id "desk")

Why HTTP: YOLO needs a GPU PyTorch that doesn't run in the ROS Foxy container (Python 3.8), so
the detector lives on the host and this node just asks it.

TODO(team): end-effector (K210) close-range detection for grasp refinement; per-label heights
(one camera can't measure height, so object_z is a guess for everything).
"""
import json
import urllib.request

import rclpy
from goi_interfaces.msg import DetectedObject, DetectedObjectArray
from geometry_msgs.msg import Point
from rclpy.node import Node

from goi_perception.camera_model import CameraModel
from goi_perception.rail import config_path


class Perception(Node):
    def __init__(self):
        super().__init__('perception')
        self.declare_parameter('detector_url', 'http://localhost:8091/detect')
        self.declare_parameter('rate', 4.0)
        self.declare_parameter('min_conf', 0.25)
        self.declare_parameter('object_z', 0.02)
        self.cam = CameraModel(config_path('camera.yaml'))
        self.cam.set_base_offset(0.0, 0.0, 0.0)   # pixel_to_plane then answers in the desk frame
        self.pub = self.create_publisher(DetectedObjectArray, 'object_poses', 10)
        self.create_timer(1.0 / self.get_parameter('rate').value, self.tick)

    def tick(self):
        url = f"{self.get_parameter('detector_url').value}?conf={self.get_parameter('min_conf').value}"
        try:
            result = json.loads(urllib.request.urlopen(url, timeout=2.0).read())
        except (OSError, ValueError) as e:
            self.get_logger().warn(f'detector not answering ({e}); run host/detector_server.py on the host',
                                   throttle_duration_sec=10.0)
            return
        z = self.get_parameter('object_z').value
        msg = DetectedObjectArray()
        msg.header.stamp, msg.header.frame_id = self.get_clock().now().to_msg(), 'desk'
        for d in result.get('detections', []):
            x, y, _ = self.cam.pixel_to_plane(*d['center'], z)
            msg.objects.append(DetectedObject(label=d['label'], confidence=float(d['conf']),
                                              position=Point(x=float(x), y=float(y), z=float(z)),
                                              box_px=[float(v) for v in d['box']]))
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = Perception()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
