"""Tidy: find the pen on the desk, pick it up and drop it into the pen holder, pushing along the rail as
needed. The driver and host/detector_server.py have to be running.

    ros2 run goi_control tidy

The same as `fetch --pick pen --into holder`. The holder's rim height is in fetch.yaml
(containers), and what the detector is asked for in names.
"""
import rclpy
from arm_driver.arm import Abort

from goi_control.fetch import Fetch


def main():
    rclpy.init()
    node = rclpy.create_node('tidy')
    try:
        Fetch(node, 'pen').run(into='holder')
    except Abort as e:
        node.get_logger().error(str(e))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
