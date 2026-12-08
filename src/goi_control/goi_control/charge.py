"""Charge: find the AirPods case, pick it up and set it down on the wireless charger, pushing
along the rail as needed. The driver and host/detector_server.py have to be running.

    ros2 run goi_control charge

The same as `fetch --pick airpods --onto charger`: what the two look like and how big the case is
are in fetch.yaml (things, names, containers).
"""
import rclpy
from arm_driver.arm import Abort

from goi_control.fetch import Fetch


def main():
    rclpy.init()
    node = rclpy.create_node('charge')
    try:
        Fetch(node, 'airpods').run(onto='charger')
    except Abort as e:
        node.get_logger().error(str(e))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
