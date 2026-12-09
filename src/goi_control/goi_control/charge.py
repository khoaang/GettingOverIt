"""Charge: find the AirPods case, pick it up and set it down on the wireless charger, pushing
along the rail as needed. The driver and host/detector_server.py have to be running.

    ros2 run goi_control charge

The same as `fetch --pick airpods --onto charger`: what the two look like and how big the case is
are in fetch.yaml (things, names, containers). Once it charges, the arm raises its fist and snaps the gripper
(`dance: false` in fetch.yaml for none).
"""
import math

import rclpy
from arm_driver.arm import Abort, GRIPPER_CLOSED, GRIPPER_OPEN

from goi_control.fetch import Fetch


def dance_moves(base):
    """Joint moves (ms, joints) for a proud gesture where it stands, facing `base` (rad): the arm
    shoots straight up, fist closed, and snaps the gripper open and shut three times. The hand
    stays high, clear of the desk and of what was just set down."""
    D = math.radians
    turn = max(-D(80), min(D(80), base))

    def at(grip, ms):
        return ms, dict(base=turn, shoulder=D(-10), elbow=D(-40), wrist_pitch=D(20), wrist_roll=0.0,
                        gripper=grip)

    return [at(GRIPPER_CLOSED, 700)] + [at(g, 200) for _ in range(3) for g in (GRIPPER_OPEN, GRIPPER_CLOSED)]


def dance(arm):
    arm.close_gripper(300)
    for ms, joints in dance_moves(arm.commanded.get('base', arm.joints.get('base', 0.0))):
        arm.move(ms, **joints)
    arm.wait(0.6)
    arm.to_rest()


def main():
    rclpy.init()
    node = rclpy.create_node('charge')
    try:
        fetch = Fetch(node, 'airpods')
        fetch.run(onto='charger')
        if fetch.cfg.get('dance', True):
            dance(fetch.arm)
    except Abort as e:
        node.get_logger().error(str(e))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
