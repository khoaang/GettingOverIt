"""Charge: find the AirPods case, pick it up and set it down on the wireless charger, pushing
along the rail as needed. The driver and host/detector_server.py have to be running.

    ros2 run goi_control charge

The same as `fetch --pick airpods --onto charger`: what the two look like and how big the case is
are in fetch.yaml (things, names, containers). Once it charges, the arm raises its fist and pumps
it, snapping the gripper (`dance: false` in fetch.yaml for none).
"""
import math

import rclpy
from arm_driver import kinematics as k
from arm_driver.arm import Abort, GRIPPER_CLOSED, GRIPPER_OPEN

from goi_control.fetch import Fetch


def dance_moves(base):
    """Joint moves (ms, joints) for a proud gesture where it stands, facing `base` (rad): the arm
    shoots up, fist closed, then pumps it three times, dropping 3.5 cm as the gripper snaps open
    and rising as it shuts. The hand stays high, clear of the desk and of what was just set
    down. Fist up (80 deg) a little in front of the base: from 42 cm down to 38.5 cm the elbow
    goes from -41 to -81 deg; any lower runs into its limit."""
    turn = max(-math.radians(80), min(math.radians(80), base))

    def at(z, grip, ms):
        j = k.ik_exact(0.07, 0.0, z, math.radians(80))
        return ms, dict(j, base=turn, wrist_roll=0.0, gripper=grip)

    top, low = at(0.42, GRIPPER_CLOSED, 700), at(0.385, GRIPPER_OPEN, 300)
    return [top] + [m for _ in range(3) for m in (low, (300, top[1]))]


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
