"""Manipulation: pick and place at desk-frame points, from wherever the base is on the rail.

Action servers (goi_interfaces/action/Pick, Place):
    ros2 action send_goal --feedback /pick  goi_interfaces/action/Pick  "{target: {x: 0.2, y: 0.05, z: 0.02}}"
    ros2 action send_goal --feedback /place goi_interfaces/action/Place "{target: {x: 0.2, y: -0.1, z: 0.0}}"

Targets are transformed into the base frame with the latest base_pose (localization), so the
arm should be parked and the tag visible when a goal arrives. The grasp is the steepest pitch
that reaches (reachability.reachable), approached along the gripper axis from `backoff` away.

TODO: per-object grasp depth, slip check after lifting, K210 grasp refinement.
"""
import math
import time

import rclpy
from arm_driver.arm import Abort, Arm, polar
from arm_driver.reachability import ik_fenced, reachable
from geometry_msgs.msg import PoseStamped
from goi_interfaces.action import Pick, Place
from goi_perception.localization_node import yaw_of
from goi_perception.rail import desk_to_base
from rclpy.action import ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

GENTLE_CLOSE = 0.33    # an empty gripper ends up about here (fingers meet at ~0.34 rad, measured)
MISS_MARGIN = 0.06     # contact this close to GENTLE_CLOSE = nothing between the fingers
SQUEEZE = 0.12         # rad past first contact, for grip


class Manipulation(Node):
    def __init__(self):
        super().__init__('manipulation')
        for name, default in [('backoff', 0.04), ('lift', 0.06), ('release_gap', 0.01), ('pose_max_age', 1.5)]:
            self.declare_parameter(name, default)
        self.p = lambda name: self.get_parameter(name).value  # noqa: E731
        group = ReentrantCallbackGroup()
        self.arm = Arm(self)
        self.base_pose, self.base_at = None, 0.0
        self.held_z = None   # grasp height above the object's bottom, for placing
        self.create_subscription(PoseStamped, 'base_pose', self.on_base, 10, callback_group=group)
        self.servers = [ActionServer(self, Pick, 'pick', self.run(self.pick, Pick), callback_group=group),
                        ActionServer(self, Place, 'place', self.run(self.place, Place), callback_group=group)]

    def destroy_node(self):
        for server in self.servers:   # Foxy: otherwise ActionServer.__del__ fails after the node is gone
            server.destroy()
        super().destroy_node()

    def on_base(self, msg):
        self.base_pose, self.base_at = yaw_of(msg), time.monotonic()

    def to_base(self, p):
        if self.base_pose is None or time.monotonic() - self.base_at > self.p('pose_max_age'):
            raise Abort('no recent base_pose (localization running? base tag visible?)')
        return desk_to_base((p.x, p.y, p.z), self.base_pose)

    def run(self, fn, action):
        def execute(goal_handle):
            result = action.Result()
            stage = lambda text: goal_handle.publish_feedback(action.Feedback(stage=text))  # noqa: E731
            try:
                self.arm.wait_for_joints()
                fn(goal_handle.request.target, stage)
                result.success, result.message = True, 'done'
                goal_handle.succeed()
            except Abort as e:
                result.success, result.message = False, str(e)
                self.get_logger().error(f'{action.__name__}: {e}')
                goal_handle.abort()
            return result
        return execute

    def plan(self, x, y, z, what):
        pitch = reachable(x, y, z)
        if pitch is None:
            raise Abort(f'{what} at base-frame ({x*100:.1f}, {y*100:.1f}, {z*100:.1f}) cm is out of reach')
        for pose, name in ((polar(x, y, z, pitch, self.p('backoff')), 'approach'),
                           (polar(x, y, z + self.p('lift'), pitch), 'lift')):
            r, yaw, zz, p = pose
            if ik_fenced(r * math.cos(yaw), r * math.sin(yaw), zz, p) is None:
                raise Abort(f'{what}: {name} pose out of reach')
        return pitch

    def pick(self, target, stage):
        x, y, z = self.to_base(target)
        pitch = self.plan(x, y, z, 'object')
        stage('approach')
        self.arm.open_gripper()
        self.arm.transfer(polar(x, y, z, pitch, self.p('backoff')))
        self.arm.go(polar(x, y, z, pitch), 800, exact_pitch=True)
        stage('grasp')
        self.arm.close_gripper(position=GENTLE_CLOSE)
        self.arm.wait(0.4)
        contact = self.arm.joints.get('gripper', GENTLE_CLOSE)
        if contact > GENTLE_CLOSE - MISS_MARGIN:
            self.arm.open_gripper()
            self.arm.go(polar(x, y, z, pitch, self.p('backoff')), 600)
            self.arm.to_rest()
            raise Abort(f'gripper closed on nothing (at {contact:.2f} rad)')
        self.arm.close_gripper(ms=300, position=contact + SQUEEZE)
        stage('lift')
        self.arm.go(polar(x, y, z + self.p('lift'), pitch), 700)
        self.arm.to_rest()
        self.held_z = target.z

    def place(self, target, stage):
        if self.held_z is None:
            raise Abort('not holding anything (pick first)')
        x, y, z = self.to_base(target)
        z += self.held_z + self.p('release_gap')
        pitch = self.plan(x, y, z, 'place target')
        stage('carry')
        self.arm.transfer(polar(x, y, z + self.p('lift'), pitch))
        self.arm.go(polar(x, y, z, pitch), 800, exact_pitch=True)
        stage('release')
        self.arm.open_gripper()
        self.held_z = None
        self.arm.go(polar(x, y, z, pitch, self.p('backoff')), 600)
        self.arm.to_rest()


def main(args=None):
    rclpy.init(args=args)
    node = Manipulation()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
