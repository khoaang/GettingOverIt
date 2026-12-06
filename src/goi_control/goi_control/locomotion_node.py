"""Locomotion: move the carriage along the passive rail by pushing off the desk.

Action server  move_base  (goi_interfaces/action/MoveBase): repeats push strokes until
|rail_position - target| < tolerance, reading rail_position (localization) between strokes.

    ros2 action send_goal --feedback /move_base goi_interfaces/action/MoveBase "{target: 0.30}"
    ros2 run goi_control single_stroke --dist 0.03 [--dry-run]     # one open-loop stroke

Push stroke (all in the base frame, gripper closed as the pad):
  1. pad above a point ahead of the base, offset half a stroke toward the travel direction
  2. lower to desk_z - press (planted, pressing a little for traction)
  3. sweep the pad the other way by the stroke length: the pad can't slide, so the base rolls
  4. lift, park (so the camera sees the base tag), settle, measure

Every pose of a stroke is solved before the arm moves. Tune desk_z/press on the real rig first
(nodes.yaml): too deep stalls the servos (no current sensing), too shallow slips.
"""
import argparse
import math
import time

import rclpy
from arm_driver.arm import STEP_MS, Abort, Arm, polar
from arm_driver.reachability import ik_fenced
from geometry_msgs.msg import PoseStamped
from goi_interfaces.action import MoveBase
from goi_perception.localization_node import yaw_of
from goi_perception.rail import Rail
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Float64

from goi_control.planning import rail_dir_in_base
from goi_model.stroke import stroke_points

PAD_GRIPPER = 0.33    # fingers meet at about 19.5 deg (measured); together they form the pad


class Locomotion(Node):
    def __init__(self, spin=False):
        super().__init__('locomotion')
        for name, default in [('pad_r', 0.22), ('pad_pitch', -60.0), ('desk_z', 0.0), ('press', 0.005),
                              ('lift', 0.04), ('stroke_max', 0.05), ('stroke_ms', 1500), ('settle_s', 0.5),
                              ('tolerance', 0.01), ('max_strokes', 40), ('min_progress', 0.003),
                              ('pose_max_age', 1.5)]:
            self.declare_parameter(name, default)
        self.p = lambda name: self.get_parameter(name).value  # noqa: E731
        group = ReentrantCallbackGroup()
        self.arm = Arm(self, spin=spin)
        self.rail = Rail()
        self.s, self.s_at, self.s_count, self.yaw = None, 0.0, 0, 0.0
        self.create_subscription(Float64, 'rail_position', self.on_s, 10, callback_group=group)
        self.create_subscription(PoseStamped, 'base_pose', lambda m: setattr(self, 'yaw', yaw_of(m)[2]), 10,
                                 callback_group=group)
        self.server = ActionServer(self, MoveBase, 'move_base', self.execute, callback_group=group,
                                   cancel_callback=lambda _: CancelResponse.ACCEPT)

    def destroy_node(self):
        self.server.destroy()   # Foxy: otherwise ActionServer.__del__ fails after the node is gone
        super().destroy_node()

    def on_s(self, msg):
        self.s, self.s_at, self.s_count = msg.data, time.monotonic(), self.s_count + 1

    def position(self, fresh_msgs=3, timeout=3.0):
        """Rail position from readings that arrived after now (the arm should be parked)."""
        start, end = self.s_count, time.time() + timeout
        while self.s_count - start < fresh_msgs:
            if time.time() > end:
                return None
            self.arm.wait(0.05)
        return self.s

    # --- the primitive ----------------------------------------------------
    def plan_stroke(self, delta):
        pitch = math.radians(self.p('pad_pitch'))
        z_down = self.p('desk_z') - self.p('press')
        n = max(2, int(self.p('stroke_ms')) // STEP_MS)
        pts = stroke_points(delta, rail_dir_in_base(self.rail, self.yaw), self.p('pad_r'), n)
        for x, y in (pts[0], pts[-1]):
            for z in (z_down, self.p('desk_z') + self.p('lift')):
                if ik_fenced(x, y, z, pitch) is None:
                    raise Abort(f'stroke pose ({x*100:.1f}, {y*100:.1f}, {z*100:.1f}) cm unreachable '
                                f'at pitch {self.p("pad_pitch"):.0f} deg; change pad_r/pad_pitch')
        return pts, pitch, z_down

    def stroke(self, delta, dry_run=False):
        """One push stroke that should move the base `delta` m along the rail (sign = direction)."""
        pts, pitch, z_down = self.plan_stroke(delta)
        self.get_logger().info(f'stroke {delta*100:+.1f} cm: pad {pts[0][0]*100:.1f},{pts[0][1]*100:.1f} -> '
                               f'{pts[-1][0]*100:.1f},{pts[-1][1]*100:.1f} cm at z {z_down*100:.1f}')
        if dry_run:
            return
        z_up = self.p('desk_z') + self.p('lift')
        self.arm.close_gripper(position=PAD_GRIPPER)
        self.arm.transfer(polar(*pts[0], z_up, pitch), 1200)
        self.arm.go(polar(*pts[0], z_down, pitch), 600, exact_pitch=True)            # plant
        self.arm.go_xyz([(x, y, z_down) for x, y in pts], pitch)                    # push
        self.arm.go(polar(*pts[-1], z_up, pitch), 500, exact_pitch=True)             # lift
        self.arm.to_rest(1000)                                                     # park for the camera
        self.arm.wait(self.p('settle_s'))

    # --- closed loop ------------------------------------------------------
    def execute(self, goal_handle):
        goal, result = goal_handle.request, MoveBase.Result()
        tol = goal.tolerance or self.p('tolerance')

        def finish(ok, message, strokes, s):
            result.success, result.message, result.strokes = ok, message, strokes
            result.final_position = float(s) if s is not None else math.nan
            (goal_handle.succeed if ok else goal_handle.abort)()
            self.get_logger().info(message)
            return result

        if not self.rail.s_min <= goal.target <= self.rail.s_max:
            return finish(False, f'target {goal.target:.3f} outside rail [{self.rail.s_min}, {self.rail.s_max}]',
                          0, self.s)
        stuck = 0
        try:
            self.arm.wait_for_joints()
            s = self.position()
            for n in range(int(self.p('max_strokes'))):
                if s is None:
                    return finish(False, 'base tag not seen; is localization running, tag in view?', n, None)
                goal_handle.publish_feedback(MoveBase.Feedback(position=float(s), stroke=n))
                err = goal.target - s
                if abs(err) < tol:
                    return finish(True, f'at {s:.3f} m after {n} strokes', n, s)
                if goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                    result.message, result.strokes, result.final_position = 'canceled', n, float(s)
                    return result
                self.stroke(max(-self.p('stroke_max'), min(self.p('stroke_max'), err)))
                s_new = self.position()
                stuck = stuck + 1 if s_new is not None and abs(s_new - s) < self.p('min_progress') else 0
                if stuck >= 3:
                    return finish(False, f'no progress in 3 strokes at {s_new:.3f} m (slipping? stalled?)', n + 1, s_new)
                s = s_new
            return finish(False, f'gave up after {self.p("max_strokes")} strokes at {s} m', n + 1, s)
        except Abort as e:
            return finish(False, f'aborted: {e}', 0, self.s)


def main(args=None):
    rclpy.init(args=args)
    node = Locomotion()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


def single_stroke_main():
    """Checkpoint test: one open-loop stroke, printing the rail position before and after."""
    ap = argparse.ArgumentParser(description='One push stroke.')
    ap.add_argument('--dist', type=float, default=0.03, help='m along the rail (negative = backwards)')
    ap.add_argument('--dry-run', action='store_true', help='plan and print only')
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = Locomotion(spin=True)
    try:
        node.arm.wait(1.0)
        before = node.position(timeout=2.0)
        node.stroke(a.dist, dry_run=a.dry_run)
        after = node.position(timeout=3.0)
        fmt = lambda s: 'unknown (no rail_position)' if s is None else f'{s*100:.1f} cm'  # noqa: E731
        print(f'rail position: {fmt(before)} -> {fmt(after)}'
              + (f'  (moved {(after - before)*100:+.1f} cm, asked {a.dist*100:+.1f})' if None not in (before, after) else ''))
    except Abort as e:
        print(f'aborted: {e}')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
