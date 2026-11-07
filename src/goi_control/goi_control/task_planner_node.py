"""Task planner: move an object somewhere on the desk, repositioning on the rail as needed.

Action server  transport  (goi_interfaces/action/Transport):
    ros2 action send_goal --feedback /transport goi_interfaces/action/Transport \
        "{label: 'lime', place: {x: 0.20, y: 0.45, z: 0.0}}"
(or leave label empty and give `pick: {x, y, z}` directly). All points in the desk frame.

State machine:
  LOCATE           find `label` in object_poses (perception), else use goal.pick
  REPOSITION_PICK  if the object isn't reachable from here, move_base to the best rail position
  PICK             pick action
  REPOSITION_PLACE same for the place target
  PLACE            place action
If no rail position reaches a point, it fails with that reason. TODO(team, reach goal): plan
intermediate drop-off points and chain transports; multiple objects; efficient sequencing.
"""
import time

import rclpy
from geometry_msgs.msg import Point, PoseStamped
from goi_interfaces.action import MoveBase, Pick, Place, Transport
from goi_interfaces.msg import DetectedObjectArray
from goi_perception.localization_node import yaw_of
from goi_perception.rail import Rail
from rclpy.action import ActionClient, ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Float64

from goi_control.planning import reach_from, rail_target_for


class Failed(Exception):
    pass


class TaskPlanner(Node):
    def __init__(self):
        super().__init__('task_planner')
        group = ReentrantCallbackGroup()
        self.rail = Rail()
        self.objects, self.base_pose, self.s = [], None, None
        self.create_subscription(DetectedObjectArray, 'object_poses', lambda m: setattr(self, 'objects', m.objects),
                                 10, callback_group=group)
        self.create_subscription(PoseStamped, 'base_pose', lambda m: setattr(self, 'base_pose', yaw_of(m)), 10,
                                 callback_group=group)
        self.create_subscription(Float64, 'rail_position', lambda m: setattr(self, 's', m.data), 10,
                                 callback_group=group)
        self.move_base = ActionClient(self, MoveBase, 'move_base', callback_group=group)
        self.pick = ActionClient(self, Pick, 'pick', callback_group=group)
        self.place = ActionClient(self, Place, 'place', callback_group=group)
        self.server = ActionServer(self, Transport, 'transport', self.execute, callback_group=group)

    def destroy_node(self):
        self.server.destroy()   # Foxy: otherwise ActionServer.__del__ fails after the node is gone
        for client in (self.move_base, self.pick, self.place):
            client.destroy()
        super().destroy_node()

    def call(self, client, goal, timeout=300.0):
        """Send an action goal and block until it finishes (other executor threads do the work)."""
        if not client.wait_for_server(timeout_sec=5.0):
            raise Failed(f'action server {client._action_name} not running')
        handle = self.wait(client.send_goal_async(goal), 10.0)
        if not handle.accepted:
            raise Failed(f'{client._action_name} rejected the goal')
        result = self.wait(handle.get_result_async(), timeout).result
        if not result.success:
            raise Failed(f'{client._action_name}: {result.message}')
        return result

    @staticmethod
    def wait(future, timeout):
        end = time.time() + timeout
        while not future.done():
            if time.time() > end:
                raise Failed('timed out')
            time.sleep(0.05)
        return future.result()

    def locate(self, goal):
        if not goal.label:
            return goal.pick
        matches = [o for o in self.objects if o.label == goal.label]
        if not matches:
            seen = sorted({o.label for o in self.objects}) or 'nothing'
            raise Failed(f'no "{goal.label}" in object_poses (seen: {seen})')
        return max(matches, key=lambda o: o.confidence).position

    def reach(self, p, what, state):
        """Make desk point p reachable, moving along the rail if needed."""
        if self.base_pose is None or self.s is None:
            raise Failed('no base pose yet (localization running? base tag visible?)')
        point = (p.x, p.y, p.z)
        if reach_from(point, self.base_pose) is not None:
            return
        s = rail_target_for(point, self.rail, self.s, yaw=self.base_pose[2])
        if s is None:
            raise Failed(f'{what} ({p.x:.2f}, {p.y:.2f}) is unreachable from anywhere on the rail '
                         '(needs an intermediate placement, not implemented)')
        state(f'{state.name}: rail {self.s:.3f} -> {s:.3f} m')
        self.call(self.move_base, MoveBase.Goal(target=s))
        time.sleep(1.0)   # let localization catch up before the next step reads base_pose

    def execute(self, goal_handle):
        goal, result = goal_handle.request, Transport.Result()

        def state(text):
            state.name = text.split(':')[0]
            self.get_logger().info(text)
            goal_handle.publish_feedback(Transport.Feedback(state=text))
        try:
            state('LOCATE')
            obj = self.locate(goal)
            state.name = 'REPOSITION_PICK'
            self.reach(obj, 'object', state)
            state('PICK')
            self.call(self.pick, Pick.Goal(target=Point(x=obj.x, y=obj.y, z=obj.z)))
            state.name = 'REPOSITION_PLACE'
            self.reach(goal.place, 'place target', state)
            state('PLACE')
            self.call(self.place, Place.Goal(target=goal.place))
            result.success, result.message = True, 'done'
            goal_handle.succeed()
        except Failed as e:
            result.success, result.message = False, str(e)
            self.get_logger().error(f'transport failed: {e}')
            goal_handle.abort()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = TaskPlanner()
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
