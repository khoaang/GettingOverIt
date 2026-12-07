import math
import time

import rclpy
import serial
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Empty, Float64
from trajectory_msgs.msg import JointTrajectory

from arm_driver import kinematics, protocol

# Joint name -> bus servo ID (ID1 is the gripper at the tip, ID6 the base).
JOINTS = [
    ('base', 6),
    ('shoulder', 5),
    ('elbow', 4),
    ('wrist_pitch', 3),
    ('wrist_roll', 2),
    ('gripper', 1),
]
JOINT_NAMES = [name for name, _ in JOINTS]
SERVO_IDS = dict(JOINTS)


class LeArmDriver(Node):
    def __init__(self):
        super().__init__('arm_driver')
        self.declare_parameter('port', '/dev/ttyUSB0')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('publish_rate', 10.0)
        self.declare_parameter('boot_wait', 3.5)
        self.declare_parameter('default_move_ms', 500)
        # Per-joint sign flip (+1/-1), in JOINT_NAMES order, to match URDF conventions.
        self.declare_parameter('directions', [1, 1, 1, 1, 1, 1])
        # Safety fence: reject commands that put the elbow, wrist or fingertips
        # behind this x (m, + is forward of the base axis). Monitor is behind the arm.
        self.declare_parameter('min_x', -0.05)
        # Degrees added to a base command at +90 deg (in proportion below that): under load the
        # base servo stops short on that side (88.3 deg measured for 90 commanded).
        self.declare_parameter('base_trim_left', 0.0)

        self.directions = list(self.get_parameter('directions').value)
        self.base_trim = math.radians(self.get_parameter('base_trim_left').value) / (math.pi / 2)
        self.default_move_ms = self.get_parameter('default_move_ms').value
        self.positions = {name: 0.0 for name in JOINT_NAMES}
        self.parser = protocol.FrameParser()
        self.read_sent_at = 0.0
        self.busy_until = 0.0
        self.commanded = {}  # last commanded joint angles (rad); fills joints a command leaves out
        self.connected = False
        self.started_at = 0.0
        self.last_warn_at = 0.0
        self.reported_distance = False

        port = self.get_parameter('port').value
        self.ser = serial.Serial(port, self.get_parameter('baudrate').value, timeout=0)
        # Opening the port resets the ESP32; the firmware homes the arm and
        # only starts listening ~3s after boot.
        self.get_logger().info(f'Opened {port}, waiting for controller to boot...')
        time.sleep(self.get_parameter('boot_wait').value)
        self.ser.reset_input_buffer()
        self.started_at = time.monotonic()

        self.state_pub = self.create_publisher(JointState, 'joint_states', 10)
        # Ultrasonic sensor on the base, along the rail (m). Read even while a trajectory runs.
        self.distance_pub = self.create_publisher(Float64, 'rail_distance', 10)
        self.create_subscription(JointTrajectory, 'joint_command', self.on_command, 10)
        self.create_subscription(Bool, 'torque_enable', self.on_torque, 10)
        # Smooth motion, executed on the board: velocities (rad/s) in JointState.velocity.
        self.create_subscription(JointState, 'joint_velocity_command', self.on_velocity, 10)
        # Gripper alone (rad; -1.2566 fully open, closing is +), moved over default_move_ms.
        self.create_subscription(Float64, 'gripper_cmd', self.on_gripper, 10)
        self.create_subscription(Empty, 'motion_stop', lambda _: self.ser.write(protocol.motion_stop()), 10)
        self.create_timer(1.0 / self.get_parameter('publish_rate').value, self.poll)

    def to_rad(self, name, pos):
        i = JOINT_NAMES.index(name)
        return self.directions[i] * (pos - protocol.POS_CENTER) * protocol.RAD_PER_UNIT

    def to_pos(self, name, rad):
        i = JOINT_NAMES.index(name)
        if name == 'base' and rad > 0:
            rad *= 1 + self.base_trim
        return protocol.POS_CENTER + self.directions[i] * rad / protocol.RAD_PER_UNIT

    def on_torque(self, msg: Bool):
        # Unsupported by Hiwonder's stock firmware; needs firmware/ from this repo.
        self.ser.write(protocol.servos_torque(SERVO_IDS.values(), msg.data))
        self.get_logger().info('Torque ' + ('on' if msg.data else 'off (arm is limp)'))

    def fenced(self, joints):
        """Name of the first link behind min_x for a full joint dict, else None."""
        min_x = self.get_parameter('min_x').value
        chain = kinematics.chain_points(*(joints[n] for n in kinematics.IK_JOINTS))
        return next((f'{n} at x={p[0]:.3f}' for n, p in chain.items() if p[0] < min_x), None)

    def on_command(self, msg: JointTrajectory):
        """One point: plain timed move. Several: smooth trajectory interpolated on the board."""
        if not msg.points:
            return
        full = dict(self.positions)
        full.update(self.commanded)
        points, t_prev = [], 0
        for point in msg.points:
            full = dict(full)
            full.update(zip(msg.joint_names, point.positions))
            bad = self.fenced(full)
            if bad:
                self.get_logger().error(f'Rejected command: {bad} is behind min_x')
                return
            t = point.time_from_start.sec * 1000 + point.time_from_start.nanosec // 1_000_000
            points.append((t - t_prev, full))
            t_prev = t

        if len(points) == 1:
            ms = points[0][0] or self.default_move_ms
            targets = [(SERVO_IDS[n], self.to_pos(n, r)) for n, r in zip(msg.joint_names, msg.points[0].positions)
                       if n in SERVO_IDS]
            self.ser.write(protocol.servo_move(targets, ms))
        else:
            if len(points) > protocol.TRAJ_MAX_POINTS:
                self.get_logger().error(f'Trajectory has {len(points)} points; max {protocol.TRAJ_MAX_POINTS}')
                return
            by_id = {i: n for n, i in SERVO_IDS.items()}
            raw = [(dt, [self.to_pos(by_id[i], j[by_id[i]]) for i in range(1, 7)]) for dt, j in points]
            for packet in protocol.traj_packets(raw):
                self.ser.write(packet)
                time.sleep(0.03)    # let the board drain its 256-byte buffer between packets
            ms = t_prev
        self.commanded = {n: full[n] for n in JOINT_NAMES}
        # Reading positions stalls the controller for tens of ms; don't read while it moves.
        self.busy_until = time.monotonic() + ms / 1000 + 0.05

    def on_gripper(self, msg: Float64):
        ms = self.default_move_ms
        self.ser.write(protocol.servo_move([(SERVO_IDS['gripper'], self.to_pos('gripper', msg.data))], ms))
        self.commanded['gripper'] = msg.data
        self.busy_until = time.monotonic() + ms / 1000 + 0.05

    def on_velocity(self, msg: JointState):
        vel = dict(zip(msg.name, msg.velocity))
        units = [0.0] * 6
        for name, v in vel.items():
            if name in SERVO_IDS:
                i = JOINT_NAMES.index(name)
                units[SERVO_IDS[name] - 1] = self.directions[i] * v / protocol.RAD_PER_UNIT
        self.ser.write(protocol.joint_vel(units))
        self.commanded = {}  # positions drift under velocity control; re-read them
        self.busy_until = time.monotonic() + 0.35

    def poll(self):
        for cmd, params in self.parser.feed(self.ser.read(self.ser.in_waiting or 1)):
            if cmd == protocol.CMD_SERVOS_READ:
                ids = {servo_id: name for name, servo_id in JOINTS}
                for servo_id, pos in protocol.parse_servos_read(params).items():
                    if servo_id in ids:
                        self.positions[ids[servo_id]] = self.to_rad(ids[servo_id], pos)
                self.read_sent_at = 0.0
                self.publish_state()
            elif cmd == protocol.CMD_DISTANCE_READ:
                distance = protocol.parse_distance(params)
                if distance is not None:
                    self.distance_pub.publish(Float64(data=distance))
                if not self.reported_distance:
                    if distance is None:
                        self.get_logger().warn('Ultrasonic sensor not answering (I2C 0x77); no rail_distance')
                    else:
                        self.get_logger().info(f'Ultrasonic sensor reads {distance * 100:.1f} cm')
                    self.reported_distance = True
            elif cmd == protocol.CMD_VERSION_QUERY and len(params) >= 2:
                servo_type = 'bus' if params[0] == 2 else 'PWM'
                self.get_logger().info(f'Controller firmware v{params[1]}, {servo_type} servos')
                self.connected = True
                self.read_sent_at = 0.0

        now = time.monotonic()
        if not self.connected:
            # Firmware ignores bytes sent before it finishes booting, so keep asking.
            if now - self.read_sent_at > 1.0:
                self.ser.write(protocol.version_query())
                self.read_sent_at = now
            if now - self.started_at > 10.0 and now - self.last_warn_at > 5.0:
                self.get_logger().warn('No reply from controller yet; is the robot board powered?')
                self.last_warn_at = now
            return

        self.ser.write(protocol.distance_read())
        # Only one servo read in flight at a time; resend if the reply was lost.
        if now < self.busy_until:
            return
        if now - self.read_sent_at > 0.5:
            self.ser.write(protocol.servos_read())
            self.read_sent_at = now

    def publish_state(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = JOINT_NAMES
        msg.position = [self.positions[name] for name in JOINT_NAMES]
        self.state_pub.publish(msg)

    def destroy_node(self):
        self.ser.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = LeArmDriver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
