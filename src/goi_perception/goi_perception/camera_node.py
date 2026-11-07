"""Publish the overhead webcam, plus an annotated copy with overlays.

Overlays arrive on `camera/annotations` (std_msgs/String) as a JSON list, e.g.
  [{"type": "box", "xyxy": [x1, y1, x2, y2], "label": "pill bottle"},
   {"type": "point", "xy": [x, y], "label": "target"},
   {"type": "text", "xy": [x, y], "label": "hello"},
   {"type": "line", "pts": [[x, y], ...], "closed": false, "color": [b, g, r]}]
in pixel coordinates. The latest list is drawn on every frame until replaced
(publish "[]" to clear).

HTTP (localhost only): / is the live view (click it to set a target, published
on `camera/click` as pixel coordinates), /stream the MJPEG, /frame.jpg the
latest full-resolution raw frame. POST /annotations?layer=NAME[&ttl=SECONDS] with the same
JSON list draws it as its own layer (e.g. the object detector), alongside the topic's, and
drops it if not refreshed within ttl (default 1 s). Works for programs without ROS.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

COLOR = (0, 200, 255)  # BGR amber, visible on the dark mat


class CameraNode(Node):
    def __init__(self):
        super().__init__('camera')
        self.declare_parameter('device', '/dev/video4')
        self.declare_parameter('width', 1920)
        self.declare_parameter('height', 1080)
        self.declare_parameter('fps', 15.0)
        self.declare_parameter('frame_id', 'camera')
        # The annotated view is for humans; downscale it to keep the viewer smooth.
        self.declare_parameter('view_scale', 0.5)
        # Annotated view as MJPEG over HTTP (open http://localhost:<port> in a browser).
        self.declare_parameter('http_port', 8080)
        # Exposure (V4L2 units). The camera's own auto mode blows out white objects on
        # the dark mat, so with exposure_target > 0 we run our own: keep the 99.5th
        # percentile of table brightness at exposure_target (just below clipping).
        # exposure_target 0 = fixed `exposure`; exposure <= 0 = camera auto.
        self.declare_parameter('exposure', 650)
        self.declare_parameter('exposure_target', 235)
        # Longest exposure the auto loop may use (units of 100 us). Long exposures smear anything
        # that moves (a hand-held tag); cap it and add gain instead. 2047 = no cap.
        self.declare_parameter('exposure_max', 2047)
        self.declare_parameter('gain', -1)   # sensor gain 0-255; -1 leaves the camera's own setting

        device = self.get_parameter('device').value
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        # MJPG is needed for 1080p at a usable frame rate over USB 2.
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.get_parameter('width').value)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.get_parameter('height').value)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        exposure = min(self.get_parameter('exposure').value, self.get_parameter('exposure_max').value)
        if self.get_parameter('gain').value >= 0:
            self.cap.set(cv2.CAP_PROP_GAIN, self.get_parameter('gain').value)
        if exposure > 0:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # V4L2 manual mode
            self.cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        if not self.cap.isOpened():
            raise RuntimeError(f'Cannot open {device}')

        # Grab continuously in the background so we always publish the newest
        # frame instead of one that sat in the driver's queue.
        self.frame, self.frame_lock = None, threading.Lock()
        self.running = True
        self.grabber = threading.Thread(target=self.grab_loop, daemon=True)
        self.grabber.start()

        self.bridge = CvBridge()
        self.annotations = []        # from the ROS topic
        self.layers = {}             # name -> (annotations, expiry time) posted over HTTP
        self.http_clients = 0
        self.latest, self.click = None, None
        self.click_pub = self.create_publisher(Point, 'camera/click', 10)
        self.raw_pub = self.create_publisher(Image, 'camera/image_raw', 1)
        self.annotated_pub = self.create_publisher(Image, 'camera/annotated', 1)
        self.create_subscription(String, 'camera/annotations', self.on_annotations, 10)
        # Poll at twice the camera rate so we never wait most of a period for a new frame.
        self.create_timer(0.5 / self.get_parameter('fps').value, self.tick)
        self.published, self.stats_since = 0, self.get_clock().now()

        self.jpeg, self.jpeg_cond = None, threading.Condition()
        port = self.get_parameter('http_port').value
        if port:
            self.http = ThreadingHTTPServer(('127.0.0.1', port), make_handler(self))
            self.http.daemon_threads = True
            threading.Thread(target=self.http.serve_forever, daemon=True).start()
            self.get_logger().info(f'View at http://localhost:{port}')
        self.get_logger().info(f'Streaming {device}')

    def on_annotations(self, msg: String):
        try:
            self.annotations = json.loads(msg.data)
        except ValueError as e:
            self.get_logger().warn(f'Bad annotations JSON: {e}')

    def grab_loop(self):
        exposure_max = float(self.get_parameter('exposure_max').value)
        exposure, n = min(float(self.get_parameter('exposure').value), exposure_max), 0
        target = self.get_parameter('exposure_target').value
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.frame_lock:
                    self.frame = frame
                n += 1
                if target > 0 and exposure > 0 and n % 15 == 0:
                    # Table area only (the rug at the top of the frame is bright and irrelevant).
                    v = cv2.cvtColor(frame[300::4, ::4], cv2.COLOR_BGR2HSV)[..., 2]
                    p = max(float(np.percentile(v, 99.5)), 1.0)
                    new = float(np.clip(exposure * np.clip(target / p, 0.7, 1.4), 30, exposure_max))
                    if abs(new - exposure) / exposure > 0.05:
                        exposure = new
                        self.cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
                        self.get_logger().info(f'exposure {exposure:.0f} ({exposure / 10:.0f} ms), table p99.5 was {p:.0f}')
            else:
                self.get_logger().warn('Frame grab failed', throttle_duration_sec=5.0)

    def tick(self):
        with self.frame_lock:
            frame, self.frame = self.frame, None
        if frame is None:
            return
        self.latest = frame
        stamp = self.get_clock().now().to_msg()
        frame_id = self.get_parameter('frame_id').value

        if self.raw_pub.get_subscription_count():
            msg = self.bridge.cv2_to_imgmsg(frame, 'bgr8')
            msg.header.stamp, msg.header.frame_id = stamp, frame_id
            self.raw_pub.publish(msg)

        want_ros = self.annotated_pub.get_subscription_count() > 0
        if want_ros or self.http_clients:
            now = time.time()
            layers = [a for anns, expiry in list(self.layers.values()) if expiry > now for a in anns]
            drawn = draw(frame.copy(), layers + self.annotations)
            if self.click:
                cv2.drawMarker(drawn, self.click, (0, 255, 0), cv2.MARKER_TILTED_CROSS, 40, 3)
            scale = self.get_parameter('view_scale').value
            if scale != 1.0:
                drawn = cv2.resize(drawn, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if self.http_clients:
                ok, buf = cv2.imencode('.jpg', drawn, [cv2.IMWRITE_JPEG_QUALITY, 80])
                with self.jpeg_cond:
                    self.jpeg = buf.tobytes()
                    self.jpeg_cond.notify_all()
        if want_ros:
            msg = self.bridge.cv2_to_imgmsg(drawn, 'bgr8')
            msg.header.stamp, msg.header.frame_id = stamp, frame_id
            self.annotated_pub.publish(msg)
        self.published += 1
        elapsed = (self.get_clock().now() - self.stats_since).nanoseconds / 1e9
        if elapsed > 10.0:
            self.get_logger().info(f'Publishing {self.published / elapsed:.1f} fps')
            self.published, self.stats_since = 0, self.get_clock().now()

    def destroy_node(self):
        if getattr(self, 'http', None):
            self.http.shutdown()
        self.running = False
        self.grabber.join(timeout=1.0)
        self.cap.release()
        super().destroy_node()


PAGE = '''<!doctype html><html><head><title>Overhead camera</title>
<style>body{margin:0;background:#111;display:flex;justify-content:center;align-items:center;height:100vh}
img{max-width:100%;max-height:100vh;cursor:crosshair}</style></head><body><img id="v" src="/stream">
<script>
const v = document.getElementById('v');
v.addEventListener('click', e => {
  const b = v.getBoundingClientRect();
  const u = Math.round((e.clientX - b.left) * WIDTH / b.width), w = Math.round((e.clientY - b.top) * HEIGHT / b.height);
  fetch(`/click?u=${u}&v=${w}`);
});
</script></body></html>'''


def make_handler(node):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body, content_type):
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            url = urlparse(self.path)
            if url.path != '/annotations':
                self.send_error(404)
                return
            q = parse_qs(url.query)
            try:
                anns = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'[]')
                assert isinstance(anns, list)
            except (ValueError, AssertionError):
                self.send_error(400, 'body must be a JSON list of annotations')
                return
            layer = q.get('layer', ['http'])[0]
            node.layers[layer] = (anns, time.time() + float(q.get('ttl', ['1.0'])[0]))
            self.reply(b'{}', 'application/json')

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == '/frame.jpg':
                frame = node.latest
                if frame is None:
                    self.send_error(503)
                    return
                ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                self.reply(buf.tobytes(), 'image/jpeg')
                return
            if url.path == '/click':
                q = parse_qs(url.query)
                node.click = (int(q['u'][0]), int(q['v'][0]))
                node.click_pub.publish(Point(x=float(node.click[0]), y=float(node.click[1])))
                node.get_logger().info(f'Click at pixel {node.click}')
                self.reply(b'ok', 'text/plain')
                return
            if url.path != '/stream':
                width, height = node.get_parameter('width').value, node.get_parameter('height').value
                self.reply(PAGE.replace('WIDTH', str(width)).replace('HEIGHT', str(height)).encode(), 'text/html')
                return
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            node.http_clients += 1
            try:
                last = None
                while True:
                    with node.jpeg_cond:
                        node.jpeg_cond.wait_for(lambda: node.jpeg is not last, timeout=2.0)
                        jpeg = last = node.jpeg
                    if jpeg is None:
                        continue
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                     + str(len(jpeg)).encode() + b'\r\n\r\n' + jpeg + b'\r\n')
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                node.http_clients -= 1
    return Handler


def draw(img, annotations):
    for a in annotations:
        label = a.get('label', '')
        color = tuple(a.get('color', COLOR))
        if a.get('type') == 'line':
            pts = np.array(a['pts'], np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], bool(a.get('closed')), color, int(a.get('width', 2)))
            continue
        if a.get('type') == 'box':
            x1, y1, x2, y2 = map(int, a['xyxy'])
            cv2.rectangle(img, (x1, y1), (x2, y2), color, int(a.get('width', 3)))
            anchor = (x1, max(30, y1 - 10))
        elif a.get('type') == 'point':
            x, y = map(int, a['xy'])
            cv2.drawMarker(img, (x, y), COLOR, cv2.MARKER_CROSS, 40, 3)
            anchor = (x + 15, y - 15)
        else:
            anchor = tuple(map(int, a.get('xy', (20, 40))))
        if label:
            cv2.putText(img, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
            cv2.putText(img, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    return img


def main(args=None):
    rclpy.init(args=args)
    node = CameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
