"""The K210 (WonderMV) on the wrist as a camera: photos over its USB serial port, where a pixel
lands on the desk, and the detectors that run on the photos. No ROS.

    cam = WristCam(port)      # opens the port (this reboots the K210) and stops its demo
    img = cam.photo()         # BGR, 320x240, ~0.25 s
    find_tags(img)            # {id: (u, v)}  AprilTag 36h11 centres
    find_cube(img)            # pixels along the cube's bottom edges, or None
    find_rod(img, box)        # ends and thickness of a pen-like thing in a detection box, or None
    Eye(...).on_plane(uv, joints, z)   # pixel -> base-frame xy on the plane at height z

The K210's own find_apriltags only runs below 64K pixels, where a 3 cm tag at 30 cm is too small,
so it just takes the picture and everything else happens here.
"""
import math
import time

import cv2
import numpy as np
import serial
from arm_driver import kinematics as k

BAUD = 1500000      # the prompt starts at 115200, where a picture takes 1.4 s; here it's 0.25 s

# Defined once on the K210; photo() then only has to call it. The first snapshot flushes a frame
# that may date from before the arm moved. The fill light stays on: the cube finder goes by colour,
# and room light alone changed enough over an afternoon to break it.
_SHOT = '''
import sensor
from machine import UART
from hiwonder import fill_light
fill_light().fill_onoff(1)
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)
sensor.skip_frames(time=1200)
def shot(q):
    sensor.snapshot()
    b = sensor.snapshot().compress(quality=q).to_bytes()
    print("@@LEN %d %d" % (len(b), sum(b) & 65535))
    UART.repl_uart().write(b)
'''


class WristCam:
    def __init__(self, port, boot_wait=6.0):
        s = self.ser = serial.Serial()
        s.port = port
        s.baudrate, s.timeout = 115200, 0.2
        s.dtr = s.rts = False       # asserted, they hold the K210 in reset
        s.open()
        self._read(boot_wait)       # opening the port reboots it into its demo
        for _ in range(5):
            s.write(b'\x03')
            if b'>>>' in self._read(1.0):
                break
        else:
            raise RuntimeError(f'no MicroPython prompt on {s.port} (is that the K210?)')
        s.write(b'\x05')            # paste mode
        self._read(0.3)
        for line in _SHOT.strip().splitlines():
            s.write(line.encode() + b'\r')
            time.sleep(0.01)
        s.write(b'\x04')
        self._read(3.0, until=b'>>> ')
        s.write(b'UART.repl_uart().init(%d, 8, None, 1)\r' % BAUD)
        time.sleep(0.3)
        s.baudrate = BAUD
        time.sleep(0.2)
        s.reset_input_buffer()
        s.write(b'\r')
        if b'>>>' not in self._read(1.0, until=b'>>> '):
            raise RuntimeError(f'the K210 stopped answering after switching to {BAUD} baud')

    def _read(self, seconds, until=None):
        end, data = time.time() + seconds, b''
        while time.time() < end:
            data += self.ser.read(4096)
            if until and until in data:
                break
        return data

    def photo(self, quality=80):
        """One picture: a line with its length and checksum, then that many bytes of JPEG. One
        that arrives short or damaged (about 1 in 50) is asked for again."""
        for _ in range(3):
            self.ser.reset_input_buffer()
            self.ser.write(b'shot(%d)\r' % quality)
            data = self._read(3.0, until=b'@@LEN ').split(b'@@LEN ', 1)[-1]
            end = time.time() + 2.0
            while b'\n' not in data and time.time() < end:
                data += self.ser.read(64)
            head, _, jpeg = data.partition(b'\n')
            size, check = (int(v) for v in head.split()) if len(head.split()) == 2 else (0, 0)
            while len(jpeg) < size and time.time() < end:
                jpeg += self.ser.read(size - len(jpeg))
            if size and len(jpeg) >= size and sum(jpeg[:size]) & 65535 == check:
                img = cv2.imdecode(np.frombuffer(jpeg[:size], np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    return img
            time.sleep(0.3)
        raise RuntimeError('no picture from the K210')

    def close(self):
        self.ser.close()


class Eye:
    """Where the camera is. It sits on top of the gripper, `up` m above the line of the fingers and
    `back` m behind the fingertips, looking along them. The wrist roll joint is in front of it, so
    rolling the wrist doesn't turn it. fx is in pixels; the picture's centre is (cx, cy)."""

    def __init__(self, fx, cx, cy, up, back):
        self.fx, self.cx, self.cy, self.up, self.back = fx, cx, cy, up, back

    def frame(self, joints):
        """(origin, right, down, ahead) of the camera in the base frame: where it is, and the
        directions of the picture's x and y axes and of its line of sight."""
        x, y, z, pitch = k.fk(*(joints[n] for n in k.IK_JOINTS))
        yaw = joints['base']
        ahead = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
        top = np.array([-math.sin(pitch) * math.cos(yaw), -math.sin(pitch) * math.sin(yaw), math.cos(pitch)])
        right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
        return np.array([x, y, z]) - self.back * ahead + self.up * top, right, -top, ahead

    def on_plane(self, uv, joints, z):
        """Pixel -> base-frame (x, y) where its ray meets the level plane at height z, or None if
        it points above the horizon."""
        origin, right, down, ahead = self.frame(joints)
        ray = ahead + (uv[0] - self.cx) / self.fx * right + (uv[1] - self.cy) / self.fx * down
        t = (z - origin[2]) / ray[2] if abs(ray[2]) > 1e-9 else -1.0
        return (origin + t * ray)[:2] if t > 0 else None


def _detect(gray, dictionary, tuned):
    new_api = hasattr(cv2.aruco, 'ArucoDetector')     # OpenCV >= 4.7
    params = cv2.aruco.DetectorParameters() if new_api else cv2.aruco.DetectorParameters_create()
    if tuned:
        params.adaptiveThreshWinSizeMin, params.adaptiveThreshWinSizeMax = 5, 45
        params.adaptiveThreshWinSizeStep = 8
        params.minMarkerPerimeterRate, params.polygonalApproxAccuracyRate = 0.02, 0.06
    if new_api:
        corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, params).detectMarkers(gray)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
    return [] if ids is None else zip(ids.flatten(), corners)


def find_tags(img):
    """AprilTag 36h11 centres in pixels, {id: (u, v)}.

    The tags are only ~20 px across and OpenCV 4.2 (Foxy) misses about half of them at any one
    setting, so this tries three scales and two threshold settings and keeps the first hit per tag."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    tags = {}
    for scale in (2, 1, 3):
        g = gray if scale == 1 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        for tuned in (False, True):
            for tag_id, c in _detect(g, dictionary, tuned):
                tags.setdefault(int(tag_id), tuple(float(v) / scale for v in c[0].mean(0)))
    return tags


def find_cube(img, min_area=300):
    """Pixels along the blue cube's visible bottom edges, [(u, v), ...] left to right, or None.

    Under the K210's fill light every face of the cube is strongly blue (B - R of 45 to 90) and
    the desk is not (under 5, its shadows about 15), so the cube is the biggest such blob. The
    lowest blob pixel in each column is where a side face meets the table. Projected onto the
    table these trace one edge of the footprint if the cube is seen face-on, or two if it is seen
    corner-on (fetch.cube_pose)."""
    b, r = img[..., 0].astype(int), img[..., 2].astype(int)
    mask = cv2.morphologyEx((b - r > 30).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    height, width = img.shape[:2]
    best = None
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < min_area or x <= 0 or x + w >= width or y + h >= height - 1:
            continue    # too small, or cut off by the frame (the bottom edges may be out of view)
        if best is None or area > best[0]:
            best = (area, i, x, w)
    if best is None:
        return None
    _, i, x, w = best
    ys, xs = np.where(labels == i)
    # Skip the outermost columns: there the lowest pixel is on a vertical edge, above the table.
    return [(float(c), float(ys[xs == c].max())) for c in range(x + 3, x + w - 3, 2)]


def find_rod(img, box, pad=6):
    """(end, end, thickness), in pixels, of something long and thin (a pen) inside a detection
    box, or None.

    Whatever in the box differs from the desk around its border is taken to be the thing; its
    ends are the extremes along the best line through those pixels. Needs a close view: from
    40 cm a clear pen is too faint to separate from the wood."""
    height, width = img.shape[:2]
    x1, y1 = max(0, int(box[0]) - pad), max(0, int(box[1]) - pad)
    x2, y2 = min(width, int(box[2]) + pad), min(height, int(box[3]) + pad)
    lab = cv2.cvtColor(cv2.GaussianBlur(img[y1:y2, x1:x2], (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    desk = np.median(border, axis=0)
    spread = np.median(np.abs(border - desk), axis=0) + 2
    mask = ((np.abs(lab - desk) / spread).max(axis=2) > 4).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = [i for i in range(1, n) if stats[i][4] >= 25]       # the barrel and the cap may be separate
    if not keep:
        return None
    ys, xs = np.where(np.isin(labels, keep))
    pts = np.stack([xs, ys], 1).astype(np.float32)
    centre = pts.mean(0)
    along = np.linalg.svd(pts - centre)[2][0]
    t = (pts - centre) @ along
    if np.ptp(t) < 3 * np.ptp((pts - centre) @ [-along[1], along[0]]):
        return None     # not long and thin: a blob, or the box holds something else as well
    first, last = centre + along * t.min() + (x1, y1), centre + along * t.max() + (x1, y1)
    thickness = len(pts) / float(np.ptp(t))     # its area over its length
    return (float(first[0]), float(first[1])), (float(last[0]), float(last[1])), thickness
