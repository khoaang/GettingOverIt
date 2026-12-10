"""The K210 (WonderMV) on the wrist as a camera: photos over its USB serial port, where a pixel
lands on the desk, and the detectors that run on the photos. No ROS.

    cam = WristCam(port)      # opens the port (this reboots the K210) and stops its demo
    img = cam.photo()         # BGR, 320x240, ~0.25 s
    find_cube(img)            # pixels along the cube's bottom edges, or None
    find_rod(img, box)        # ends and thickness of a pen-like thing in a detection box, or None
    find_block(img, near, area)   # centre and long side of a boxy thing seen from above, or None
    find_white(img)           # outlines of the white things in a picture
    Eye(...).on_plane(uv, joints, z)   # pixel -> base-frame xy on the plane at height z

The K210 just takes the picture; everything else happens here.
"""
import math
import time

import cv2
import numpy as np
import serial
from arm_driver import kinematics as k

# The prompt starts at 115200, where a picture takes 1.4 s. At 1.5 Mbaud 1 picture in 8 came
# short or damaged (2026-12-08: the K210 on another USB socket); at 1 Mbaud 120 in a row came
# whole, in the same 0.23 s (0.34 with the live view).
BAUD = 1000000

# Defined once on the K210; photo() then only has to call it. The first snapshot flushes a frame
# that may date from before the arm moved. The fill light stays on: the cube finder goes by colour,
# and room light alone changed enough over an afternoon to break it.
_SHOT = '''
import sensor
import lcd
import time
from machine import UART
from hiwonder import fill_light
fill_light().fill_onoff(1)
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)
sensor.skip_frames(time=1200)
lcd.init()
busy = False
marks = []
until = 0
def live(t):
    if not busy:
        img = sensor.snapshot()
        if marks and time.ticks_diff(until, time.ticks_ms()) > 0:
            for x, y, w, h, text in marks:
                img.draw_rectangle(x, y, w, h, color=(0, 255, 0), thickness=2)
                img.draw_string(x + 2, max(0, y - 14), text, color=(0, 255, 0), scale=1.5)
        lcd.display(img)
def mark(ms, keep=3000):
    global marks, until
    marks = ms
    until = time.ticks_add(time.ticks_ms(), keep)
def shot(q):
    global busy
    busy = True
    sensor.snapshot()
    img = sensor.snapshot()
    lcd.display(img)
    b = img.compress(quality=q).to_bytes()
    print("@@LEN %d %d" % (len(b), sum(b) & 65535))
    UART.repl_uart().write(b)
    busy = False
'''
# The K210's own screen shows every photo, and with live=True a live view in between, from a
# timer that waits while a photo is being taken and sent.
_LIVE = '''
from machine import Timer
tick = Timer(Timer.TIMER0, Timer.CHANNEL0, mode=Timer.MODE_PERIODIC, period=150, callback=live)
'''


class WristCam:
    def __init__(self, port, boot_wait=6.0, live=True):
        self.port, self.live = port, live
        self._connect(port, boot_wait, live)

    def _connect(self, port, boot_wait=6.0, live=True):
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
        for line in (_SHOT + (_LIVE if live else '')).strip().splitlines():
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
        """One picture. If none comes, the K210 is interrupted back to its prompt straight away
        (once it misses one it misses every one after, until interrupted: asking three times
        first, the arm stood still 6.7 s, 2026-12-08), and failing that reconnected, which
        reboots it."""
        for fix, tries in ((None, 1), (self._interrupt, 3), (self._reconnect, 3)):
            if fix is not None:
                try:
                    fix()
                except (OSError, RuntimeError, serial.SerialException):
                    continue
            img = self._photo(quality, tries)
            if img is not None:
                return img
        raise RuntimeError('no picture from the K210')

    def _interrupt(self):
        self.ser.write(b'\x03\x03')
        self._read(1.0, until=b'>>> ')

    def _reconnect(self):
        try:
            self.ser.close()
        except (OSError, serial.SerialException):
            pass
        self._connect(self.port, live=self.live)

    def _photo(self, quality, tries):
        """A line with the picture's length and checksum, then that many bytes of JPEG; None
        after `tries` tries. One that arrives damaged (about 1 in 50) is asked for again."""
        for _ in range(tries):
            self.ser.reset_input_buffer()
            self.ser.write(b'shot(%d)\r' % quality)
            # A picture's first line comes within 0.5 s; one that hasn't in 1.2 never will (the
            # K210 drops a request now and then: at 3 s a try the arm stood still 3-12 s, 2026-12-08).
            data = self._read(1.2, until=b'@@LEN ').split(b'@@LEN ', 1)[-1]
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
        return None

    def mark(self, boxes):
        """Draw boxes on the K210's live view for a few seconds: [(x1, y1, x2, y2, text)] in
        pixels of the last photo."""
        ms = [(int(x1), int(y1), max(1, int(x2 - x1)), max(1, int(y2 - y1)), str(text).replace("'", ''))
              for x1, y1, x2, y2, text in boxes]
        self.ser.reset_input_buffer()
        self.ser.write(b'mark(%s)\r' % repr(ms).encode())
        self._read(0.5, until=b'>>> ')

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


def find_cube(img, min_area=300):
    """Pixels along the blue cube's visible bottom edges, [(u, v), ...] left to right, or None.

    Under the K210's fill light every face of the cube is strongly blue (B - R of 45 to 90) and
    the desk is not (under 5, its shadows about 15), so the cube is the biggest such blob. The
    lowest blob pixel in each column is where a side face meets the table. Projected onto the
    table these trace one edge of the footprint if the cube is seen face-on, or two if it is seen
    corner-on (objects.Cube)."""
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

    The thing is whatever stands out from the desk; its ends are the extremes along the best line
    through it. Tried in turn, until one gives something long and thin:
      - what differs from the desk around it: a median-blurred copy of the picture, so the fill
        light's falloff across the box doesn't count;
      - only what is brighter than that (a pen's white body), when a dark seam in the desk runs
        through the box and joins up with the pen;
      - what differs from the box's border, which still finds a pen the blur takes in.
    Needs a close view: from 40 cm a clear pen is too faint to separate from the wood."""
    height, width = img.shape[:2]
    x1, y1 = max(0, int(box[0]) - pad), max(0, int(box[1]) - pad)
    x2, y2 = min(width, int(box[2]) + pad), min(height, int(box[3]) + pad)
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2LAB)
    desk = cv2.medianBlur(lab, 41)[y1:y2, x1:x2].astype(np.float32)
    lab = lab[y1:y2, x1:x2].astype(np.float32)
    spread = np.array([8.0, 5.0, 5.0])         # typical wood variation in L, a, b
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    edge = np.median(border, axis=0)
    masks = (lambda: (np.abs(lab - desk) / spread).max(axis=2) > 4,
             lambda: lab[..., 0] - desk[..., 0] > 4 * spread[0],
             lambda: (np.abs(lab - edge) / (np.median(np.abs(border - edge), axis=0) + 2)).max(axis=2) > 4)
    for mask in masks:
        rod = _line_through(mask().astype(np.uint8) * 255)
        if rod is not None:
            (u1, v1), (u2, v2), thickness = rod
            return (u1 + x1, v1 + y1), (u2 + x1, v2 + y1), thickness
    return None


def dark_outline(img, near, radius):
    """Outline points (pixels) of the dark blob nearest pixel `near`, within a window 2 `radius`
    px around it, without the parts along the window's or picture's edge (they are cut, not the
    blob's own edge). Empty if there is nothing there about the size of a disc that `radius`."""
    h, w = img.shape[:2]
    x1, y1 = max(int(near[0] - 2 * radius), 0), max(int(near[1] - 2 * radius), 0)
    x2, y2 = min(int(near[0] + 2 * radius), w), min(int(near[1] + 2 * radius), h)
    if x2 - x1 < radius or y2 - y1 < radius:
        return np.zeros((0, 2))
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)[y1:y2, x1:x2]
    v = hsv[..., 2]
    # The threshold leaves white things out (the held case, filling the bottom of the picture,
    # split white from the rest, and the charger went in with the desk, 2026-12-08).
    white = (v > 190) & (hsv[..., 1] < 70)
    if (~white).sum() < 50:
        return np.zeros((0, 2))
    t, _ = cv2.threshold(v[~white].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = ((v < t) & ~white).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    best = None
    for c in cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]:
        if cv2.contourArea(c) < 0.3 * math.pi * radius ** 2:
            continue
        pts = c.reshape(-1, 2).astype(float) + [x1, y1]
        d = cv2.pointPolygonTest(c, (float(near[0] - x1), float(near[1] - y1)), True)
        if best is None or d > best[0]:
            best = (d, pts)
    if best is None:
        return np.zeros((0, 2))
    pts = best[1]
    edge = (pts[:, 0] <= max(x1, 1) + 1) | (pts[:, 0] >= min(x2, w - 1) - 2) | \
           (pts[:, 1] <= max(y1, 1) + 1) | (pts[:, 1] >= min(y2, h - 1) - 2)
    # Where it borders something white, that is the white thing's edge (the case on it or held).
    near_white = cv2.dilate(white.astype(np.uint8), np.ones((9, 9), np.uint8))
    edge |= near_white[pts[:, 1].astype(int) - y1, pts[:, 0].astype(int) - x1] > 0
    return pts[~edge]


def fit_circle(pts, radius, tol, tries=200):
    """(centre, radius, points on it) of the circle of about `radius` (within 25%) that most of
    `pts` lie on (within `tol`), refitted to those; None if there is none. Circles through three
    points at a time: something dark beside a disc (the wood past the mat's edge) merges into its
    outline, and the least-squares circle through all of it is pulled off."""
    pts = np.asarray(pts, float)
    if len(pts) < 10:
        return None
    rng, good = np.random.default_rng(0), None
    for _ in range(tries):
        c = _circle(pts[rng.choice(len(pts), 3, replace=False)])
        if c is None or not 0.75 * radius < c[2] < 1.25 * radius:
            continue
        on = np.abs(np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) - c[2]) < tol
        if good is None or on.sum() > good.sum():
            good = on
    if good is None or good.sum() < 10:
        return None
    c = _circle(pts[good])
    if c is None or not 0.75 * radius < c[2] < 1.25 * radius:
        return None
    return np.array(c[:2]), c[2], int(good.sum())


def glows(img, centre, radius):
    """Pixels of bright green within `radius` px of `centre`: the charger's ring lights up green
    while it charges (58-308 such pixels, none before; other green things on the desk are kept
    out by looking only there). The ring is blue-green and deep (hue 78-86, saturation 110-230);
    in warm light the charger's dull top reads olive (hue 45-55, saturation 90-97) and, with
    the old bounds (hue from 40, saturation from 90), passed for charging (2026-12-09)."""
    h, w = img.shape[:2]
    ys, xs = np.ogrid[:h, :w]
    near = (xs - centre[0]) ** 2 + (ys - centre[1]) ** 2 <= radius ** 2
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green = (hsv[..., 0] >= 65) & (hsv[..., 0] <= 95) & (hsv[..., 1] >= 110) & (hsv[..., 2] >= 110)
    return int((green & near).sum())


def _circle(pts):
    """(u, v, r) of the least-squares circle through points, or None if they are in a line."""
    a = np.c_[2 * pts, np.ones(len(pts))]
    if np.linalg.matrix_rank(a) < 3:
        return None
    (u, v, kk), *_ = np.linalg.lstsq(a, (pts ** 2).sum(1), rcond=None)
    return float(u), float(v), math.sqrt(max(kk + u * u + v * v, 0.0))


def find_block(img, near, area, window=80):
    """(centre, unit vector along its longer side), in pixels, of something small, white and
    boxy (an earbuds case) seen from straight above, or None.

    It is looked for around pixel `near`, where it is expected, as the white blob of about `area`
    pixels. By colour, not by how it differs from its surroundings: lying on the edge of a mat it
    took in part of the mat and read 80 deg out. One that runs off the window is something bigger
    (a sheet of paper)."""
    height, width = img.shape[:2]
    x1, y1 = max(0, int(near[0]) - window), max(0, int(near[1]) - window)
    x2, y2 = min(width, int(near[0]) + window), min(height, int(near[1]) + window)
    if x2 - x1 < window or y2 - y1 < window:
        return None
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2HSV)[y1:y2, x1:x2]
    mask = (hsv[..., 2] > 200) & (hsv[..., 1] < 60)
    mask = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, n):
        x, y, w, h, size = (int(v) for v in stats[i])
        if not 0.4 * area <= size <= 2.0 * area or x <= 0 or y <= 0 or x + w >= x2 - x1 or y + h >= y2 - y1:
            continue
        off = math.hypot(centres[i][0] + x1 - near[0], centres[i][1] + y1 - near[1])
        if best is None or off < best[0]:
            best = (off, i)
    if best is None:
        return None
    ys, xs = np.where(labels == best[1])
    (cx, cy), (w, h), angle = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
    a = math.radians(angle if w >= h else angle + 90)
    return (cx + x1, cy + y1), (math.cos(a), math.sin(a))


def find_white(img, min_px=80, v_min=236, s_max=40):
    """Outlines (convex hulls, pixels) of the white things in a picture, wholly in view: where
    the fill light makes the desk shine it stays under about 230, white plastic and paper reach
    245 or more."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 2] > v_min) & (hsv[..., 1] < s_max)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    height, width = img.shape[:2]
    out = []
    for i in range(1, n):
        x, y, w, h, size = (int(v) for v in stats[i])
        if size < min_px or x <= 0 or y <= 0 or x + w >= width or y + h >= height:
            continue
        ys, xs = np.where(labels == i)
        out.append(cv2.convexHull(np.stack([xs, ys], 1).astype(np.float32)).reshape(-1, 2))
    return out


def _line_through(mask):
    """Ends and thickness of the long, thin shape in a mask, or None if it isn't one."""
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
    first, last = centre + along * t.min(), centre + along * t.max()
    return (float(first[0]), float(first[1])), (float(last[0]), float(last[1])), len(pts) / float(np.ptp(t))
