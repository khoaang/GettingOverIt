"""Open-vocabulary object detector for the overhead camera (YOLO-World on the GPU).

    detector/.venv/bin/python detector/detector_server.py      # serves http://localhost:8091

Runs on the host (not in the ROS container: the GPU needs a newer PyTorch than Python 3.8
allows). Frames come from camera_node's http://localhost:8080/frame.jpg.

It detects continuously in the background (up to MAX_HZ) and draws its boxes into the camera
view (camera_node's /annotations, layer "detector"), so /detect normally answers instantly.

GET  /detect[?conf=0.15]   detections in the latest frame: label, confidence, box and centre (pixels)
GET  /detect.jpg           the frame with the detections drawn
GET  /classes              current vocabulary
POST /classes              {"classes": ["lime", "coffee mug", ...]} to change it
POST /detect?classes=pen,bowl[&conf=0.05&imgsz=640]   detections in the JPEG sent as the body
                           (the wrist camera's photos, from goi_control fetch)
"""
import json
import os
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from ultralytics import YOLOWorld

PORT = 8091
FRAME_URL = 'http://localhost:8080/frame.jpg'
OVERLAY_URL = 'http://localhost:8080/annotations?layer=detector&ttl=1.0'
MAX_HZ = 20
LOOP_CONF = 0.15
COLOR = [255, 200, 0]   # BGR
MODEL = os.environ.get('DETECTOR_MODEL', 'yolov8l-worldv2.pt')
DEFAULT_CLASSES = ['lime', 'pill bottle', 'white mug', 'tape measure', 'laptop', 'hand']
IMGSZ = 1280      # objects are small in a 1920x1080 overhead view; the default 640 loses them


class Detector:
    def __init__(self):
        here = os.path.dirname(os.path.abspath(__file__))
        self.model = YOLOWorld(os.path.join(here, 'models', MODEL) if os.path.exists(
            os.path.join(here, 'models', MODEL)) else MODEL)
        self.lock = threading.Lock()   # one inference at a time; set_classes must not race it
        self.latest = None             # (time, result) from the background loop
        self.set_classes(DEFAULT_CLASSES)
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        """Detect on every frame and draw the boxes into the camera view."""
        warned = 0.0
        while True:
            t0 = time.time()
            try:
                result = self.detect(self.frame(), LOOP_CONF)
                self.latest = (time.time(), result)
                overlay = [{'type': 'box', 'xyxy': d['box'], 'color': COLOR, 'width': 2,
                            'label': f"{d['label']} {d['conf']:.2f}"} for d in result['detections']]
                req = urllib.request.Request(OVERLAY_URL, data=json.dumps(overlay).encode(),
                                             headers={'Content-Type': 'application/json'})
                try:
                    urllib.request.urlopen(req, timeout=1).read()
                except OSError as e:   # e.g. an older camera_node without /annotations: keep detecting
                    if time.time() - warned > 10:
                        print(f'detector: could not draw into the camera view ({e})', flush=True)
                        warned = time.time()
            except OSError as e:   # no camera frame
                if time.time() - warned > 10:
                    print(f'detector loop: {e}', flush=True)
                    warned = time.time()
                time.sleep(1.0)
            time.sleep(max(0.0, 1.0 / MAX_HZ - (time.time() - t0)))

    def set_classes(self, classes):
        with self.lock:
            self.model.set_classes(list(classes))
            self.classes = list(classes)

    def frame(self):
        data = urllib.request.urlopen(FRAME_URL, timeout=3).read()
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

    def detect(self, img, conf=0.15, imgsz=IMGSZ, classes=None):
        t0 = time.time()
        with self.lock:
            if classes and list(classes) != self.classes:
                self.model.set_classes(list(classes))
                self.classes = list(classes)
            res = self.model.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
            names = self.classes
        out = []
        for box, c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            x1, y1, x2, y2 = box
            out.append({'label': names[int(k)], 'conf': round(c, 3),
                        'box': [round(v, 1) for v in box],
                        'center': [round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1)]})
        out.sort(key=lambda d: -d['conf'])
        return {'detections': out, 'width': img.shape[1], 'height': img.shape[0],
                'ms': round((time.time() - t0) * 1000), 'classes': names}

    def draw(self, img, result):
        for d in result['detections']:
            x1, y1, x2, y2 = map(int, d['box'])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 255), 3)
            cv2.putText(img, f"{d['label']} {d['conf']:.2f}", (x1, max(30, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 255), 2)
        return img


def make_handler(det):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, body, ctype='application/json'):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            q = parse_qs(url.query)
            conf = float(q.get('conf', ['0.15'])[0])
            try:
                if url.path == '/':
                    self.reply(200, {'help': __doc__})
                elif url.path == '/classes':
                    self.reply(200, {'classes': det.classes})
                elif url.path == '/detect' and det.latest and time.time() - det.latest[0] < 0.5 and conf >= LOOP_CONF:
                    t, result = det.latest   # fresh from the background loop
                    dets = [d for d in result['detections'] if d['conf'] >= conf]
                    self.reply(200, dict(result, detections=dets, age_ms=round((time.time() - t) * 1000)))
                elif url.path in ('/detect', '/detect.jpg'):
                    img = det.frame()
                    result = det.detect(img, conf)
                    if url.path == '/detect':
                        self.reply(200, result)
                    else:
                        jpg = cv2.imencode('.jpg', det.draw(img, result), [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
                        self.reply(200, jpg.tobytes(), 'image/jpeg')
                else:
                    self.reply(404, {'error': 'unknown path; GET / for help'})
            except OSError as e:
                self.reply(503, {'error': f'no camera frame ({e}); is camera_node running?'})

        def do_POST(self):
            url = urlparse(self.path)
            data = self.rfile.read(int(self.headers.get('Content-Length') or 0))
            if url.path == '/detect':
                q = parse_qs(url.query)
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    return self.reply(400, {'error': 'body must be a JPEG or PNG'})
                classes = [c for c in q.get('classes', [''])[0].split(',') if c]
                return self.reply(200, det.detect(img, float(q.get('conf', ['0.05'])[0]),
                                                  int(q.get('imgsz', ['640'])[0]), classes))
            if url.path != '/classes':
                return self.reply(404, {'error': 'unknown path'})
            try:
                body = json.loads(data or b'{}')
                classes = [str(c) for c in body['classes']]
            except (ValueError, KeyError, TypeError):
                return self.reply(400, {'error': 'body must be {"classes": [...]}'})
            det.set_classes(classes)
            self.reply(200, {'classes': det.classes})
    return Handler


def main():
    det = Detector()
    server = ThreadingHTTPServer(('127.0.0.1', PORT), make_handler(det))
    server.daemon_threads = True
    print(f'detector ({MODEL}) at http://localhost:{PORT}, classes {det.classes}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == '__main__':
    main()
