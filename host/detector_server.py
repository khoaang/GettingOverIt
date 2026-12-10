"""Open-vocabulary object detector (YOLO-World on the GPU) for the wrist camera's photos.

    host/.venv/bin/python host/detector_server.py      # serves http://localhost:8091

Runs on the host, not in the ROS container: the GPU needs a newer PyTorch than Python 3.8 allows.

POST /detect?classes=pen,box[&conf=0.05&imgsz=640]    body: a JPEG or PNG. Detections, best first:
                                                      label, confidence, box and centre (pixels)
"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from ultralytics import YOLOWorld

PORT = 8091
MODEL = os.environ.get('DETECTOR_MODEL', 'yolov8l-worldv2.pt')


class Detector:
    def __init__(self):
        local = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', MODEL)
        self.model = YOLOWorld(local if os.path.exists(local) else MODEL)
        self.lock = threading.Lock()   # one inference at a time; changing classes must not race it
        self.classes = None

    def detect(self, img, classes, conf, imgsz):
        t0 = time.time()
        with self.lock:
            if classes != self.classes:
                self.model.set_classes(classes)
                self.classes = classes
            res = self.model.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
        out = []
        for box, c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            x1, y1, x2, y2 = box
            out.append({'label': classes[int(k)], 'conf': round(c, 3),
                        'box': [round(v, 1) for v in box],
                        'center': [round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1)]})
        out.sort(key=lambda d: -d['conf'])
        return {'detections': out, 'ms': round((time.time() - t0) * 1000)}


def make_handler(det):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply(200, {'help': __doc__})

        def do_POST(self):
            url = urlparse(self.path)
            data = self.rfile.read(int(self.headers.get('Content-Length') or 0))
            if url.path != '/detect':
                return self.reply(404, {'error': 'unknown path'})
            q = parse_qs(url.query)
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            classes = [c for c in q.get('classes', [''])[0].split(',') if c]
            if img is None or not classes:
                return self.reply(400, {'error': 'send an image as the body and ?classes=...'})
            self.reply(200, det.detect(img, classes, float(q.get('conf', ['0.05'])[0]),
                                       int(q.get('imgsz', ['640'])[0])))
    return Handler


def main():
    det = Detector()
    # The first detection loads it onto the GPU (5.5 s): done here, not on a run's first look.
    det.detect(np.zeros((240, 320, 3), np.uint8), ['black disc'], 0.5, 640)
    server = ThreadingHTTPServer(('127.0.0.1', PORT), make_handler(det))
    server.daemon_threads = True
    print(f'detector ({MODEL}) at http://localhost:{PORT}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == '__main__':
    main()
