"""A record of one run, in ~/goi_runs/<date>_<time>/:

    log.txt        every log line, with seconds since the start
    events.jsonl   one JSON object per line: rail readings, bursts, photos, detections, grasps
    NNN.jpg        every wrist camera picture, numbered in order (events.jsonl says what for)
"""
import json
import os
import time

import cv2

RUNS = os.path.expanduser('~/goi_runs')


class Record:
    def __init__(self, root=RUNS):
        self.dir = os.path.join(root, time.strftime('%Y-%m-%d_%H-%M-%S'))
        os.makedirs(self.dir, exist_ok=True)
        self.start, self.photos = time.time(), 0

    def _append(self, name, line):
        with open(os.path.join(self.dir, name), 'a') as f:
            f.write(line + '\n')

    def log(self, text):
        self._append('log.txt', f'{time.time() - self.start:7.1f}  {text}')

    def event(self, kind, **data):
        self._append('events.jsonl', json.dumps(dict(t=round(time.time() - self.start, 2), kind=kind, **data),
                                                default=float))

    def photo(self, img, **note):
        self.photos += 1
        name = f'{self.photos:03d}.jpg'
        cv2.imwrite(os.path.join(self.dir, name), img)
        self.event('photo', file=name, **note)
        return name
