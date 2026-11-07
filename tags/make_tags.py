"""Make AprilTag (36h11) label images for the 1.5 x 2 in roll: 38.1 x 50.8 mm, portrait, 300 dpi.

    python3 tags/make_tags.py        # writes tags/label_*.png and checks that each decodes

Large labels: one tag, cell 40 px (3.39 mm), black square 27.1 mm.
Medium labels: two tags, cell 29 px (2.46 mm), black square 19.7 mm.
Every tag has a one-cell white border (the quiet zone the detector needs).
"""
import os

import cv2
import numpy as np

DPI = 300
W, H = 450, 600                       # 38.1 x 50.8 mm
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
OUT = os.path.dirname(os.path.abspath(__file__))


def tag(tag_id, cell):
    """Tag with its one-cell white border, as a uint8 image (0 black, 255 white)."""
    inner = cv2.aruco.drawMarker(DICT, tag_id, 8 * cell)  # 8 cells: 1 black border + 6x6 data + 1 border
    return cv2.copyMakeBorder(inner, cell, cell, cell, cell, cv2.BORDER_CONSTANT, value=255)


def label(name, items, cell, big_text):
    img = np.full((H, W), 255, np.uint8)
    n = len(items)
    slot = H // n
    for i, tag_id in enumerate(items):
        t = tag(tag_id, cell)
        y = i * slot + (slot - t.shape[0]) // 2
        x = 25 if n > 1 else (W - t.shape[1]) // 2
        img[y:y + t.shape[0], x:x + t.shape[1]] = t
        text = str(tag_id)
        if n > 1:  # ID beside the tag
            cv2.putText(img, text, (x + t.shape[1] + 12, y + t.shape[0] // 2 + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 4)
        else:      # ID below the tag
            cv2.putText(img, f'ID {text}', (x + 10, y + t.shape[0] + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 0, 3)
    img = np.where(img > 127, 255, 0).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, f'label_{name}.png'), img)
    return img


def check(img, ids):
    det = cv2.aruco.ArucoDetector if hasattr(cv2.aruco, 'ArucoDetector') else None
    big = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)  # about what the camera sees
    corners, found, _ = cv2.aruco.detectMarkers(big, DICT)
    return sorted(int(i) for i in (found.ravel() if found is not None else [])) == sorted(ids)


def main():
    made = []
    for i in (0, 1, 2, 3):                       # table
        made.append((f'large_{i}', [i], label(f'large_{i}', [i], 40, True)))
    for pair in ((10, 11), (20, 21), (22, 23)):  # gripper / base, objects and zones
        name = f'medium_{pair[0]}_{pair[1]}'
        made.append((name, list(pair), label(name, list(pair), 29, False)))
    for name, ids, img in made:
        print(f'{name}: {"decodes" if check(img, ids) else "DOES NOT DECODE"} ids={ids}')


if __name__ == '__main__':
    main()
