"""What fetch remembers between runs, in ~/.cache/goi/fetch.json:

    {"pen": {"at": [x, y]}}       desk xy where it was last seen or put (None: in the gripper)
    {"pen": {"inside": "bowl"}}   dropped into something

Every note also gets the time it was written.
"""
import json
import os
import time

MEMORY = os.path.expanduser('~/.cache/goi/fetch.json')


def recall(name, path=MEMORY):
    try:
        with open(path) as f:
            note = json.load(f).get(name)
    except (OSError, ValueError):
        return {}
    return note if isinstance(note, dict) else {}


def remember(name, path=MEMORY, **note):
    try:
        with open(path) as f:
            memory = {key: old for key, old in json.load(f).items() if isinstance(old, dict)}
    except (OSError, ValueError):
        memory = {}
    for key, value in note.items():
        if hasattr(value, 'tolist'):        # a numpy array or number
            value = value.tolist()
        if isinstance(value, (tuple, list)):
            note[key] = [round(float(v), 3) for v in value]
        elif isinstance(value, float):
            note[key] = round(value, 3)
    memory[name] = dict(note, time=time.strftime('%Y-%m-%d %H:%M:%S'))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Written whole, then put in place: a note that couldn't be written once cut the file off
    # halfway and everything remembered was lost (2026-12-08).
    with open(path + '.new', 'w') as f:
        json.dump(memory, f)
    os.replace(path + '.new', path)
