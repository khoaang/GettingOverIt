from goi_control.memory import recall, remember


def test_memory_keeps_each_thing_separately(tmp_path):
    path = str(tmp_path / 'goi' / 'fetch.json')
    assert recall('cube', path) == {}
    remember('cube', path, at=(0.2004, 0.4502))
    remember('bowl', path, at=(0.25, 0.10))
    assert recall('cube', path)['at'] == [0.2, 0.45]
    remember('cube', path, at=None)          # picked up
    assert recall('cube', path)['at'] is None and recall('bowl', path)['at'] == [0.25, 0.1]


def test_numbers_are_rounded_to_the_mm(tmp_path):
    path = str(tmp_path / 'fetch.json')
    remember('bowl', path, at=(0.31234, 0.2), height=0.0612)
    assert recall('bowl', path)['at'] == [0.312, 0.2] and recall('bowl', path)['height'] == 0.061


def test_record_writes_log_events_and_photos(tmp_path):
    import json
    import numpy as np
    from goi_control.record import Record
    r = Record(str(tmp_path))
    r.log('hello')
    name = r.photo(np.zeros((4, 4, 3), np.uint8), s=0.3)
    r.event('rail', s=np.float64(0.25))
    events = [json.loads(line) for line in open(f'{r.dir}/events.jsonl')]
    assert [e['kind'] for e in events] == ['photo', 'rail'] and events[0]['file'] == name
    assert 'hello' in open(f'{r.dir}/log.txt').read()
