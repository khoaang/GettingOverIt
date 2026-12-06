"""Load goi_bringup/config/*.yaml from the install space, or the source tree if not built."""
import os

import yaml

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'goi_bringup', 'config')


def config_path(name):
    try:
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory('goi_bringup'), 'config', name)
        if os.path.exists(path):
            return path
    except Exception:  # not built / no ament: tests run from the source tree
        pass
    return os.path.normpath(os.path.join(_SRC, name))


def load(name, path=None):
    with open(path or config_path(name)) as f:
        return yaml.safe_load(f)
