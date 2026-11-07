from setuptools import setup

package_name = 'goi_perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    tests_require=['pytest'],
    maintainer='EECS 106A team',
    maintainer_email='khoan@berkeley.edu',
    description='Overhead camera, AprilTag localization along the rail, object perception, calibration',
    license='MIT',
    entry_points={
        'console_scripts': [
            'camera_node = goi_perception.camera_node:main',
            'localization_node = goi_perception.localization_node:main',
            'perception_node = goi_perception.perception_node:main',
            'calibrate = goi_perception.calibrate:main',
        ],
    },
)
