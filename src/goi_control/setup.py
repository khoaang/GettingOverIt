from setuptools import setup

package_name = 'goi_control'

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
    description='Locomotion (push strokes along the rail), manipulation (pick/place) and the task planner',
    license='MIT',
    entry_points={
        'console_scripts': [
            'locomotion_node = goi_control.locomotion_node:main',
            'single_stroke = goi_control.locomotion_node:single_stroke_main',
            'manipulation_node = goi_control.manipulation_node:main',
            'task_planner = goi_control.task_planner_node:main',
            'fetch = goi_control.fetch:main',
        ],
    },
)
