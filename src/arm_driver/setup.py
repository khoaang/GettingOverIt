from setuptools import setup

package_name = 'arm_driver'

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
    description='LeArm AI serial driver, kinematics, reachability and motion helpers',
    license='MIT',
    entry_points={
        'console_scripts': [
            'driver_node = arm_driver.driver_node:main',
        ],
    },
)
