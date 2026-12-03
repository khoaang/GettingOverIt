from setuptools import setup

package_name = 'goi_model'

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
    description='System model: PoE kinematics on the rail, push-stroke statics, rail EKF, K210 eye-in-hand camera',
    license='MIT',
    entry_points={
        'console_scripts': [
            'stroke_check = goi_model.statics:main',
            'rail_sim = goi_model.sim:main',
        ],
    },
)
