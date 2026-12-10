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
    description='Fetch: find, pick, carry along the rail by push strokes, and place',
    license='MIT',
    entry_points={
        'console_scripts': [
            'fetch = goi_control.fetch:main',
            'charge = goi_control.charge:main',
            'tidy = goi_control.tidy:main',
            'throw = goi_control.throw:main',
        ],
    },
)
