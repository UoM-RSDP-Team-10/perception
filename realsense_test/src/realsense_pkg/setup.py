from setuptools import find_packages, setup

package_name = 'realsense_pkg'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='student',
    maintainer_email='zayed.mohamed@postgrad.manchester.ac.uk',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'realsense_node = realsense_pkg.realsense_node:main',
            'harris_corner_node = realsense_pkg.harris_corner_node:main',
            'harris_platform_calibration = realsense_pkg.harris_platform_calibration:main',
        ],
    },
)
