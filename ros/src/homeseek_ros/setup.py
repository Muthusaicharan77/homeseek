from setuptools import find_packages, setup

package_name = "homeseek_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="the author",
    maintainer_email="author@example.com",
    description="ROS 2 nodes of homeseek",
    license="MIT",
    extras_require={"test": ["pytest"]},
)
