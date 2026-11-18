"""Publish Harris corners and an annotated RealSense colour image."""

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PointStamped
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from .harris_corners import COLOUR_RANGES, detect_block_corners


class HarrisCornerNode(Node):
    """Detect one corner per block and publish image-pixel coordinates."""

    def __init__(self):
        """Read detection parameters and connect the ROS topics."""
        super().__init__('harris_corner_node')
        self.declare_parameter('image_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('min_block_area', 150.0)
        self.declare_parameter('max_box_fraction', 0.10)

        self.min_block_area = self.get_parameter('min_block_area').value
        self.max_box_fraction = self.get_parameter('max_box_fraction').value
        if self.min_block_area <= 0 or not 0 < self.max_box_fraction <= 1:
            raise ValueError(
                'min_block_area must be positive and '
                'max_box_fraction must be in (0, 1].'
            )

        self.bridge = CvBridge()
        self.corner_publishers = {
            colour: self.create_publisher(PointStamped, f'~/{colour}_corner', 10)
            for colour in COLOUR_RANGES
        }
        self.image_publisher = self.create_publisher(Image, '~/image_annotated', 10)
        topic = self.get_parameter('image_topic').value
        self.subscription = self.create_subscription(
            Image, topic, self._on_image, qos_profile_sensor_data
        )
        self.get_logger().info(f'Detecting coloured block corners on {topic}')

    def _on_image(self, message):
        try:
            frame = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
        except CvBridgeError as error:
            self.get_logger().warning(f'Cannot read camera image: {error}')
            return

        corners = detect_block_corners(
            frame, self.min_block_area, self.max_box_fraction
        )
        annotated = frame.copy()
        for colour, (x, y) in corners.items():
            point = PointStamped()
            point.header = message.header
            point.point.x = float(x)
            point.point.y = float(y)
            point.point.z = 0.0
            self.corner_publishers[colour].publish(point)
            cv2.circle(annotated, (x, y), 6, (0, 0, 0), 3)
            cv2.circle(annotated, (x, y), 6, (255, 255, 255), 1)
            label = (max(0, x - 25), max(16, y - 10))
            cv2.putText(
                annotated, colour, label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3
            )
            cv2.putText(
                annotated, colour, label, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1
            )

        overlay = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
        overlay.header = message.header
        self.image_publisher.publish(overlay)


def main(args=None):
    """Run the Harris corner detector until ROS shuts down."""
    rclpy.init(args=args)
    node = None
    try:
        node = HarrisCornerNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
