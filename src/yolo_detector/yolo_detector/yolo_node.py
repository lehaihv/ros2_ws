import traceback

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
from ultralytics import YOLO


class YoloDetectorNode(Node):
    def __init__(self):
        super().__init__('yolo_detector_node')
        self.bridge = CvBridge()

        self.get_logger().info("Loading YOLO model...")
        self.model = YOLO('yolov8n.pt')
        self.get_logger().info("YOLO model loaded.")

        self.subscription = self.create_subscription(
            Image, '/camera/image_raw', self.listener_callback, 10)

        self.publisher = self.create_publisher(Image, '/camera/image_detected', 10)
        self.detection_publisher = self.create_publisher(String, '/vision/detections', 10)

        self.frame_count = 0
        self.get_logger().info("Ready. Waiting for frames on /camera/image_raw")

    def log_throttled(self, text):
        self.get_logger().info(text, throttle_duration_sec=2.0)

    def listener_callback(self, msg):
        # --- A: ROS -> OpenCV ---
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"CvBridge (in) {type(e).__name__}: {e}")
            return

        # --- B: PyTorch inference (CPU forced) ---
        try:
            results = self.model(cv_image, device='cpu', verbose=False)
        except Exception as e:
            self.get_logger().error(f"Inference {type(e).__name__}: {e}")
            return

        r = results[0]

        # --- C: extract semantic labels for the LLM brain ---
        if r.boxes is not None and len(r.boxes) > 0:
            names = [r.names[int(c)] for c in r.boxes.cls]
            detections = ", ".join(sorted(set(names)))
        else:
            detections = "Nothing detected"

        # THIS IS THE CRITICAL OUTPUT — publish it first, unconditionally
        self.detection_publisher.publish(String(data=detections))

        self.frame_count += 1
        self.log_throttled(f"[frame {self.frame_count}] detections: {detections}")

        # --- D: annotated image (optional debug visualisation) ---
        try:
            annotated = np.ascontiguousarray(r.plot())
            out_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            out_msg.header = msg.header
            self.publisher.publish(out_msg)
        except Exception:
            # Image publishing failed — that's OK, text detections already succeeded
            pass

def main(args=None):
    rclpy.init(args=args)
    node = YoloDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()