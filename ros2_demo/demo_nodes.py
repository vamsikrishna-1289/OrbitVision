#!/usr/bin/env python3
"""Three ROS 2 nodes: camera -> pose estimator -> trust check.

    source /opt/ros/*/setup.bash
    python3 demo_nodes.py

Needs ../web/model.onnx, ../web/config.json and ../web/frames/ (made by export_demo.py).
"""
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import rclpy
from geometry_msgs.msg import Point, PoseStamped
from PIL import Image as PILImage
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

WEB = Path(__file__).resolve().parent.parent / "web"
CONFIG = json.loads((WEB / "config.json").read_text())


def pose_message(header, t, q):
    message = PoseStamped()
    message.header = header
    p, o = message.pose.position, message.pose.orientation
    p.x, p.y, p.z = (float(v) for v in t)
    o.w, o.x, o.y, o.z = (float(v) for v in q)
    return message


def body_axes(q):
    w, x, y, z = q
    return [(1 - 2*(y*y + z*z), 2*(x*y + w*z), 2*(x*z - w*y)),
            (2*(x*y - w*z), 1 - 2*(x*x + z*z), 2*(y*z + w*x)),
            (2*(x*z + w*y), 2*(y*z - w*x), 1 - 2*(x*x + y*y))]


class Camera(Node):
    """Publishes the sample frames one by one, with the true pose for comparison."""

    def __init__(self):
        super().__init__("camera_node")
        self.images = self.create_publisher(Image, "/camera/image", 10)
        self.truth = self.create_publisher(PoseStamped, "/pose/truth", 10)
        self.declare_parameter("period", 2.0)
        self.index = 0
        self.timer = self.create_timer(self.get_parameter("period").value, self.tick)

    def tick(self):
        if self.index >= len(CONFIG["frames"]):
            self.get_logger().info("Clip finished. Press Ctrl+C.")
            self.timer.cancel()
            return
        frame = CONFIG["frames"][self.index]
        pixels = np.asarray(PILImage.open(WEB / "frames" / f"{frame['name']}.png").convert("RGB"))
        message = Image()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "camera"
        message.height, message.width = pixels.shape[:2]
        message.encoding = "rgb8"
        message.step = 3 * message.width
        message.data = pixels.tobytes()
        self.truth.publish(pose_message(message.header, frame["t"], frame["q"]))
        self.images.publish(message)
        self.index += 1


class PoseEstimator(Node):
    """Runs the model on each image."""

    def __init__(self):
        super().__init__("pose_node")
        self.session = ort.InferenceSession(str(WEB / "model.onnx"), providers=["CPUExecutionProvider"])
        self.previous = np.zeros(4, dtype=np.float32)
        self.result = self.create_publisher(String, "/pose/result", 10)
        self.estimate = self.create_publisher(PoseStamped, "/pose/estimate", 10)
        self.create_subscription(Image, "/camera/image", self.on_image, 10)

    def on_image(self, message):
        pixels = np.frombuffer(bytes(message.data), dtype=np.uint8)
        pixels = pixels.reshape(message.height, message.width, 3)
        image = (pixels.astype(np.float32) / 255).transpose(2, 0, 1)[None]
        t, q, _, score = self.session.run(None, {"image": image, "previous": self.previous})
        self.previous = q.astype(np.float32)
        self.estimate.publish(pose_message(message.header, t, q))
        stamp = message.header.stamp
        self.result.publish(String(data=json.dumps(
            {"stamp": [stamp.sec, stamp.nanosec], "t": t.tolist(), "q": q.tolist(),
             "score": float(score)})))


class TrustCheck(Node):
    """Says whether to trust the estimate and draws arrows for RViz."""

    def __init__(self):
        super().__init__("trust_node")
        self.truths = {}
        self.count = 0
        self.status = self.create_publisher(String, "/pose/trust", 10)
        self.markers = self.create_publisher(MarkerArray, "/pose/markers", 10)
        self.create_subscription(PoseStamped, "/pose/truth", self.on_truth, 10)
        self.create_subscription(String, "/pose/result", self.on_result, 10)

    def on_truth(self, message):
        self.truths[(message.header.stamp.sec, message.header.stamp.nanosec)] = message.pose

    def arrows(self, space, t, q, thick, alpha):
        out = []
        for i, direction in enumerate(body_axes(q)):
            marker = Marker()
            marker.header.frame_id = "camera"
            marker.ns, marker.id, marker.type = space, i, Marker.ARROW
            marker.points = [Point(x=float(t[0]), y=float(t[1]), z=float(t[2])),
                             Point(x=float(t[0] + direction[0]), y=float(t[1] + direction[1]),
                                   z=float(t[2] + direction[2]))]
            marker.scale.x, marker.scale.y, marker.scale.z = thick, 2.5 * thick, 0.2
            marker.color.r, marker.color.g, marker.color.b = (float(i == k) for k in range(3))
            marker.color.a = alpha
            marker.pose.orientation.w = 1.0
            out.append(marker)
        return out

    def on_result(self, message):
        result = json.loads(message.data)
        trusted = result["score"] <= CONFIG["threshold"]
        self.status.publish(String(data="TRUSTED" if trusted else "NOT TRUSTED"))
        self.count += 1
        t, q = result["t"], result["q"]
        markers = self.arrows("model", t, q, 0.08, 1.0)
        note = ""
        truth = self.truths.pop(tuple(result["stamp"]), None)
        if truth is not None:
            p, o = truth.position, truth.orientation
            true_q = (o.w, o.x, o.y, o.z)
            dot = min(1.0, abs(sum(a * b for a, b in zip(q, true_q))))
            note = f"error {math.degrees(2 * math.acos(dot)):.0f} deg"
            markers += self.arrows("true", (p.x, p.y, p.z), true_q, 0.04, 0.45)

        label = Marker()
        label.header.frame_id = "camera"
        label.ns, label.id, label.type = "label", 0, Marker.TEXT_VIEW_FACING
        label.pose.position = Point(x=float(t[0]), y=float(t[1]) - 1.6, z=float(t[2]))
        label.pose.orientation.w = 1.0
        label.scale.z = 0.35
        label.color.r, label.color.g, label.color.a = (0.1 if trusted else 1.0), (1.0 if trusted else 0.1), 1.0
        verdict = "TRUSTED" if trusted else "NOT TRUSTED"
        # RViz draws very wide spaces, so the label uses two lines and no spaces
        label.text = verdict.replace(" ", "-") + (f"\n{note.replace(' ', '-')}" if note else "")
        markers.append(label)
        self.markers.publish(MarkerArray(markers=markers))
        self.get_logger().info(
            f"Frame {self.count} | distance {math.hypot(*t):.1f} m | {verdict}  {note}")


def main():
    rclpy.init()
    executor = SingleThreadedExecutor()
    for node in (PoseEstimator(), TrustCheck(), Camera()):
        executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
