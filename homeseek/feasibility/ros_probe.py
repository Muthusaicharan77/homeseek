"""ROS 2 bridge probe: Habitat depth images to a ROS 2 subscriber.

Habitat-sim 0.3.3 is built for Python 3.9 only and RoboStack's Jazzy for 3.11 / 3.12, so the
default layout is two conda environments joined by ZeroMQ (``two_env_zmq``):

  habitat env:  sender      renders 256x256 depth, pushes [header, float32 bytes] over ZeroMQ
  ROS env:      bridge      pulls them and publishes sensor_msgs/Image (32FC1) on /depth
  ROS env:      subscriber  receives /depth, checks every image, prints METRICS

If one environment holds both (``same_env``), the sender publishes on /depth itself
(``sender --direct``) and there is no bridge process.

  python -m homeseek.feasibility.ros_probe subscriber --n 200 --bridge two_env_zmq
  python -m homeseek.feasibility.ros_probe bridge
  python -m homeseek.feasibility.ros_probe sender --data DIR --n 200 [--direct]
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

from homeseek.feasibility import emit, python_version

TOPIC = "/depth"
ZMQ_ADDR = "tcp://127.0.0.1:5557"
SIZE = 256


def _qos():
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

    return QoSProfile(depth=10, history=HistoryPolicy.KEEP_LAST,
                      reliability=ReliabilityPolicy.RELIABLE)


def _image_msg(node, header: dict[str, Any], payload: bytes):
    from array import array

    from sensor_msgs.msg import Image

    msg = Image()
    msg.header.stamp = node.get_clock().now().to_msg()
    # frame index, sender wall time and mean depth travel in frame_id for the checks
    msg.header.frame_id = "{i}|{t}|{mean}".format(**header)
    msg.height, msg.width = SIZE, SIZE
    msg.encoding, msg.is_bigendian, msg.step = "32FC1", 0, SIZE * 4
    msg.data = array("B", payload)
    return msg


def _wait_for_subscriber(node, pub, timeout: float = 120.0) -> None:
    import rclpy

    t0 = time.time()
    while pub.get_subscription_count() == 0:
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.time() - t0 > timeout:
            raise RuntimeError(f"no subscriber on {TOPIC} after {timeout:.0f} s")


def subscriber(n: int, bridge: str, timeout: float) -> dict[str, Any]:
    import numpy as np
    import rclpy
    from sensor_msgs.msg import Image

    rclpy.init()
    node = rclpy.create_node("homeseek_depth_sub")
    times, lat, bad = [], [], []

    def on_image(msg) -> None:
        now = time.time()
        i, t_sent, mean = msg.header.frame_id.split("|")
        d = np.frombuffer(bytes(msg.data), dtype=np.float32)
        ok = (msg.height, msg.width, msg.encoding, d.size) == (SIZE, SIZE, "32FC1", SIZE * SIZE)
        if not ok or abs(float(d.mean()) - float(mean)) > 1e-4:
            bad.append(int(i))
        times.append(now)
        lat.append(now - float(t_sent))

    node.create_subscription(Image, TOPIC, on_image, _qos())
    print("subscriber ready", flush=True)
    t0 = time.time()
    while len(times) < n and time.time() - t0 < timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
        if times and time.time() - times[-1] > 15.0:  # sender done, the rest was dropped
            break
    node.destroy_node()
    rclpy.shutdown()
    got = len(times)
    hz = (got - 1) / (times[-1] - times[0]) if got > 1 else 0.0
    return {"bridge": bridge, "bridge_depth_hz": round(hz, 1), "bridge_received": got,
            "bridge_sent": n, "bridge_bad_images": len(bad),
            "bridge_latency_ms_mean": round(1000 * float(np.mean(lat)), 2) if lat else None,
            "bridge_latency_ms_p95": round(1000 * float(np.percentile(lat, 95)), 2)
            if lat else None,
            "ros_env_python": python_version()}


def bridge(timeout: float) -> int:
    import rclpy
    import zmq
    from sensor_msgs.msg import Image

    rclpy.init()
    node = rclpy.create_node("homeseek_zmq_bridge")
    pub = node.create_publisher(Image, TOPIC, _qos())
    _wait_for_subscriber(node, pub)
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PULL)
    sock.setsockopt(zmq.RCVTIMEO, int(timeout * 1000))
    sock.bind(ZMQ_ADDR)
    print("bridge ready", flush=True)
    count = 0
    while True:
        header_raw, payload = sock.recv_multipart()
        header = json.loads(header_raw)
        if header.get("end"):
            break
        pub.publish(_image_msg(node, header, payload))
        count += 1
    time.sleep(1.0)  # let the last messages leave before the node goes away
    sock.close()
    ctx.term()
    node.destroy_node()
    rclpy.shutdown()
    print(f"bridge published {count}", flush=True)
    return count


def sender(data: Path, n: int, direct: bool) -> float:
    """Render n depth images in Habitat and send them on; returns the render+send rate."""
    from homeseek.feasibility import habitat_probe as hp

    hp.setup_gpu_egl()
    sim = hp.make_sim(data, SIZE, SIZE, depth_only=True)
    hp.place_agent(sim)
    if direct:
        import rclpy
        from sensor_msgs.msg import Image

        rclpy.init()
        node = rclpy.create_node("homeseek_habitat_pub")
        pub = node.create_publisher(Image, TOPIC, _qos())
        _wait_for_subscriber(node, pub)

        def send(header, payload):
            pub.publish(_image_msg(node, header, payload))
    else:
        import zmq

        ctx = zmq.Context()
        sock = ctx.socket(zmq.PUSH)
        sock.connect(ZMQ_ADDR)

        def send(header, payload):
            sock.send_multipart([json.dumps(header).encode(), payload])

    t0 = time.time()
    for i, a in enumerate(hp.random_actions(n)):
        depth = sim.step(a)["depth"].astype("float32")
        send({"i": i, "t": time.time(), "mean": float(depth.mean())}, depth.tobytes())
    rate = n / (time.time() - t0)
    if direct:
        time.sleep(1.0)
        node.destroy_node()
        rclpy.shutdown()
    else:
        sock.send_multipart([json.dumps({"end": True}).encode(), b""])
        sock.close(linger=5000)
        ctx.term()
    sim.close()
    print(f"sender rate {rate:.1f} images/s", flush=True)
    return rate


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="role", required=True)
    s = sub.add_parser("subscriber")
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--bridge", choices=["same_env", "two_env_zmq"], required=True)
    s.add_argument("--timeout", type=float, default=300.0)
    b = sub.add_parser("bridge")
    b.add_argument("--timeout", type=float, default=300.0)
    p = sub.add_parser("sender")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--direct", action="store_true")
    a = ap.parse_args()
    if a.role == "subscriber":
        m = subscriber(a.n, a.bridge, a.timeout)
        emit(m)
        if m["bridge_received"] < a.n // 2 or m["bridge_bad_images"]:
            raise SystemExit("received {} of {} images, {} bad".format(
                m["bridge_received"], a.n, m["bridge_bad_images"]))
    elif a.role == "bridge":
        bridge(a.timeout)
    else:
        sender(a.data, a.n, a.direct)


if __name__ == "__main__":
    main()
