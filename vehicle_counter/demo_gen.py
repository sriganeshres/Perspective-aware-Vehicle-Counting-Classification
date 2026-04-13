"""
demo_gen.py  –  Generate a synthetic traffic video for demonstration/testing.

Creates coloured rectangles of three sizes (bike/car/truck) moving
downward across a gradient background with mild perspective scaling.
No external datasets needed for a quick end-to-end test.
"""

import cv2
import numpy as np
import random


def generate_demo_video(output_path: str, n_vehicles: int = 30,
                        fps: int = 20, duration_sec: int = 15,
                        width: int = 960, height: int = 540):
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out    = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_frames = fps * duration_sec

    # Vehicle templates: (type, w_range, h_range, color_bgr)
    templates = [
        ("bike",  (18, 30), (30, 50),  (0, 165, 255)),
        ("car",   (50, 80), (35, 55),  (0, 200, 255)),
        ("truck", (80,120), (55, 90),  (100, 255, 100)),
    ]

    # Background — simple road texture
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    bg[:] = (60, 60, 60)
    # Lane markings
    for x in [width//4, width//2, 3*width//4]:
        for y in range(0, height, 40):
            cv2.rectangle(bg, (x-2, y), (x+2, y+20), (200, 200, 200), -1)

    # Active vehicles: list of dicts
    vehicles = []
    spawn_interval = total_frames // n_vehicles

    for frame_idx in range(total_frames):
        frame = bg.copy()

        # Spawn new vehicle
        if frame_idx % max(spawn_interval, 1) == 0 and len(vehicles) < 8:
            ttype, (w0, w1), (h0, h1), color = random.choice(templates)
            lane_x = random.choice([width//6, width//3, width//2,
                                    2*width//3, 5*width//6])
            speed  = random.uniform(3.0, 7.0)
            w_px   = random.randint(w0, w1)
            h_px   = random.randint(h0, h1)
            vehicles.append({
                "type": ttype, "cx": lane_x, "cy": -h_px,
                "w": w_px, "h": h_px, "speed": speed,
                "color": color,
            })

        # Update and draw vehicles
        alive = []
        for v in vehicles:
            # Perspective scale — vehicle gets bigger as it moves down
            scale = 0.5 + (v["cy"] / height) * 0.8
            scale = max(0.3, min(scale, 1.5))
            sw, sh = int(v["w"] * scale), int(v["h"] * scale)
            cx, cy = int(v["cx"]), int(v["cy"])

            # Draw with some noise
            x1, y1 = cx - sw//2, cy - sh//2
            x2, y2 = cx + sw//2, cy + sh//2
            # Shadow
            cv2.rectangle(frame, (x1+3, y1+3), (x2+3, y2+3),
                          (20, 20, 20), -1)
            # Body
            cv2.rectangle(frame, (x1, y1), (x2, y2), v["color"], -1)
            # Windshield highlight
            mid_x = (x1 + x2) // 2
            cv2.rectangle(frame, (mid_x - sw//5, y1 + sh//5),
                          (mid_x + sw//5, y1 + sh//2),
                          (220, 220, 255), -1)

            v["cy"] += v["speed"]
            if v["cy"] < height + 100:
                alive.append(v)

        vehicles = alive

        # Add slight Gaussian noise for realism
        noise = np.random.randint(0, 15, frame.shape, dtype=np.uint8)
        frame = cv2.add(frame, noise)

        out.write(frame)

    out.release()
    print(f"[DemoGen] Saved {total_frames} frames to {output_path}")


if __name__ == "__main__":
    generate_demo_video("/tmp/demo_traffic.avi")
    print("Done.")
