import os
import csv
import time
import cv2
import numpy as np
from math import hypot
import zxingcpp
import pyrealsense2 as rs
from rembg import remove, new_session

# ============================================================
# DropGuard -- RealSense + rembg pipeline
# - rembg (U2Net) segments the package from the RealSense color stream,
#   regardless of background clutter
# - real-world width/length come from the camera's own intrinsics +
#   depth at the object (no manual pixel/cm calibration needed)
# - real-world height comes from RealSense depth: BELT_DISTANCE_M minus
#   the object's measured depth
# - depth is also used to strip shadows out of the rembg mask (a shadow
#   has color contrast but no height off the belt)
# - QR is detected every frame; its region is masked OUT of the object
#   mask so it's never mistaken for the package itself
# - On a scan interval, looks up the scanned parcel ID in parcels.csv,
#   checks measured weight against expected weight (tolerance), computes
#   volume from L x W x H, and flags density outliers
# ============================================================

PARCEL_CSV = "parcels.csv"

def dist(p1, p2):
    return hypot(p1[0] - p2[0], p1[1] - p2[1])

MIN_AREA_PERCENT = 0.20
DOWNSCALE_WIDTH = 320
QR_MASK_PAD_PX = 15   # padding around QR polygon so its blurred edges don't leak into the object mask

# plausible parcel size bounds (cm) -- filters out obvious bad reads
# (depth dropouts, noise blobs) before they're shown or used
MIN_DIM_CM = 1.0
MAX_DIM_CM = 100.0

# ----------------------------
# rembg session (loaded once)
# ----------------------------
print("Loading rembg model (first run downloads weights)...")
rembg_session = new_session("u2netp")

# ----------------------------
# EMA tracking
# ----------------------------
SMOOTH_ALPHA = 0.35
tracked = {}
next_id = 0

def match_and_smooth(cx, cy, w, h, angle):
    global next_id
    best_id, best_dist = None, None
    for tid, (pcx, pcy, pw, ph, pangle) in tracked.items():
        d = dist((cx, cy), (pcx, pcy))
        if d < max(w, h, pw, ph) and (best_dist is None or d < best_dist):
            best_id, best_dist = tid, d
    if best_id is None:
        best_id = next_id
        next_id += 1
        tracked[best_id] = (cx, cy, w, h, angle)
    else:
        pcx, pcy, pw, ph, pangle = tracked[best_id]
        cx = SMOOTH_ALPHA * cx + (1 - SMOOTH_ALPHA) * pcx
        cy = SMOOTH_ALPHA * cy + (1 - SMOOTH_ALPHA) * pcy
        w = SMOOTH_ALPHA * w + (1 - SMOOTH_ALPHA) * pw
        h = SMOOTH_ALPHA * h + (1 - SMOOTH_ALPHA) * ph
        d_angle = angle - pangle
        if d_angle > 45: d_angle -= 90
        if d_angle < -45: d_angle += 90
        angle = pangle + SMOOTH_ALPHA * d_angle
        tracked[best_id] = (cx, cy, w, h, angle)
    return best_id, tracked[best_id]

# ----------------------------
# Parcel database
# ----------------------------
parcel_database = {}
if os.path.isfile(PARCEL_CSV):
    with open(PARCEL_CSV, "r") as file:
        reader = csv.DictReader(file)
        for row in reader:
            parcel_database[row["Parcel_ID"]] = {"Status": row["Status"], "Weight": float(row["Weight"])}
else:
    print(f"[WARN] {PARCEL_CSV} not found -- parcel lookups will fail until it's created.")

def save_parcel_database():
    with open(PARCEL_CSV, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Parcel_ID", "Status", "Weight"])
        for pid, data in parcel_database.items():
            writer.writerow([pid, data["Status"], data["Weight"]])

# ----------------------------
# Density sanity-check bounds (g/cm3) -- TUNE THESE for your real
# parcels once you have a few known-good measurements. This is meant
# to catch brick-substitution / empty-box fraud: same outer size,
# very different weight than the box's normal contents should have.
# ----------------------------
DENSITY_MIN = 0.05
DENSITY_MAX = 3.0

# ----------------------------
# RealSense setup (color + depth, aligned so depth pixels line up
# with the color image we're running rembg/contours on)
# ----------------------------
pipeline = rs.pipeline()
rs_cfg = rs.config()
rs_cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
rs_cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

try:
    profile = pipeline.start(rs_cfg)
except RuntimeError as e:
    raise RuntimeError(f"Could not start RealSense camera: {e}")

align = rs.align(rs.stream.color)
depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()

# let auto-exposure settle before trusting any depth reads
for _ in range(10):
    pipeline.wait_for_frames()

# color camera intrinsics -- fx/fy (focal length in pixels) lets us turn a
# pixel-space box size into a real-world cm size using the object's depth,
# no manual click-and-type calibration needed.
color_intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
FX = color_intrinsics.fx
FY = color_intrinsics.fy

# distance from the camera straight down to the empty belt/table, in meters.
# measured with height.py (belt empty, several readings averaged).
BELT_DISTANCE_M = 0.4213

# how far above the belt something has to be (in meters) to count as an
# object rather than a shadow / depth noise
MIN_HEIGHT_M = 0.01

def get_avg_distance(depth_frame, cx, cy, radius=5):
    """Average depth over a small patch around (cx, cy), skipping dropout
    (0.0) pixels. Much more stable than a single-pixel read."""
    vals = []
    h, w = depth_frame.get_height(), depth_frame.get_width()
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            x, y = cx + dx, cy + dy
            if 0 <= x < w and 0 <= y < h:
                d = depth_frame.get_distance(x, y)
                if d > 0:
                    vals.append(d)
    return sum(vals) / len(vals) if vals else 0.0

framename = "DropGuard"
cv2.namedWindow(framename)

print("Press '-'/'=' to adjust min area percent.")
print("Press 'q' to quit.")

frame_skip = 0
SKIP_N = 2   # run rembg every Nth frame -- it's the expensive step
last_result_frame = None
scan_interval = 3
last_scan_time = 0

# most recent measured dimensions + center of the primary (largest) tracked
# object -- used by the scan-interval check below
current_length_cm = 0.0
current_width_cm = 0.0
current_height_cm = 0.0
current_center_px = None

while True:
    frames = pipeline.wait_for_frames()
    frames = align.process(frames)
    color_frame = frames.get_color_frame()
    depth_frame = frames.get_depth_frame()
    if not color_frame or not depth_frame:
        continue
    frame = np.asanyarray(color_frame.get_data())

    h_frame, w_frame = frame.shape[:2]
    frame_area = h_frame * w_frame

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ---- QR detection every frame (cheap compared to rembg) ----
    qr_result = zxingcpp.read_barcode(gray)
    qr_mask_pts = None
    if qr_result:
        pos = qr_result.position
        qr_mask_pts = np.array([
            [pos.top_left.x, pos.top_left.y],
            [pos.top_right.x, pos.top_right.y],
            [pos.bottom_right.x, pos.bottom_right.y],
            [pos.bottom_left.x, pos.bottom_left.y],
        ], dtype=np.int32)

    frame_skip += 1
    run_rembg = (frame_skip % SKIP_N == 0)
    display = frame.copy()

    if run_rembg:
        scale = DOWNSCALE_WIDTH / w_frame
        small = cv2.resize(frame, (DOWNSCALE_WIDTH, int(h_frame * scale)))

        rgba = remove(small, session=rembg_session, only_mask=False)
        alpha_small = rgba[:, :, 3]
        alpha = cv2.resize(alpha_small, (w_frame, h_frame), interpolation=cv2.INTER_LINEAR)

        _, mask = cv2.threshold(alpha, 30, 255, cv2.THRESH_BINARY)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        # ---- strip out shadows: keep only pixels actually raised off the belt ----
        depth_image = np.asanyarray(depth_frame.get_data()).astype(np.float32) * depth_scale
        depth_obj_mask = ((depth_image > 0) &
                           (depth_image < (BELT_DISTANCE_M - MIN_HEIGHT_M))).astype(np.uint8) * 255
        mask = cv2.bitwise_and(mask, depth_obj_mask)

        # ---- mask OUT the QR region so it can't be picked as "the package" ----
        if qr_mask_pts is not None:
            qr_block = np.zeros(mask.shape, dtype=np.uint8)
            cv2.fillPoly(qr_block, [qr_mask_pts], 255)
            qr_block = cv2.dilate(qr_block, np.ones((QR_MASK_PAD_PX, QR_MASK_PAD_PX), np.uint8))
            mask[qr_block == 255] = 0
            cv2.polylines(display, [qr_mask_pts], True, (255, 0, 0), 2)  # blue outline = masked QR

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        seen_ids = set()
        largest_area = -1
        largest_tid = None
        for c in contours:
            area_px = cv2.contourArea(c)
            if area_px < frame_area * (MIN_AREA_PERCENT / 100.0):
                continue

            rect = cv2.minAreaRect(c)
            (cx, cy), (rw, rh), angle = rect
            tid, (cx, cy, rw, rh, angle) = match_and_smooth(cx, cy, rw, rh, angle)
            seen_ids.add(tid)

            # ---- pixel size -> real-world cm using averaged depth at this object + intrinsics ----
            obj_depth_m = get_avg_distance(depth_frame, int(cx), int(cy))
            if obj_depth_m > 0:
                width_cm = (rw * obj_depth_m / FX) * 100
                height_cm_dim = (rh * obj_depth_m / FY) * 100
                obj_height_cm = max(0.0, (BELT_DISTANCE_M - obj_depth_m) * 100)
            else:
                width_cm = 0.0
                height_cm_dim = 0.0
                obj_height_cm = 0.0

            # ---- sanity filter: skip obviously bad reads (dropouts/noise) ----
            if not (MIN_DIM_CM <= width_cm <= MAX_DIM_CM and
                    MIN_DIM_CM <= height_cm_dim <= MAX_DIM_CM):
                continue

            area_cm2 = width_cm * height_cm_dim

            box = np.intp(cv2.boxPoints(((cx, cy), (rw, rh), angle)))
            cv2.drawContours(display, [box], 0, (0, 0, 255), 2)

            label_pos = (int(cx - rw / 2), max(20, int(cy - rh / 2) - 10))
            cv2.putText(display, f"ID{tid}: {width_cm:.2f} x {height_cm_dim:.2f} cm",
                        label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            cv2.putText(display, f"Area: {area_cm2:.2f} cm2",
                        (label_pos[0], label_pos[1] + int(rh) + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.putText(display, f"Height: {obj_height_cm:.2f} cm",
                        (label_pos[0], label_pos[1] + int(rh) + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            if area_px > largest_area:
                largest_area = area_px
                largest_tid = tid
                current_length_cm = max(width_cm, height_cm_dim)
                current_width_cm = min(width_cm, height_cm_dim)
                current_height_cm = obj_height_cm
                current_center_px = (int(cx), int(cy))

        for tid in list(tracked.keys()):
            if tid not in seen_ids:
                del tracked[tid]

        last_result_frame = display
    elif last_result_frame is not None:
        display = last_result_frame

    # ----------------------------
    # Scan-interval check: QR + weight + height + volume + density
    # ----------------------------
    current_time = time.time()
    if current_time - last_scan_time >= scan_interval:
        if qr_result:
            parcel_id = qr_result.text.strip()
            print(f"\nScanned Parcel ID: {parcel_id}")
            print(f"Length : {current_length_cm:.2f} cm")
            print(f"Width  : {current_width_cm:.2f} cm")

            # ---- Height already computed from depth in the rembg loop above ----
            height_cm = current_height_cm
            print(f"Height : {height_cm:.2f} cm")

            volume_cm3 = current_length_cm * current_width_cm * height_cm
            print(f"Volume : {volume_cm3:.2f} cm3")

            if parcel_id in parcel_database:
                status = parcel_database[parcel_id]["Status"].lower()
                expected_weight = parcel_database[parcel_id]["Weight"]
                print(f"Expected Weight : {expected_weight} kg")

                # Temporary placeholder -- replace with actual HX711 reading
                measured_weight = expected_weight
                print(f"Measured Weight : {measured_weight} kg")

                # ---- Density check (fraud/substitution detection) ----
                if volume_cm3 > 0:
                    density = (measured_weight * 1000) / volume_cm3  # kg -> g, so g/cm3
                    print(f"Density : {density:.3f} g/cm3")
                    if density < DENSITY_MIN or density > DENSITY_MAX:
                        print(f"[WARN] Density outside expected range "
                              f"({DENSITY_MIN}-{DENSITY_MAX} g/cm3) -- possible tampering/substitution")
                else:
                    print("[WARN] Height is 0 -- volume/density unavailable, check BELT_DISTANCE_M / depth range")

                tolerance = 0.1
                if status == "expected":
                    if abs(measured_weight - expected_weight) <= tolerance:
                        print("Weight Matched")
                        print("Parcel Found")
                        print("Opening Trapdoor...")
                        # -------- Servo OPEN --------
                        # servo.write(90)
                        wait_start = time.time()
                        while time.time() - wait_start < 3:
                            frames2 = pipeline.wait_for_frames()
                            color2 = frames2.get_color_frame()
                            if color2:
                                cv2.imshow(framename, np.asanyarray(color2.get_data()))
                            if cv2.waitKey(1) & 0xFF == ord('q'):
                                break
                        print("Closing Trapdoor...")
                        # -------- Servo CLOSE --------
                        # servo.write(0)
                        parcel_database[parcel_id]["Status"] = "delivered"
                        save_parcel_database()
                        print("[DEBUG] CSV saved successfully.")
                        print("Parcel Delivered")
                    else:
                        print("Weight Mismatch")
                        print("Trapdoor stays CLOSED")
                elif status == "delivered":
                    print("Already Delivered - Trapdoor stays CLOSED")
                else:
                    print("Keep Trapdoor Closed")
            else:
                print("Unknown Parcel - Trapdoor stays CLOSED")
        last_scan_time = current_time

    lines = [
        f"MIN AREA%: {MIN_AREA_PERCENT:.2f}   OBJECTS TRACKED: {len(tracked)}",
        f"QR: {'DETECTED' if qr_result else 'none'}",
        "-/+=MINAREA  Q=QUIT",
    ]
    y0 = 20
    for line in lines:
        cv2.putText(display, line, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
        y0 += 22

    cv2.imshow(framename, display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('-'):
        MIN_AREA_PERCENT = max(0.01, MIN_AREA_PERCENT - 0.05)
    elif key == ord('='):
        MIN_AREA_PERCENT = min(50.0, MIN_AREA_PERCENT + 0.05)

pipeline.stop()
cv2.destroyAllWindows()