import os
import cv2
import numpy as np
from math import hypot
from rembg import remove, new_session
# ============================================================
# - rembg is a python library (U2Net) segments ANY foreground object, no fixed classes
# - Multiple objects supported: mask is split into separate blobs
#   via findContours, each gets its own tracked ID
# - Centroid matching + EMA smoothing across frames kills flicker
# SPEED: rembg runs on a downscaled copy of the frame (DOWNSCALE_WIDTH)
# then the mask is resized back up -- inference cost scales with pixel
# count, so this is the single biggest speed win. Also switched to the
# lighter "u2netp" model instead of "u2net".
# ============================================================
CALFILE = "calibration.csv"
def load_calibration():
    if os.path.isfile(CALFILE):
        with open(CALFILE) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        return float(line)
                    except ValueError:
                        pass
    return None

def save_calibration(px_per_cm):
    with open(CALFILE, 'w') as f:
        f.write(f"{px_per_cm}\n")

def dist(p1, p2):
    return hypot(p1[0] - p2[0], p1[1] - p2[1])

DEFAULT_PIXELS_PER_CM = 15.0 #1
pixels_per_cm = load_calibration() or DEFAULT_PIXELS_PER_CM

# ---- click calibration state ----
config_mode = False
cal_click_1 = None

def mouse_event(event, x, y, flags, param):
    global cal_click_1, config_mode, pixels_per_cm
    if not config_mode or event != cv2.EVENT_LBUTTONDOWN:
        return
    if cal_click_1 is None:
        cal_click_1 = (x, y)
        print("CONFIG: first point set. Click the second point.")
    else:
        p2 = (x, y)
        px_dist = dist(cal_click_1, p2)
        try:
            real_cm = float(input("Enter real-world distance between the two points, in cm: "))
            pixels_per_cm = px_dist / real_cm
            save_calibration(pixels_per_cm)
            print(f"Calibrated: {pixels_per_cm:.2f} px/cm (saved to {CALFILE})")
        except ValueError:
            print("Invalid number, calibration cancelled.")
        config_mode = False
        cal_click_1 = None

# ----------------------------
# rembg session (loaded once, reused every frame)
# Switched from "u2net" (176MB, slower) to "u2netp" (4.5MB, much
# faster) -- first run downloads the new weights automatically.
# ----------------------------
print("Loading rembg model (first run downloads weights)...")
rembg_session = new_session("u2netp")

MIN_AREA_PERCENT = 0.20   # (2) object must cover at least this % of frame area

# how wide (px) the frame is shrunk to before running rembg --
# lower = faster but coarser mask edges. 320-400 is a good balance.
DOWNSCALE_WIDTH = 320 # 3

# ----------------------------
# EMA smoothing per tracked object ID (matched by nearest centroid)
# ----------------------------
SMOOTH_ALPHA = 0.35 #4
tracked = {}   # id -> (cx, cy, w, h, angle)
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

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open camera. Try cv2.VideoCapture(1) instead.")

# smaller capture resolution = less work everywhere downstream too
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

framename = "Object Dimensions (rembg)"
cv2.namedWindow(framename)
cv2.setMouseCallback(framename, mouse_event)

print("Press 'c' to calibrate (click two points a known distance apart, then type cm).")
print("Press '-'/'=' to adjust min area percent.")
print("Press 'q' to quit.")

frame_skip = 0
SKIP_N = 2      # process every 2nd frame -- raise to 3 if still laggy,
                # lower to 1 for max responsiveness if it's fast enough now

last_result_frame = None

while True:
    ret, frame = cap.read()
    if not ret:
        continue
    h_frame, w_frame = frame.shape[:2]
    frame_area = h_frame * w_frame

    frame_skip += 1
    run_rembg = (frame_skip % SKIP_N == 0)

    display = frame.copy()

    if run_rembg:
        # ---- downscale before running the model, then scale mask back up ----
        scale = DOWNSCALE_WIDTH / w_frame
        small = cv2.resize(frame, (DOWNSCALE_WIDTH, int(h_frame * scale)))

        rgba = remove(small, session=rembg_session, only_mask=False)
        alpha_small = rgba[:, :, 3]
        alpha = cv2.resize(alpha_small, (w_frame, h_frame), interpolation=cv2.INTER_LINEAR)

        _, mask = cv2.threshold(alpha, 30, 255, cv2.THRESH_BINARY)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        seen_ids = set()
        for c in contours:
            area_px = cv2.contourArea(c)
            if area_px < frame_area * (MIN_AREA_PERCENT / 100.0):
                continue

            rect = cv2.minAreaRect(c)
            (cx, cy), (rw, rh), angle = rect
            tid, (cx, cy, rw, rh, angle) = match_and_smooth(cx, cy, rw, rh, angle)
            seen_ids.add(tid)

            box = cv2.boxPoints(((cx, cy), (rw, rh), angle))
            box = np.intp(box)
            cv2.drawContours(display, [box], 0, (0, 0, 255), 2)

            width_cm = rw / pixels_per_cm
            height_cm = rh / pixels_per_cm
            area_cm2 = width_cm * height_cm

            label_pos = (int(cx - rw / 2), max(20, int(cy - rh / 2) - 10))
            cv2.putText(display, f"ID{tid}: {width_cm:.2f} x {height_cm:.2f} cm",
                        label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            cv2.putText(display, f"Area: {area_cm2:.2f} cm2",
                        (label_pos[0], label_pos[1] + int(rh) + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        for tid in list(tracked.keys()):
            if tid not in seen_ids:
                del tracked[tid]

        last_result_frame = display
    elif last_result_frame is not None:
        display = last_result_frame

    lines = [
        f"SCALE: {pixels_per_cm:.2f} px/cm   UNITS: cm",
        f"MIN AREA%: {MIN_AREA_PERCENT:.2f}   OBJECTS TRACKED: {len(tracked)}",
        "C=CALIBRATE  -/+=MINAREA  Q=QUIT",
    ]
    if config_mode:
        lines.append("CONFIG: click point 1" if cal_click_1 is None else "CONFIG: click point 2")
    y0 = 20
    for line in lines:
        cv2.putText(display, line, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
        y0 += 22

    if config_mode and cal_click_1:
        cv2.circle(display, cal_click_1, 5, (0, 0, 255), -1)

    cv2.imshow(framename, display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        config_mode = True
        cal_click_1 = None
        print("CONFIG: click two points a known distance apart.")
    elif key == ord('-'):
        MIN_AREA_PERCENT = max(0.01, MIN_AREA_PERCENT - 0.05)
    elif key == ord('='):
        MIN_AREA_PERCENT = min(50.0, MIN_AREA_PERCENT + 0.05)

cap.release()
cv2.destroyAllWindows()