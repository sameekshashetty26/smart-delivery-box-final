import pyrealsense2 as rs
import numpy as np
import cv2

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

profile = pipeline.start(config)
depth_stream = profile.get_stream(rs.stream.depth)
intrinsics = depth_stream.as_video_stream_profile().get_intrinsics()

# ---- Set this to your empty platform's distance from camera, in meters ----
PLATFORM_DISTANCE = 0.80   # <-- measure and update this
MARGIN = 0.03

print("Camera connected. Streaming... press 'q' to quit.")

try:
    while True:
        frames = pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()

        if not depth_frame or not color_frame:
            continue

        depth_image = np.asanyarray(depth_frame.get_data()) * depth_frame.get_units()  # meters
        color_image = np.asanyarray(color_frame.get_data())

        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_image, alpha=3000), cv2.COLORMAP_JET
        )

        display = color_image.copy()

        # ---- Detect object: anything clearly closer than the platform ----
        box_mask = (depth_image > 0) & (depth_image < (PLATFORM_DISTANCE - MARGIN))

        if np.any(box_mask):
            ys, xs = np.where(box_mask)
            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()

            # ---- Area calculation: sum real-world area of every object pixel ----
            object_depths = depth_image[box_mask]           # depth value of each object pixel
            pixel_widths  = object_depths / intrinsics.fx    # real width of each pixel, in meters
            pixel_heights = object_depths / intrinsics.fy    # real height of each pixel, in meters
            pixel_areas   = pixel_widths * pixel_heights      # real area of each pixel, in m^2
            total_area    = np.sum(pixel_areas)                # total object area, in m^2

            area_cm2 = total_area * 10000  # convert m^2 -> cm^2

            # ---- Draw + display ----
            cv2.rectangle(display, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            cv2.putText(display, f"Area: {area_cm2:.1f} cm2",
                        (x_min, max(y_min - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            print(f"Object area: {area_cm2:.1f} cm2", end='\r')

        images = np.hstack((display, depth_colormap))
        cv2.imshow('RealSense - Color | Depth', images)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()