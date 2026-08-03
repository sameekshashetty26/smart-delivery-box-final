import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

print("Trying to start camera...")
profile = pipeline.start(config)
print("Camera connected successfully!")

device = profile.get_device()
print("Device name:", device.get_info(rs.camera_info.name))
print("Serial number:", device.get_info(rs.camera_info.serial_number))

pipeline.stop()
print("Done.")
import cv2
box_mask_uint8 = (box_mask.astype(np.uint8)) * 255

# Clean small noise first
box_mask_uint8 = cv2.morphologyEx(box_mask_uint8, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))

# Keep only the largest connected component (the actual object)
num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(box_mask_uint8)
if num_labels > 1:
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])  # skip background label 0
    box_mask = (labels == largest_label)
else:
    box_mask = np.zeros_like(box_mask, dtype=bool)