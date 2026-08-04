import pyrealsense2 as rs

pipeline = rs.pipeline()
rs_cfg = rs.config()
rs_cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
rs_cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
pipeline.start(rs_cfg)
align = rs.align(rs.stream.color)

frames = pipeline.wait_for_frames()
frames = align.process(frames)
depth_frame = frames.get_depth_frame()
print(depth_frame.get_distance(320, 240))  # center pixel, 640x480 stream

pipeline.stop()