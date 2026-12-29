# detection/sampler.py
import cv2

def get_video_meta(video_path):
    """
    Opens a video file to extract its frame rate, total frame count, and duration.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps > 0 else 0
    cap.release()
    return {
        "fps": fps,
        "frame_count": frame_count,
        "duration": duration
    }

def sample_frames(video_path, fps_target=20, resized_width=960):
    """
    Generator that yields downsampled and resized frames from a video.
    """
    # 1. Grab metadata first
    meta = get_video_meta(video_path)
    native_fps = meta["fps"]
    sample_every_n = max(1, round(native_fps / fps_target)) if (native_fps > 0 and fps_target > 0) else 1
    
    # 2. Open the stream for our loop
    cap = cv2.VideoCapture(video_path)
    frame_idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_every_n == 0:
            # Calculate real-world timestamp
            timestamp = frame_idx / native_fps if native_fps > 0 else 0.0
            
            # Resize while maintaining aspect ratio
            height, width = frame.shape[:2]
            aspect_ratio = height / width
            resized_height = int(resized_width * aspect_ratio)
            resized_frame = cv2.resize(frame, (resized_width, resized_height))
            
            # Yield the 3 required elements
            yield frame_idx, timestamp, resized_frame
            
        frame_idx += 1
        
    cap.release()