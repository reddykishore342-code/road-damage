"""
Video capture module for IP cameras and video files
"""
import logging
import cv2
import numpy as np
from typing import Tuple, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class VideoCapture:
    """Handle video input from IP cameras, webcams, or video files"""

    def __init__(
        self,
        video_source: str,
        frame_width: int = 1280,
        frame_height: int = 720,
        frame_skip: int = 1,
    ):
        """
        Initialize video capture

        Args:
            video_source: URL, file path, or 0 for webcam
            frame_width: Target frame width
            frame_height: Target frame height
            frame_skip: Process every nth frame
        """
        self.video_source = video_source
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.frame_skip = frame_skip
        self.frame_count = 0
        self.skipped_frames = 0

        # Try to open video source
        self.cap = self._open_source(video_source)
        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {video_source}")

        logger.info(f"Opened video source: {video_source}")

    def _open_source(self, source):
        """Open video source with retries"""
        max_retries = 3

        for attempt in range(max_retries):
            try:
                # Handle different source types
                if isinstance(source, int):
                    # Webcam
                    cap = cv2.VideoCapture(source)
                elif source.startswith("http://") or source.startswith("https://"):
                    # IP Camera URL
                    cap = cv2.VideoCapture(source)
                else:
                    # Video file
                    if not Path(source).exists():
                        raise FileNotFoundError(f"Video file not found: {source}")
                    cap = cv2.VideoCapture(source)

                if cap.isOpened():
                    return cap
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed: {e}")

        return None

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read next frame from video

        Returns:
            Tuple of (success, frame)
        """
        frame = None
        success = False

        # Skip frames if needed
        for _ in range(self.frame_skip):
            success, frame = self.cap.read()
            if not success:
                return False, None
            self.skipped_frames += 1

        if success:
            self.frame_count += 1
            # Resize frame
            if frame.shape[0] != self.frame_height or frame.shape[1] != self.frame_width:
                frame = cv2.resize(frame, (self.frame_width, self.frame_height))

        return success, frame

    def get_fps(self) -> float:
        """Get FPS of video source"""
        if self.cap is None:
            return 0
        return self.cap.get(cv2.CAP_PROP_FPS)

    def get_frame_count(self) -> int:
        """Get total frames in video"""
        if self.cap is None:
            return 0
        return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def get_resolution(self) -> Tuple[int, int]:
        """Get original resolution of video"""
        if self.cap is None:
            return 0, 0
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return width, height

    def set_resolution(self, width: int, height: int):
        """Set camera resolution (works better with IP cameras)"""
        if self.cap is None:
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        logger.info(f"Set camera resolution to {width}x{height}")

    def release(self):
        """Release video capture"""
        if self.cap is not None:
            self.cap.release()
            logger.info("Released video capture")

    def get_stats(self) -> dict:
        """Get capture statistics"""
        fps = self.get_fps()
        return {
            "frames_read": self.frame_count,
            "frames_skipped": self.skipped_frames,
            "fps": fps,
            "video_source": str(self.video_source),
            "resolution": f"{self.frame_width}x{self.frame_height}",
        }
