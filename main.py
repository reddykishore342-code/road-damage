"""
Main entry point for Pothole Detection System
"""
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config.config import (
    ROBOFLOW_API_KEY,
    ROBOFLOW_API_URL,
    ROBOFLOW_MODEL_ID,
    VIDEO_URL,
    CONFIDENCE_THRESHOLD,
    DISPLAY_LIVE,
    DISPLAY_FPS,
    DISPLAY_CONFIDENCE,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    LOG_FILE,
    LOG_LEVEL,
    FRAME_SKIP,
    ENABLE_GPS,
    DEFAULT_LATITUDE,
    DEFAULT_LONGITUDE,
    DEFAULT_ALTITUDE,
    IMAGES_DIR,
    METADATA_DIR,
    MIN_DETECTION_AREA,
)
from src.pothole_detector import PotholeDetector
from src.video_capture import VideoCapture
from src.storage import DetectionStorage
from src.display import DetectionDisplay
from src.gps_utils import GPSTracker

# Configure logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


def main():
    """Main detection pipeline"""
    logger.info("=" * 60)
    logger.info("Starting Pothole Detection System")
    logger.info(f"Video Source: {VIDEO_URL}")
    logger.info(f"Model: {ROBOFLOW_MODEL_ID}")
    logger.info(f"Confidence Threshold: {CONFIDENCE_THRESHOLD}")
    logger.info("=" * 60)

    # Initialize components
    try:
        logger.info("Initializing video capture...")
        video_capture = VideoCapture(
            VIDEO_URL, frame_width=FRAME_WIDTH, frame_height=FRAME_HEIGHT, frame_skip=FRAME_SKIP
        )

        logger.info("Initializing detector...")
        detector = PotholeDetector(
            api_url=ROBOFLOW_API_URL,
            api_key=ROBOFLOW_API_KEY,
            model_id=ROBOFLOW_MODEL_ID,
            confidence_threshold=CONFIDENCE_THRESHOLD,
        )

        logger.info("Initializing storage...")
        storage = DetectionStorage(IMAGES_DIR, METADATA_DIR)

        logger.info("Initializing display...")
        display = DetectionDisplay(window_name="Pothole Detection Live Stream")

        logger.info("Initializing GPS tracker...")
        gps_tracker = GPSTracker(enable_gps=ENABLE_GPS)
        if ENABLE_GPS:
            gps_tracker.update_gps(DEFAULT_LATITUDE, DEFAULT_LONGITUDE, DEFAULT_ALTITUDE)

    except Exception as e:
        logger.error(f"Failed to initialize components: {e}")
        return

    # Main processing loop
    try:
        frame_times = []
        logger.info("Starting frame processing loop...")

        while True:
            loop_start = time.time()

            # Read frame
            success, frame = video_capture.read()
            if not success:
                logger.info("End of video reached or failed to read frame")
                break

            # Run detection
            detections, inference_time = detector.detect(frame)

            # Filter detections by area
            filtered_detections = [
                d for d in detections if d["area"] >= MIN_DETECTION_AREA
            ]

            # Save detections
            if filtered_detections:
                timestamp = datetime.now()
                gps_data = gps_tracker.get_gps()
                storage.save_detection(
                    frame=frame,
                    detections=filtered_detections,
                    frame_id=video_capture.frame_count,
                    timestamp=timestamp,
                    gps_data=gps_data,
                    video_source=str(VIDEO_URL),
                )

            # Visualization
            if DISPLAY_LIVE:
                # Draw detections
                display_frame = display.draw_detections(
                    frame,
                    filtered_detections,
                    show_confidence=DISPLAY_CONFIDENCE,
                    show_fps=DISPLAY_FPS,
                    fps=1000 / (time.time() - loop_start) if (time.time() - loop_start) > 0 else 0,
                )

                # Draw info panel
                display_frame = display.draw_info_panel(
                    display_frame,
                    frame_id=video_capture.frame_count,
                    detection_count=len(filtered_detections),
                    timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    gps_data=gps_tracker.get_gps(),
                )

                # Show frame
                if not display.show_frame(display_frame):
                    logger.info("User closed display window")
                    break

            # Performance tracking
            frame_time = time.time() - loop_start
            frame_times.append(frame_time)

            # Log progress every 100 frames
            if video_capture.frame_count % 100 == 0:
                avg_time = sum(frame_times[-100:]) / min(len(frame_times), 100)
                fps = 1.0 / avg_time if avg_time > 0 else 0
                logger.info(
                    f"Processed {video_capture.frame_count} frames | "
                    f"Detections: {storage.detection_count} | "
                    f"FPS: {fps:.1f} | "
                    f"Avg inference: {inference_time:.1f}ms"
                )

    except KeyboardInterrupt:
        logger.info("Detection interrupted by user")
    except Exception as e:
        logger.error(f"Error during processing: {e}", exc_info=True)
    finally:
        # Cleanup
        logger.info("Cleaning up resources...")
        video_capture.release()
        display.close()

        # Print final statistics
        logger.info("=" * 60)
        logger.info("Detection Complete - Final Statistics")
        logger.info("=" * 60)

        logger.info("Video Statistics:")
        for key, value in video_capture.get_stats().items():
            logger.info(f"  {key}: {value}")

        logger.info("Detection Statistics:")
        for key, value in detector.get_stats().items():
            logger.info(f"  {key}: {value}")

        logger.info("Storage Statistics:")
        for key, value in storage.get_detection_summary().items():
            logger.info(f"  {key}: {value}")

        logger.info(f"Detections saved to: {IMAGES_DIR}")
        logger.info(f"Metadata saved to: {METADATA_DIR}")
        logger.info("=" * 60)


if __name__ == "__main__":
    main()
