import argparse
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np

from src.ingestion.loader import StereoFrameLoader


def format_timestamp(ts: float) -> str:
    """
    Converts epoch seconds to KITTI date-time string (YYYY-MM-DD HH:MM:SS.mmm).
    Falls back to relative elapsed seconds if timestamps are synthetic.
    """
    if ts > 1e7:
        dt = datetime.fromtimestamp(ts)
        # Millisecond precision
        return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    return f"+{ts:0.3f}s"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VFCWS - Stereo Frame Loader Verification")
    parser.add_argument(
        "--left",
        type=str,
        default="data/sample_01/image_02",
        help="Path to left camera folder (e.g., image_02 or image_02/data)",
    )
    parser.add_argument(
        "--right",
        type=str,
        default="data/sample_01/image_03",
        help="Path to right camera folder (e.g., image_03 or image_03/data)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="Target playback frame rate (default: 10.0)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.030,
        help="Temporal synchronization window in seconds (default: 0.030s)",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=0.6,
        help="Display scale factor for composite video display (default: 0.6)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    print("[INFO] Starting StereoFrameLoader verification...")
    print(f"[INFO] Left Source  : {args.left}")
    print(f"[INFO] Right Source : {args.right}")

    left_path = Path(args.left)
    right_path = Path(args.right)

    if not left_path.exists() or not right_path.exists():
        print(
            f"[ERROR] Directory not found.\n"
            f"  Left: {left_path.resolve()}\n"
            f"  Right: {right_path.resolve()}"
        )
        return

    try:
        loader = StereoFrameLoader(
            left_source=str(left_path),
            right_source=str(right_path),
            fps=args.fps,
            sync_tolerance_sec=args.tolerance,
        )
    except Exception as exc:
        print(f"[ERROR] Failed to initialize loader: {exc}")
        return

    total_pairs = len(loader)
    if total_pairs == 0:
        print("[WARN] Zero valid stereo pairs matched. Check paths and timestamps.")
        return

    window_name = "VFCWS Ingestion Test - Left (Cam 02) | Right (Cam 03)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    frame_delay_ms = max(1, int(1000.0 / args.fps))

    print(
        f"[INFO] Playback started ({total_pairs} pairs). Press 'q' to quit, SPACE to pause.")

    while True:
        frame_pair = loader.get_next_frame()
        if frame_pair is None:
            print("[INFO] End of stream reached.")
            break

        left_img = frame_pair.left_frame
        right_img = frame_pair.right_frame

        if left_img.shape != right_img.shape:
            right_img = cv2.resize(
                right_img, (left_img.shape[1], left_img.shape[0]))

        stereo_composite = np.hstack((left_img, right_img))

        if args.scale != 1.0:
            display_img = cv2.resize(
                stereo_composite,
                (0, 0),
                fx=args.scale,
                fy=args.scale,
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            display_img = stereo_composite.copy()

        h, w, _ = display_img.shape
        mid_x = w // 2

        # HUD Dividers & Camera Labels
        cv2.line(display_img, (mid_x, 0), (mid_x, h), (0, 255, 255), 1)
        cv2.putText(
            display_img, "LEFT (Cam 02)", (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
        )
        cv2.putText(
            display_img, "RIGHT (Cam 03)", (mid_x + 15, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
        )

        # Bottom Metadata HUD with KITTI-formatted Timestamp
        formatted_time = format_timestamp(frame_pair.timestamp)
        status_text = (
            f"Frame: {frame_pair.frame_id + 1}/{total_pairs} | "
            f"Timestamp: {formatted_time} | "
            f"Resolution: {left_img.shape[1]}x{left_img.shape[0]}"
        )

        # Semi-transparent dark background bar for readable text overlay
        cv2.rectangle(display_img, (0, h - 35), (w, h), (0, 0, 0), -1)
        cv2.putText(
            display_img, status_text, (15, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA
        )

        cv2.imshow(window_name, display_img)

        key = cv2.waitKey(frame_delay_ms) & 0xFF
        if key in (ord("q"), 27):
            print("[INFO] Playback aborted by user.")
            break
        elif key == ord(" "):
            print("[INFO] Paused. Press any key to resume...")
            cv2.waitKey(0)

    cv2.destroyAllWindows()
    print("[INFO] Viewer closed.")


if __name__ == "__main__":
    main()
