"""
Stereo Frame, Telemetry, and Forward Collision Warning Display Module.

Handles all visual rendering tasks for the VFCWS pipeline:
  - Horizontal stereo camera frame concatenation and epipolar scanline overlay.
  - Tracked vehicle bounding boxes with clean red highlighting for in-path vehicles.
  - Dedicated fixed-position dashboard telemetry panel with CIPV card (featuring Z and Vx)
    and secondary targets.
  - Dedicated visual warning banner located in the lower section under the telemetry boxes,
    keeping camera feeds completely unobstructed.
  - OpenCV window lifecycle management and user interactive key bindings.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple
import cv2
import numpy as np

from src.core.dto import (
    KinematicsData,
    TrackedVehicle,
    VehicleSpatialState,
    WarningEvent,
    WarningLevel,
)


# Bounding box color palette by vehicle classification (BGR)
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Car": (0, 255, 0),        # Green
    "Van": (255, 191, 0),      # Amber
    "Truck": (0, 140, 255),    # Deep Orange
    "Default": (0, 255, 255),  # Yellow
}

# Multi-tier visual alert palette and display metadata (BGR)
WARNING_PALETTE: Dict[WarningLevel, Dict[str, Any]] = {
    WarningLevel.NONE: {
        "color": (34, 34, 34),            # Neutral Dark
        "border_color": (55, 55, 55),
        "text_color": (0, 200, 0),        # Subtle Green
        "badge": "NORMAL",
        "banner_title": "FCW STATUS: NORMAL",
        "banner_subtitle": "NO COLLISION HAZARD DETECTED",
    },
    WarningLevel.CAUTION: {
        "color": (0, 215, 255),          # Amber / Yellow
        "border_color": (255, 255, 255),
        "text_color": (20, 20, 20),      # Dark text for contrast on amber
        "badge": "CAUTION",
        "banner_title": "CAUTION: FORWARD VEHICLE CLOSING",
    },
    WarningLevel.WARNING: {
        "color": (0, 140, 255),          # Deep Orange
        "border_color": (255, 255, 255),
        "text_color": (255, 255, 255),
        "badge": "WARNING",
        "banner_title": "WARNING: COLLISION RISK DETECTED",
    },
    WarningLevel.CRITICAL: {
        "color": (0, 0, 220),            # Urgent Bright Red
        "border_color": (255, 255, 255),
        "text_color": (255, 255, 255),
        "badge": "CRITICAL",
        "banner_title": "CRITICAL WARNING: BRAKE IMMEDIATELY!",
    },
}


def draw_epipolar_lines(
    image: np.ndarray, line_interval: int = 24, color: Tuple[int, int, int] = (0, 255, 0)
) -> np.ndarray:
    """Draws horizontal scanlines across an image to verify stereo epipolar alignment."""
    annotated = image.copy()
    h, w = annotated.shape[:2]
    for y in range(0, h, line_interval):
        cv2.line(annotated, (0, y), (w, y), color, 1)
    return annotated


def draw_tracked_vehicles(
    image: np.ndarray,
    tracks: List[TrackedVehicle],
    in_path_track_ids: Optional[Set[int]] = None,
) -> np.ndarray:
    """
    Renders 2D bounding boxes and compact ID badges for all active targets.
    Renders an additional outer red bounding box for in-path vehicles without extra labels.
    """
    annotated = image.copy()
    h, w = annotated.shape[:2]

    for trk in tracks:
        x1, y1, x2, y2 = trk.box
        color = CLASS_COLORS.get(trk.class_name, CLASS_COLORS["Default"])

        # Minimalist 2D bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Compact ID badge in top-left corner
        label = f"ID:{trk.track_id}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
        )
        badge_y1 = max(0, y1 - text_h - baseline - 4)
        badge_y2 = y1

        cv2.rectangle(
            annotated,
            (x1, badge_y1),
            (x1 + text_w + 4, badge_y2),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 2, badge_y2 - baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

        # Highlight in-path vehicle with a red outer bounding box
        if in_path_track_ids and trk.track_id in in_path_track_ids:
            pad = 3
            box_x1 = max(0, x1 - pad)
            box_y1 = max(0, y1 - pad)
            box_x2 = min(w - 1, x2 + pad)
            box_y2 = min(h - 1, y2 + pad)
            cv2.rectangle(
                annotated,
                (box_x1, box_y1),
                (box_x2, box_y2),
                (0, 0, 255),  # Red highlight box
                2,
            )

    return annotated


def render_warning_banner_strip(
    panel: np.ndarray,
    warning_event: Optional[WarningEvent],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> None:
    """
    Renders the dedicated warning banner strip across the lower region of the telemetry panel.
    """
    active_warning = warning_event.warning_level if warning_event else WarningLevel.NONE
    style = WARNING_PALETTE[active_warning]

    # Banner background & border
    cv2.rectangle(panel, (x1, y1), (x2, y2), style["color"], -1)
    border_color = style.get("border_color", (70, 70, 70))
    cv2.rectangle(panel, (x1, y1), (x2, y2), border_color, 1)

    # Compose banner message
    if active_warning != WarningLevel.NONE and warning_event and warning_event.is_active:
        title = style["banner_title"]
        telemetry_items = []
        if warning_event.distance_z_m is not None:
            telemetry_items.append(f"Dist: {warning_event.distance_z_m:.1f} m")
        if warning_event.ttc_seconds is not None:
            telemetry_items.append(f"TTC: {warning_event.ttc_seconds:.1f} s")
        detail_str = f"   [ {'  |  '.join(telemetry_items)} ]" if telemetry_items else ""
        banner_text = f"{title}{detail_str}"
        font_weight = 2
    else:
        banner_text = f"{style['banner_title']}   |   {style['banner_subtitle']}"
        font_weight = 1

    (tw, th), _ = cv2.getTextSize(banner_text,
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.46, font_weight)
    tx = x1 + max(14, (x2 - x1 - tw) // 2)
    ty = y1 + (y2 - y1 + th) // 2

    cv2.putText(
        panel,
        banner_text,
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        style["text_color"],
        font_weight,
        cv2.LINE_AA,
    )


def render_telemetry_panel(
    panel_width: int,
    tracks: List[TrackedVehicle],
    track_depths: Dict[int, float],
    cipv: Optional[VehicleSpatialState] = None,
    cipv_kinematics: Optional[KinematicsData] = None,
    warning_event: Optional[WarningEvent] = None,
    panel_height: int = 126,
) -> np.ndarray:
    """
    Constructs a fixed-layout dashboard panel with:
      - Top section (y: 7 to 83): Dedicated CIPV card and secondary target cards.
      - Bottom section (y: 93 to 121): Full-width visual Forward Collision Warning banner.
    """
    panel = np.full((panel_height, panel_width, 3), 24, dtype=np.uint8)

    # Top boundary line
    cv2.line(panel, (0, 0), (panel_width, 0), (60, 60, 60), 2)

    # -------------------------------------------------------------
    # 1. Dedicated Consistent CIPV Telemetry Card (Fixed: x1=14, w=276)
    # -------------------------------------------------------------
    cipv_x1 = 14
    cipv_w = 276
    cipv_x2 = cipv_x1 + cipv_w
    cipv_y1 = 7
    cipv_y2 = 83

    active_warning = warning_event.warning_level if warning_event else WarningLevel.NONE
    if cipv is not None:
        if active_warning in (WarningLevel.WARNING, WarningLevel.CRITICAL):
            accent_color = WARNING_PALETTE[active_warning]["color"]
        else:
            # Amber baseline when target is present
            accent_color = (0, 200, 255)
    else:
        accent_color = (70, 70, 70)       # Muted gray when corridor is clear

    # Container background and border
    cv2.rectangle(panel, (cipv_x1, cipv_y1),
                  (cipv_x2, cipv_y2), (36, 36, 36), -1)
    cv2.rectangle(panel, (cipv_x1, cipv_y1), (cipv_x2, cipv_y2),
                  accent_color, 2 if cipv else 1)
    # Left accent color stripe
    cv2.rectangle(panel, (cipv_x1, cipv_y1),
                  (cipv_x1 + 6, cipv_y2), accent_color, -1)

    if cipv is not None:
        title_text = f"CIPV: #{cipv.track_id} ({cipv.class_name})"
        cv2.putText(
            panel,
            title_text,
            (cipv_x1 + 14, cipv_y1 + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

        z_str = f"{cipv.z_m:.1f} m" if cipv.z_m is not None else "--- m"

        # Display lateral relative velocity (Vx) instead of static X position
        if cipv_kinematics is not None and cipv_kinematics.v_rel_x is not None:
            vx_val = cipv_kinematics.v_rel_x
            vx_str = f"{vx_val:+.2f} m/s"
        else:
            vx_str = "--- m/s"

        cv2.putText(
            panel,
            f"Z: {z_str}  |  Vx: {vx_str}",
            (cipv_x1 + 14, cipv_y1 + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

        # Longitudinal relative velocity (Vrel)
        if cipv_kinematics is not None and cipv_kinematics.v_rel is not None:
            v_ms = cipv_kinematics.v_rel
            v_kmh = v_ms * 3.6
            v_str = f"{v_ms:+.1f} m/s ({v_kmh:+.0f} km/h)"
            v_color = (0, 0, 255) if v_ms < -0.2 else ((0, 255, 0)
                                                       if v_ms > 0.2 else (200, 200, 200))
        else:
            v_str = "Calculating..."
            v_color = (160, 160, 160)

        ttc_str = f"{cipv_kinematics.ttc:.1f} s" if (
            cipv_kinematics and cipv_kinematics.ttc) else "--- s"

        cv2.putText(
            panel,
            f"Vrel: {v_str}",
            (cipv_x1 + 14, cipv_y1 + 51),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            v_color,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            f"TTC : {ttc_str}",
            (cipv_x1 + 14, cipv_y1 + 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

        # Status Badge on top-right of CIPV card
        badge_style = WARNING_PALETTE[active_warning]
        badge_x1 = cipv_x2 - 82
        badge_y1 = cipv_y1 + 8
        badge_x2 = cipv_x2 - 8
        badge_y2 = cipv_y1 + 26

        cv2.rectangle(panel, (badge_x1, badge_y1),
                      (badge_x2, badge_y2), badge_style["color"], -1)
        cv2.putText(
            panel,
            badge_style["badge"],
            (badge_x1 + 6, badge_y1 + 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            badge_style["text_color"],
            1,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            panel,
            "CIPV: NO IN-PATH TARGET",
            (cipv_x1 + 14, cipv_y1 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (150, 150, 150),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            "Travel Corridor: CLEAR",
            (cipv_x1 + 14, cipv_y1 + 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (0, 200, 0),
            1,
            cv2.LINE_AA,
        )

    # -------------------------------------------------------------
    # 2. Vertical Divider Between Dedicated CIPV and Secondary Targets
    # -------------------------------------------------------------
    divider_x = cipv_x2 + 14
    cv2.line(panel, (divider_x, 10), (divider_x, 80), (60, 60, 60), 1)

    # -------------------------------------------------------------
    # 3. Secondary Vehicle Cards (Excluding CIPV to avoid duplicates)
    # -------------------------------------------------------------
    cipv_id = cipv.track_id if cipv is not None else None
    secondary_tracks = [t for t in tracks if t.track_id != cipv_id]
    sorted_secondary = sorted(secondary_tracks, key=lambda t: t.track_id)

    card_width = 160
    card_margin = 10
    start_x = divider_x + 14
    max_cards = max(1, (panel_width - start_x - 80) //
                    (card_width + card_margin))

    for i, trk in enumerate(sorted_secondary[:max_cards]):
        x1 = start_x + i * (card_width + card_margin)
        x2 = x1 + card_width

        color = CLASS_COLORS.get(trk.class_name, CLASS_COLORS["Default"])
        depth_val = track_depths.get(trk.track_id)
        depth_str = f"{depth_val:.1f} m" if depth_val is not None else "--- m"

        cv2.rectangle(panel, (x1, cipv_y1), (x2, cipv_y2), (38, 38, 38), -1)
        cv2.rectangle(panel, (x1, cipv_y1), (x2, cipv_y2), (70, 70, 70), 1)
        cv2.rectangle(panel, (x1, cipv_y1), (x1 + 4, cipv_y2), color, -1)

        cv2.putText(
            panel,
            f"ID:{trk.track_id} | {trk.class_name}",
            (x1 + 10, cipv_y1 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (210, 210, 210),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            f"Z: {depth_str}",
            (x1 + 10, cipv_y1 + 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )

    # Overflow count if extra targets exceed horizontal panel room
    overflow_count = len(sorted_secondary) - max_cards
    if overflow_count > 0:
        cv2.putText(
            panel,
            f"+{overflow_count} more",
            (panel_width - 85, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (140, 140, 140),
            1,
            cv2.LINE_AA,
        )

    # -------------------------------------------------------------
    # 4. Horizontal Separator Line & Dedicated Warning Banner Strip
    # -------------------------------------------------------------
    cv2.line(panel, (0, 89), (panel_width, 89), (50, 50, 50), 1)

    # Positioned in the space below the telemetry cards (y: 93 to 121)
    render_warning_banner_strip(
        panel=panel,
        warning_event=warning_event,
        x1=14,
        y1=93,
        x2=panel_width - 14,
        y2=121,
    )

    return panel


def render_stereo_display(
    left_img: np.ndarray,
    right_img: np.ndarray,
    frame_id: int,
    timestamp: float,
    show_epipolar: bool,
    tracks: Optional[List[TrackedVehicle]] = None,
    track_depths: Optional[Dict[int, float]] = None,
    in_path_track_ids: Optional[Set[int]] = None,
    cipv: Optional[VehicleSpatialState] = None,
    cipv_kinematics: Optional[KinematicsData] = None,
    warning_event: Optional[WarningEvent] = None,
) -> np.ndarray:
    """
    Stacks stereo feeds horizontally and attaches the telemetry and warning panel at the bottom.
    Camera video feeds are kept completely clean of warning banner overlays.
    """
    display_left = left_img.copy()
    display_right = right_img.copy()

    # Draw minimal bounding boxes and in-path red highlighting on the left camera feed
    if tracks:
        display_left = draw_tracked_vehicles(
            display_left,
            tracks,
            in_path_track_ids=in_path_track_ids,
        )

    # Epipolar scanlines (toggleable with 'E')
    if show_epipolar:
        display_left = draw_epipolar_lines(display_left, line_interval=24)
        display_right = draw_epipolar_lines(display_right, line_interval=24)

    # 1. Horizontal camera frame concatenation
    combined_views = np.hstack((display_left, display_right))
    combined_h, combined_w = combined_views.shape[:2]
    half_w = combined_w // 2

    cv2.line(combined_views, (half_w, 0),
             (half_w, combined_h), (50, 50, 50), 2)

    # 2. Top Header HUD Bar
    dt = datetime.fromtimestamp(timestamp, tz=timezone.utc)
    time_str = dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    lines_status = "ON [yL == yR]" if show_epipolar else "OFF"
    num_tracked = len(tracks) if tracks is not None else 0

    hud_text = (
        f"Frame: {frame_id:04d} | Time: {time_str} | "
        f"Resolution: {left_img.shape[1]}x{left_img.shape[0]} | "
        f"Active Tracks: {num_tracked} | Grid (E): {lines_status}"
    )

    cv2.rectangle(combined_views, (0, 0), (combined_w, 28), (20, 20, 20), -1)
    cv2.putText(
        combined_views,
        hud_text,
        (12, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )

    # 3. Bottom Dashboard Panel with Telemetry Cards and Warning Banner
    telemetry_panel = render_telemetry_panel(
        panel_width=combined_w,
        tracks=tracks or [],
        track_depths=track_depths or {},
        cipv=cipv,
        cipv_kinematics=cipv_kinematics,
        warning_event=warning_event,
        panel_height=126,
    )

    # 4. Vertical stack: Clean Camera Feeds + Bottom Telemetry & Warning Panel
    return np.vstack((combined_views, telemetry_panel))


class StereoDisplay:
    """
    Display Manager for window management, rendering orchestration, and user input handling.
    """

    def __init__(self, window_name: str = "VFCWS - Forward Collision Warning System") -> None:
        self.window_name = window_name
        self.show_epipolar: bool = False
        self.paused: bool = False
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)

    def render(
        self,
        left_img: np.ndarray,
        right_img: np.ndarray,
        frame_id: int,
        timestamp: float,
        tracks: Optional[List[TrackedVehicle]] = None,
        track_depths: Optional[Dict[int, float]] = None,
        in_path_track_ids: Optional[Set[int]] = None,
        cipv: Optional[VehicleSpatialState] = None,
        cipv_kinematics: Optional[KinematicsData] = None,
        warning_event: Optional[WarningEvent] = None,
    ) -> np.ndarray:
        """Renders the comprehensive visual display."""
        return render_stereo_display(
            left_img=left_img,
            right_img=right_img,
            frame_id=frame_id,
            timestamp=timestamp,
            show_epipolar=self.show_epipolar,
            tracks=tracks,
            track_depths=track_depths,
            in_path_track_ids=in_path_track_ids,
            cipv=cipv,
            cipv_kinematics=cipv_kinematics,
            warning_event=warning_event,
        )

    def show(self, view: np.ndarray, delay_ms: int = 1) -> bool:
        """
        Presents the rendered frame and polls keyboard interactions.
        Returns False if the application should terminate (ESC or 'q'), True otherwise.
        """
        cv2.imshow(self.window_name, view)
        key = cv2.waitKey(delay_ms if not self.paused else 30) & 0xFF

        if key in (ord("q"), 27):  # ESC or Q
            return False
        elif key == ord(" "):       # Space toggle
            self.paused = not self.paused
        elif key in (ord("e"), ord("E")):
            self.show_epipolar = not self.show_epipolar

        return True

    def close(self) -> None:
        """Closes all OpenCV display windows."""
        cv2.destroyAllWindows()
