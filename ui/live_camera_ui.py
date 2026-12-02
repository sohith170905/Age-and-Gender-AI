"""
Live Camera UI components and styling for AgeVision AI.
Provides high-fidelity layout matching Reference Image 1.
"""

from typing import List, Tuple, Dict, Any, Optional
import io
import json
import base64
import html
from PIL import Image, ImageDraw, ImageFont


def clean_html_string(html_str: str) -> str:
    """Dedents, strips each line, removes blank lines, and joins with no newlines.

    Prevents Markdown from interpreting 4+ spaces of indentation as a code block.
    """
    lines = [line.strip() for line in html_str.splitlines() if line.strip()]
    return "".join(lines)


def image_to_data_uri(image: Image.Image, format: str = "JPEG") -> str:
    """Convert PIL image to base64 Data URI."""
    buf = io.BytesIO()
    if format.upper() == "PNG":
        image.save(buf, format="PNG")
        mime = "image/png"
    else:
        image.convert("RGB").save(buf, format="JPEG", quality=90)
        mime = "image/jpeg"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _load_overlay_font(size: int) -> ImageFont.ImageFont:
    for font_name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _format_live_age_text(pred: Dict[str, Any]) -> str:
    age_val = pred.get("age")
    if age_val is None:
        return "?"
    try:
        center = int(round(float(age_val)))
        low = max(0, center - 3)
        high = min(116, center + 3)
        return f"{low}–{high}"
    except Exception:
        return str(age_val)


def draw_live_camera_detections(
    image: Image.Image,
    faces: List[Tuple[int, int, int, int]],
    predictions: Optional[List[Optional[Dict[str, Any]]]] = None,
    hud_text: Optional[str] = None,
) -> Image.Image:
    """Draw 2px violet rounded bounding boxes, clamped label pills, and proportional translucent HUD."""
    output = image.copy() if image.mode == "RGB" else image.convert("RGB")
    draw = ImageDraw.Draw(output, "RGBA")

    w_img, h_img = output.size
    min_dim = max(1, min(w_img, h_img))
    font_size = max(12, min(22, int(round(w_img * 0.017))))
    line_w = 2 if w_img <= 960 else max(2, int(round(min_dim * 0.0028)))
    corner_r = max(8, int(round(min_dim * 0.016)))
    font = _load_overlay_font(font_size)

    for i, box in enumerate(faces, start=1):
        x, y, w, h = (int(round(v)) for v in box)
        x = max(0, min(x, w_img - 2))
        y = max(0, min(y, h_img - 2))
        w = max(2, min(w, w_img - x))
        h = max(2, min(h, h_img - y))

        # 1. Crisp 2px violet rounded bounding box (#8B5CF6)
        draw.rounded_rectangle(
            [x, y, x + w, y + h],
            radius=corner_r,
            outline=(139, 92, 246, 245),
            width=line_w,
        )

        # 2. Pill label text
        pred = predictions[i - 1] if predictions and i - 1 < len(predictions) else None
        if pred:
            gender_val = pred.get("gender", "Unknown")
            age_txt = _format_live_age_text(pred)
            parts = [str(i), str(gender_val), age_txt]
            if pred.get("emotion"):
                parts.append(str(pred["emotion"]).title())
            label = " · ".join(parts)
        else:
            label = f"{i} · Detecting…"

        try:
            bbox = draw.textbbox((0, 0), label, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
        except Exception:
            text_w = int(len(label) * font_size * 0.58)
            text_h = font_size

        pad_x = max(8, int(round(font_size * 0.58)))
        pad_y = max(4, int(round(font_size * 0.28)))
        pill_w = min(w_img - 12, text_w + (pad_x * 2))
        pill_h = text_h + (pad_y * 2)

        pill_x1 = max(6, min(x + (w // 2) - (pill_w // 2), w_img - pill_w - 6))
        if y - pill_h - 6 >= 6:
            pill_y1 = y - pill_h - 6
        elif y + h + 6 + pill_h <= h_img - 6:
            pill_y1 = y + h + 6
        elif y + 6 + pill_h <= h_img - 6:
            pill_y1 = y + 6
        else:
            pill_y1 = max(6, min(y, h_img - pill_h - 6))
        pill_x2 = pill_x1 + pill_w
        pill_y2 = pill_y1 + pill_h

        draw.rounded_rectangle(
            [pill_x1, pill_y1, pill_x2, pill_y2],
            radius=max(6, pill_h // 2),
            fill=(91, 46, 219, 224),
            outline=(196, 181, 253, 180),
            width=1,
        )
        draw.text(
            (pill_x1 + pad_x, pill_y1 + pad_y - 1),
            label,
            fill=(255, 255, 255, 255),
            font=font,
        )

    if hud_text:
        hud_size = max(12, min(19, int(round(w_img * 0.0155))))
        hud_font = _load_overlay_font(hud_size)
        try:
            hbbox = draw.textbbox((0, 0), hud_text, font=hud_font)
            htw = hbbox[2] - hbbox[0]
            hth = hbbox[3] - hbbox[1]
        except Exception:
            htw = int(len(hud_text) * hud_size * 0.58)
            hth = hud_size
        dot_r = max(3, int(round(hud_size * 0.22)))
        hpad_x = max(10, int(round(hud_size * 0.65)))
        hpad_y = max(5, int(round(hud_size * 0.35)))
        hp_w = htw + hpad_x * 2 + dot_r * 2 + 8
        hp_h = hth + hpad_y * 2
        hx1, hy1 = 12, 12
        hx2 = min(w_img - 12, hx1 + hp_w)
        hy2 = hy1 + hp_h
        draw.rounded_rectangle(
            [hx1, hy1, hx2, hy2],
            radius=max(8, hp_h // 2),
            fill=(15, 14, 28, 195),
            outline=(139, 92, 246, 165),
            width=1,
        )
        dot_cx = hx1 + hpad_x + dot_r
        dot_cy = hy1 + hp_h // 2
        draw.ellipse(
            [dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r],
            fill=(16, 185, 129, 255),
        )
        draw.text(
            (dot_cx + dot_r + 8, hy1 + hpad_y - 1),
            hud_text,
            fill=(244, 244, 252, 255),
            font=hud_font,
        )

    return output


def render_live_camera_header_html(status: str = "Idle") -> str:
    """Render top breadcrumb, status pill, heading, subtitle, and info banner."""
    # Determine status pill classes from real hardware/permission state
    status_lower = (status or "idle").lower().strip()
    if "ready" in status_lower or status_lower == "live":
        pill_class = "status-ready"
        dot_color = "#10B981"
        status_text = "Live" if status_lower == "live" else "Camera ready"
    elif "waiting" in status_lower:
        pill_class = "status-init"
        dot_color = "#F59E0B"
        status_text = "Waiting for frames"
    elif "request" in status_lower or "initial" in status_lower or "connect" in status_lower:
        pill_class = "status-init"
        dot_color = "#F59E0B"
        status_text = "Requesting permission" if "request" in status_lower else "Connecting"
    elif "blocked" in status_lower or "denied" in status_lower:
        pill_class = "status-error"
        dot_color = "#EF4444"
        status_text = "Blocked"
    elif "no camera" in status_lower or "notfound" in status_lower:
        pill_class = "status-error"
        dot_color = "#EF4444"
        status_text = "No camera found"
    elif "no frames" in status_lower or "timeout" in status_lower:
        pill_class = "status-error"
        dot_color = "#EF4444"
        status_text = "No frames received"
    elif "in use" in status_lower or "notreadable" in status_lower or "busy" in status_lower:
        pill_class = "status-error"
        dot_color = "#EF4444"
        status_text = "In use"
    elif "unavail" in status_lower or "error" in status_lower:
        pill_class = "status-error"
        dot_color = "#EF4444"
        status_text = "Camera unavailable"
    elif "process" in status_lower:
        pill_class = "status-processing"
        dot_color = "#8B5CF6"
        status_text = "Processing"
    else:
        pill_class = "status-idle"
        dot_color = "#94A3B8"
        status_text = "Idle" if "idle" in status_lower else status

    return clean_html_string(f"""
    <div class="live-camera-header-wrap">
        <div class="live-camera-top-row">
            <div class="header-breadcrumb">
                <span class="breadcrumb-app">AgeVision AI</span>
                <span class="breadcrumb-sep">/</span>
                <span class="breadcrumb-current">Live Camera</span>
            </div>
            <div class="live-camera-status-pill {pill_class}" id="live-camera-header-status-pill">
                <span class="status-dot" style="background-color: {dot_color};"></span>
                <span class="status-text">{status_text}</span>
            </div>
        </div>

        <div class="camera-title-row">
            <div class="camera-title-icon-badge">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#A78BFA" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"></path>
                    <circle cx="12" cy="13" r="4"></circle>
                </svg>
            </div>
            <h1 class="camera-header-title">Live Camera</h1>
        </div>
        <p class="camera-header-desc">
            Analyse faces in real time or from a snapshot. Both use the same detector and age and gender pipeline as Analyze.
        </p>

        <div class="camera-security-banner">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#A78BFA" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="banner-info-icon">
                <circle cx="12" cy="12" r="10"></circle>
                <line x1="12" y1="16" x2="12" y2="12"></line>
                <line x1="12" y1="8" x2="12.01" y2="8"></line>
            </svg>
            <span class="banner-text">Frames stay in memory and are never saved. Camera access requires localhost or HTTPS.</span>
        </div>
    </div>
    """)


def render_face_result_card_html(
    face_idx: int,
    pred: Dict[str, Any],
    face_crop_uri: Optional[str] = None
) -> str:
    """Render the individual Face result card matching Reference Image 1."""
    gender = pred.get("gender", "Unknown")
    gender_conf = float(pred.get("gender_confidence", 95.0))
    gender_band = "High" if gender_conf >= 85.0 else ("Medium" if gender_conf >= 60.0 else "Low")
    gender_disp = min(98.0, max(0.0, gender_conf))
    age = int(round(float(pred.get("age", 25))))
    age_low = max(0, age - 3)
    age_high = min(116, age + 3)
    age_group = pred.get("age_group", "20–29")
    age_conf_raw = pred.get("age_confidence")
    if age_conf_raw is not None:
        try:
            acv = float(age_conf_raw)
            ac_band = "High" if acv >= 85.0 else ("Medium" if acv >= 60.0 else "Low")
            age_conf = f"{ac_band} ({min(98.0, max(0.0, acv)):.0f}%)"
        except Exception:
            age_conf = f"{age_conf_raw}%" if not str(age_conf_raw).endswith("%") else str(age_conf_raw)
    else:
        age_conf = "Medium (~75%)"
    emotion = pred.get("emotion")

    # Avatar image or placeholder
    if face_crop_uri:
        avatar_html = f'<img src="{face_crop_uri}" class="face-avatar-img" alt="Face {face_idx}" />'
    else:
        avatar_html = """
        <div class="face-avatar-placeholder">
            <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#A78BFA" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path>
                <circle cx="12" cy="7" r="4"></circle>
            </svg>
        </div>
        """

    # Emotion pill
    emotion_pill_html = ""
    if emotion:
        emotion_title = str(emotion).title()
        emotion_pill_html = f"""
        <span class="face-pill face-pill-emotion">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <circle cx="12" cy="12" r="10"></circle>
                <path d="M8 14s1.5 2 4 2 4-2 4-2"></path>
                <line x1="9" y1="9" x2="9.01" y2="9"></line>
                <line x1="15" y1="9" x2="15.01" y2="9"></line>
            </svg>
            <span>{emotion_title}</span>
        </span>
        """

    return clean_html_string(f"""
    <div class="live-face-result-card">
        <div class="face-card-header">
            <div class="face-avatar-circle">
                {avatar_html}
            </div>
            <div class="face-card-meta">
                <div class="face-card-title">Face {face_idx}</div>
                <div class="face-card-pills">
                    <span class="face-pill face-pill-gender">{gender}</span>
                    {emotion_pill_html}
                </div>
            </div>
        </div>

        <div class="face-card-age-section">
            <div class="age-col-left">
                <div class="age-stat-label">Estimated age (±3 yr MAE)</div>
                <div class="age-stat-value">{age_low}–{age_high} <span class="age-stat-unit">years (est. {age})</span></div>
            </div>
            <div class="age-col-right">
                <span class="age-group-pill">Age group: {age_group}</span>
            </div>
        </div>

        <div class="face-card-gender-conf">
            <div class="gender-conf-row">
                <span class="gender-conf-label">Gender confidence</span>
                <span class="gender-conf-val">{gender_band} ({gender_disp:.0f}%)</span>
            </div>
            <div class="gender-conf-bar-track">
                <div class="gender-conf-bar-fill" style="width: {gender_disp:.1f}%;"></div>
            </div>
        </div>

        <div class="face-card-disclaimer">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#8E8A9F" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="disclaimer-svg">
                <circle cx="12" cy="12" r="10"></circle>
                <line x1="12" y1="16" x2="12" y2="12"></line>
                <line x1="12" y1="8" x2="12.01" y2="8"></line>
            </svg>
            <span>Age confidence: {age_conf}. Visual estimate only — not an independently calibrated accuracy score.</span>
        </div>
    </div>
    """)


def render_empty_results_card_html(
    title: str = "Waiting for camera capture",
    message: str = "Take a snapshot or start the live stream to detect age, gender, and expressions."
) -> str:
    """Render an elegant empty/waiting state card when no faces or before snapshot is captured."""
    safe_title = html.escape(str(title), quote=True)
    safe_message = html.escape(str(message), quote=True)
    return clean_html_string(f"""
    <div class="live-empty-results-card">
        <div class="empty-icon-circle">
            <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#A78BFA" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"></path>
                <circle cx="12" cy="13" r="4"></circle>
            </svg>
        </div>
        <div class="empty-results-title">{safe_title}</div>
        <div class="empty-results-desc">{safe_message}</div>
    </div>
    """)


def render_analysing_results_card_html(
    title: str = "Analysing snapshot…",
    message: str = "Decoding frame, running face detection, and estimating age and gender."
) -> str:
    """Render a clear in-progress Analysing state with a CSS spinner in the Results panel."""
    safe_title = html.escape(str(title), quote=True)
    safe_message = html.escape(str(message), quote=True)
    return clean_html_string(f"""
    <div class="live-empty-results-card analysing-card" role="status" aria-live="polite">
        <div class="empty-icon-circle analysing-circle">
            <span class="live-snapshot-spinner" aria-hidden="true"></span>
        </div>
        <div class="empty-results-title">{safe_title}</div>
        <div class="empty-results-desc">{safe_message}</div>
    </div>
    """)


def render_result_skeleton_html(kind: str = "single", status_text: str = "Detecting faces…") -> str:
    """Render responsive pulsing skeleton placeholders for loading result cards."""
    safe_status = html.escape(str(status_text), quote=True)
    if kind == "emotion":
        bars = "".join(
            '<div class="av-skel-bar-row">'
            '<div class="av-skel av-skel-label"></div>'
            '<div class="av-skel av-skel-track"></div>'
            '<div class="av-skel av-skel-pct"></div>'
            "</div>"
            for _ in range(5)
        )
        return clean_html_string(f"""
        <div class="av-skel-card" role="status" aria-live="polite" aria-label="{safe_status}">
            <div class="av-skel-top">
                <div class="av-skel av-skel-pill"></div>
                <div class="av-skel av-skel-hero"></div>
            </div>
            <div class="av-skel-bars">{bars}</div>
            <div class="av-skel-caption">{safe_status}</div>
        </div>
        """)
    if kind == "group":
        cards = "".join(
            '<div class="av-skel-card">'
            '<div class="av-skel-row">'
            '<div class="av-skel av-skel-thumb"></div>'
            '<div class="av-skel-lines">'
            '<div class="av-skel av-skel-line-lg"></div>'
            '<div class="av-skel av-skel-line-md"></div>'
            '<div class="av-skel av-skel-line-sm"></div>'
            "</div></div></div>"
            for _ in range(2)
        )
        return clean_html_string(f"""
        <div class="av-skel-grid" role="status" aria-live="polite" aria-label="{safe_status}">
            {cards}
        </div>
        """)
    return clean_html_string(f"""
    <div class="av-skel-grid" role="status" aria-live="polite" aria-label="{safe_status}">
        <div class="av-skel-card">
            <div class="av-skel av-skel-line-md"></div>
            <div class="av-skel av-skel-media"></div>
        </div>
        <div class="av-skel-card">
            <div class="av-skel av-skel-row">
                <div class="av-skel av-skel-avatar"></div>
                <div class="av-skel-lines">
                    <div class="av-skel av-skel-line-lg"></div>
                    <div class="av-skel av-skel-line-md"></div>
                </div>
            </div>
            <div class="av-skel av-skel-line-lg" style="margin-top:14px;"></div>
            <div class="av-skel av-skel-line-md" style="margin-top:10px;"></div>
            <div class="av-skel av-skel-line-sm" style="margin-top:10px;"></div>
        </div>
    </div>
    """)


def render_error_results_card_html(
    title: str = "Error analysing snapshot",
    message: str = "Unable to process this snapshot. Click Clear photo and try again."
) -> str:
    """Render a distinct Error state card in the Results panel with a readable error message."""
    safe_title = html.escape(str(title), quote=True)
    safe_message = html.escape(str(message), quote=True)
    return clean_html_string(f"""
    <div class="live-empty-results-card camera-unavailable-card" role="alert" aria-live="polite">
        <div class="empty-icon-circle error-circle">
            <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#EF4444" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <circle cx="12" cy="12" r="10"></circle>
                <line x1="12" y1="8" x2="12" y2="12"></line>
                <line x1="12" y1="16" x2="12.01" y2="16"></line>
            </svg>
        </div>
        <div class="empty-results-title">{safe_title}</div>
        <div class="empty-results-desc">{safe_message}</div>
    </div>
    """)


def render_snapshot_warning_banner_html(message: str) -> str:
    """Render a concise non-fatal warning notice inside the Results panel."""
    safe_message = html.escape(str(message), quote=True)
    return clean_html_string(f"""
    <div class="live-snapshot-warning" role="status" aria-live="polite">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#FBBF24" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;margin-top:2px;">
            <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>
            <line x1="12" y1="9" x2="12" y2="13"></line>
            <line x1="12" y1="17" x2="12.01" y2="17"></line>
        </svg>
        <span>{safe_message}</span>
    </div>
    """)


def render_camera_unavailable_card_html(
    message: str = "Camera unavailable. Connect a webcam or check browser permissions."
) -> str:
    """Render a clear camera unavailable state card."""
    return clean_html_string(f"""
    <div class="live-empty-results-card camera-unavailable-card">
        <div class="empty-icon-circle error-circle">
            <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#EF4444" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <circle cx="12" cy="12" r="10"></circle>
                <line x1="15" y1="9" x2="9" y2="15"></line>
                <line x1="9" y1="9" x2="15" y2="15"></line>
            </svg>
        </div>
        <div class="empty-results-title">Camera Unavailable</div>
        <div class="empty-results-desc">{message}</div>
    </div>
    """)


def render_camera_error_banner_html(banner_id: str = "live-camera-error-banner") -> str:
    """Render an initially hidden in-UI error alert populated dynamically on camera errors."""
    return clean_html_string(f"""
    <div class="live-camera-error-banner" id="{banner_id}" role="alert" aria-live="polite">
        <div class="error-banner-left">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#EF4444" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;margin-top:2px;">
                <circle cx="12" cy="12" r="10"></circle>
                <line x1="12" y1="8" x2="12" y2="12"></line>
                <line x1="12" y1="16" x2="12.01" y2="16"></line>
            </svg>
            <div>
                <div class="error-banner-title" id="live-camera-error-title"></div>
                <div class="error-banner-body" id="live-camera-error-body"></div>
            </div>
        </div>
        <button type="button" class="error-banner-retry-btn" id="live-camera-retry-btn">Retry camera</button>
    </div>
    """)


_CAM_COORDINATOR_TOP_JS = r"""(function() {
  try {
    if (window.__ageVisionCamTopVer === 7) return;
    window.__ageVisionCamTopVer = 7;

    const pWin = window;
    const pDoc = document;
    const LS_KEYS = [
      "streamlit-webrtc:device-ids:age_gender_live_stream",
      "streamlit-webrtc:device-ids"
    ];

    if (pWin.__ageVisionCam) {
      try {
        if (pWin.__ageVisionCam.pollTimer) pWin.clearInterval(pWin.__ageVisionCam.pollTimer);
        if (pWin.__ageVisionCam.noFramesTimer) pWin.clearTimeout(pWin.__ageVisionCam.noFramesTimer);
        if (pWin.__ageVisionCam.observer) pWin.__ageVisionCam.observer.disconnect();
        if (pWin.__ageVisionCam._deviceChangeHandler && pWin.navigator && pWin.navigator.mediaDevices) {
          pWin.navigator.mediaDevices.removeEventListener("devicechange", pWin.__ageVisionCam._deviceChangeHandler);
        }
        if (pWin.__ageVisionCam._pageHideHandler) {
          pWin.removeEventListener("pagehide", pWin.__ageVisionCam._pageHideHandler);
        }
        if (pWin.__ageVisionCam._pointerDownHandler) {
          pDoc.removeEventListener("pointerdown", pWin.__ageVisionCam._pointerDownHandler, true);
        }
        if (pWin.__ageVisionCam._keyDownHandler) {
          pDoc.removeEventListener("keydown", pWin.__ageVisionCam._keyDownHandler, true);
        }
      } catch (e) {}
    }

    const prevState = pWin.__ageVisionCam || {};
    const camState = {
      tracks: prevState.tracks instanceof Set ? prevState.tracks : new Set(),
      iframeTracks: prevState.iframeTracks instanceof Set ? prevState.iframeTracks : new Set(),
      context: prevState.context || "",
      cfg: prevState.cfg || { pageMode: "live_camera", cameraMode: "Snapshot", streamPlaying: false },
      probeInFlight: false,
      streamConnecting: false,
      firstFrameArrived: false,
      userStopped: false,
      retryAutoStart: false,
      noFramesTimer: null,
      probeDoneForContext: "",
      lastError: null,
      pollTimer: null,
      observer: null,
      deviceListenerAttached: false,
      permStatusBound: false,
      _deviceChangeHandler: null,
      _pageHideHandler: null,
      _pointerDownHandler: null,
      _keyDownHandler: null,
      stopAll: null,
      applyConfig: null
    };
    pWin.__ageVisionCam = camState;

    function clearNoFramesTimer() {
      if (camState.noFramesTimer) {
        pWin.clearTimeout(camState.noFramesTimer);
        camState.noFramesTimer = null;
      }
    }

    function clickIframeStopButton() {
      try {
        const f = pDoc.querySelector('iframe[title*="streamlit_webrtc"]');
        if (f && f.contentDocument) {
          const stopBtn = Array.from(f.contentDocument.querySelectorAll("button")).find(
            b => (b.innerText || "").trim().toUpperCase() === "STOP"
          );
          if (stopBtn) stopBtn.click();
        }
      } catch (e) {}
    }

    function wireSnapshotVideo(v) {
      if (!v || v.__ageVisionSnapWired) return;
      v.__ageVisionSnapWired = true;
      const onSnapFrame = () => {
        if (v.videoWidth > 0 && v.videoHeight > 0 && v.readyState >= 2 && !v.ended) {
          camState.firstFrameArrived = true;
          camState.streamConnecting = false;
          camState.probeInFlight = false;
          clearNoFramesTimer();
          syncBadge();
        }
      };
      ["loadedmetadata", "loadeddata", "canplay", "playing", "resize"].forEach(ev => {
        v.addEventListener(ev, onSnapFrame);
      });
    }

    function hasValidPlayingFrame() {
      try {
        if (camState.cfg && camState.cfg.cameraMode === "Snapshot") {
          const snapVideos = Array.from(pDoc.querySelectorAll('[data-testid="stCameraInput"] video'));
          for (const v of snapVideos) {
            wireSnapshotVideo(v);
            if (v.videoWidth > 0 && v.videoHeight > 0 && v.readyState >= 2 && !v.ended) {
              return true;
            }
          }
          return false;
        }
        const f = pDoc.querySelector('iframe[title*="streamlit_webrtc"]');
        if (f && f.contentDocument) {
          const videos = Array.from(f.contentDocument.querySelectorAll("video"));
          for (const v of videos) {
            if (v.videoWidth > 0 && v.videoHeight > 0 && v.readyState >= 2 && !v.ended) {
              return true;
            }
          }
        }
        const camFpsText = (pDoc.getElementById("metric-camera-fps")?.innerText || "").trim();
        const camFpsVal = parseFloat(camFpsText);
        if (!Number.isNaN(camFpsVal) && camFpsVal > 0) return true;
      } catch (e) {}
      return false;
    }

    function armNoFramesTimer() {
      clearNoFramesTimer();
      camState.noFramesTimer = pWin.setTimeout(() => {
        camState.noFramesTimer = null;
        if (!camState.streamConnecting || camState.firstFrameArrived || hasValidPlayingFrame()) {
          return;
        }
        if (camState.cfg && camState.cfg.cameraMode === "Upload") {
          return;
        }
        camState.streamConnecting = false;
        camState.probeInFlight = false;
        camState.userStopped = true;
        clickIframeStopButton();
        stopAllTracks("no-frames-timeout");
        camState.lastError = {
          kind: "timeout",
          title: "No camera frames received within 10s",
          body: "The camera did not deliver valid frames within 10 seconds. Check that the camera is uncovered and not busy in another app, then click Retry camera."
        };
        renderErrorBanner(camState.lastError);
        syncBadge();
      }, 10000);
    }

    function ensureIframeButtonStyle(doc) {
      try {
        if (!doc || !doc.head || doc.getElementById("agevision-webrtc-btn-style")) return;
        const st = doc.createElement("style");
        st.id = "agevision-webrtc-btn-style";
        st.textContent = `
          button[data-agevision-locking="1"] {
            position: relative !important;
            color: transparent !important;
            opacity: 0.72 !important;
            cursor: wait !important;
          }
          button[data-agevision-locking="1"]::after {
            content: "Starting\\2026";
            color: #ffffff;
            font-size: inherit;
            font-weight: inherit;
            letter-spacing: inherit;
            position: absolute;
            inset: 0;
            display: flex;
            align-items: center;
            justify-content: center;
            pointer-events: none;
          }
        `;
        doc.head.appendChild(st);
      } catch (e) {}
    }

    function updateStartStopButtons(iframe) {
      try {
        const doc = iframe && iframe.contentDocument;
        if (!doc) return;
        ensureIframeButtonStyle(doc);
        const buttons = Array.from(doc.querySelectorAll("button"));
        for (const btn of buttons) {
          const txt = (btn.innerText || "").trim().toUpperCase();
          if (txt === "START" || btn.getAttribute("data-agevision-locking") === "1") {
            const lock = !!(camState.streamConnecting && !camState.firstFrameArrived && !camState.lastError && txt !== "STOP");
            btn.disabled = lock;
            btn.setAttribute("aria-busy", lock ? "true" : "false");
            btn.style.opacity = lock ? "0.72" : "";
            btn.style.cursor = lock ? "wait" : "";
            if (lock) btn.setAttribute("data-agevision-locking", "1");
            else btn.removeAttribute("data-agevision-locking");
          } else if (txt === "STOP") {
            btn.removeAttribute("data-agevision-locking");
            btn.disabled = false;
            btn.setAttribute("aria-busy", "false");
            btn.style.opacity = "";
            btn.style.cursor = "";
          }
        }
      } catch (e) {}
    }

    function updateIframeFrameOverlay(iframe) {
      try {
        const doc = iframe && iframe.contentDocument;
        if (!doc || !doc.body) return;
        if (hasValidPlayingFrame()) {
          camState.firstFrameArrived = true;
          camState.streamConnecting = false;
          clearNoFramesTimer();
        }
        const existing = doc.getElementById("agevision-webrtc-frame-overlay");
        const shouldShowWaiting = !!(
          camState.cfg &&
          camState.cfg.cameraMode === "Live Stream" &&
          (camState.streamConnecting || (camState.cfg.streamPlaying && !camState.firstFrameArrived)) &&
          !camState.firstFrameArrived &&
          !camState.lastError
        );
        if (doc.body) {
          doc.body.dataset.avRtcState = shouldShowWaiting ? "waiting" : (camState.lastError ? "error" : (camState.firstFrameArrived ? "live" : "idle"));
        }
        if (!shouldShowWaiting) {
          if (existing) existing.remove();
          return;
        }
        let ov = existing;
        if (!ov) {
          ov = doc.createElement("div");
          ov.id = "agevision-webrtc-frame-overlay";
          ov.setAttribute("role", "status");
          ov.setAttribute("aria-live", "polite");
          ov.innerHTML = '<span class="av-wait-dot"></span><span>Waiting for frames…</span>';
          const videoParent = doc.querySelector("video")?.parentElement || doc.querySelector("#root") || doc.body;
          if (videoParent && pWin.getComputedStyle(videoParent).position === "static") {
            videoParent.style.position = "relative";
          }
          (videoParent || doc.body).appendChild(ov);
        }
      } catch (e) {}
    }

    function getSavedDeviceId() {
      for (const k of LS_KEYS) {
        try {
          const raw = pWin.localStorage.getItem(k);
          if (raw) {
            const parsed = JSON.parse(raw);
            if (parsed && typeof parsed.video === "string" && parsed.video) {
              return parsed.video;
            }
          }
        } catch (e) {}
      }
      return "";
    }

    function setSavedDeviceId(deviceId) {
      const payload = JSON.stringify(deviceId ? { video: deviceId } : {});
      for (const k of LS_KEYS) {
        try {
          if (deviceId) pWin.localStorage.setItem(k, payload);
          else pWin.localStorage.removeItem(k);
        } catch (e) {}
      }
    }

    function stopTracksOnVideoEl(videoEl) {
      try {
        const src = videoEl && videoEl.srcObject;
        if (src && typeof src.getTracks === "function") {
          src.getTracks().forEach(t => {
            try { t.stop(); } catch (e) {}
            camState.tracks.delete(t);
            camState.iframeTracks.delete(t);
          });
          videoEl.srcObject = null;
        }
      } catch (e) {}
    }

    function stopIframeTracks() {
      let stoppedAny = false;
      Array.from(camState.iframeTracks).forEach(t => {
        if (t.readyState === "live") stoppedAny = true;
        try { t.stop(); } catch (e) {}
        camState.iframeTracks.delete(t);
        camState.tracks.delete(t);
      });
      try {
        const f = pDoc.querySelector('iframe[title*="streamlit_webrtc"]');
        if (f && f.contentDocument) {
          f.contentDocument.querySelectorAll("video").forEach(v => {
            const src = v.srcObject;
            if (src && typeof src.getTracks === "function" && src.getTracks().some(t => t.readyState === "live")) {
              stoppedAny = true;
            }
            stopTracksOnVideoEl(v);
          });
        }
      } catch (e) {}
      return stoppedAny;
    }

    function stopAllTracks(reason) {
      clearNoFramesTimer();
      camState.streamConnecting = false;
      camState.firstFrameArrived = false;
      Array.from(camState.tracks).forEach(t => {
        try { t.stop(); } catch (e) {}
        camState.tracks.delete(t);
        camState.iframeTracks.delete(t);
      });
      Array.from(camState.iframeTracks).forEach(t => {
        try { t.stop(); } catch (e) {}
        camState.iframeTracks.delete(t);
      });
      try {
        pDoc.querySelectorAll("video").forEach(stopTracksOnVideoEl);
        const f = pDoc.querySelector('iframe[title*="streamlit_webrtc"]');
        if (f && f.contentDocument) {
          f.contentDocument.querySelectorAll("video").forEach(stopTracksOnVideoEl);
        }
      } catch (e) {}
      if (reason !== "keep-probe") {
        camState.probeInFlight = false;
      }
      syncBadge();
    }
    camState.stopAll = stopAllTracks;

    function hasLiveVideoTrack() {
      let live = false;
      Array.from(camState.tracks).forEach(t => {
        if (t.readyState === "live") {
          if (t.kind === "video") live = true;
        } else {
          camState.tracks.delete(t);
          camState.iframeTracks.delete(t);
        }
      });
      if (live) return true;
      try {
        const videos = Array.from(pDoc.querySelectorAll("video"));
        const f = pDoc.querySelector('iframe[title*="streamlit_webrtc"]');
        if (f && f.contentDocument) {
          videos.push(...Array.from(f.contentDocument.querySelectorAll("video")));
        }
        for (const v of videos) {
          const tracks = v.srcObject && v.srcObject.getVideoTracks ? v.srcObject.getVideoTracks() : [];
          if (tracks.some(t => t.readyState === "live")) return true;
        }
      } catch (e) {}
      return false;
    }

    function setBadgeState(kind, label) {
      const pill = pDoc.getElementById("live-camera-header-status-pill");
      if (!pill) return;
      const dot = pill.querySelector(".status-dot");
      const txt = pill.querySelector(".status-text");
      pill.classList.remove("status-idle", "status-init", "status-ready", "status-error", "status-processing");
      let cls = "status-idle";
      let color = "#94A3B8";
      if (kind === "ready") { cls = "status-ready"; color = "#10B981"; }
      else if (kind === "requesting") { cls = "status-init"; color = "#F59E0B"; }
      else if (kind === "blocked" || kind === "no-camera" || kind === "in-use" || kind === "error") {
        cls = "status-error"; color = "#EF4444";
      }
      pill.classList.add(cls);
      if (dot) dot.style.backgroundColor = color;
      if (txt) txt.textContent = label;
    }

    function clearStampedPanel() {
      try {
        const badge = pDoc.querySelector(".results-count-badge[data-av-cam-stamped='1']");
        if (badge) {
          badge.className = badge.getAttribute("data-av-orig-cls") || "results-count-badge";
          badge.textContent = badge.getAttribute("data-av-orig-txt") || "Waiting";
          badge.removeAttribute("data-av-cam-stamped");
        }
        const emptyCard = pDoc.querySelector(".live-empty-results-card[data-av-cam-stamped='1']");
        if (emptyCard) {
          emptyCard.className = emptyCard.getAttribute("data-av-orig-cls") || "live-empty-results-card";
          const emptyTitle = emptyCard.querySelector(".empty-results-title");
          const emptyDesc = emptyCard.querySelector(".empty-results-desc");
          if (emptyTitle && emptyTitle.hasAttribute("data-av-orig-txt")) {
            emptyTitle.textContent = emptyTitle.getAttribute("data-av-orig-txt");
          }
          if (emptyDesc && emptyDesc.hasAttribute("data-av-orig-txt")) {
            emptyDesc.textContent = emptyDesc.getAttribute("data-av-orig-txt");
          }
          emptyCard.removeAttribute("data-av-cam-stamped");
        }
      } catch (e) {}
    }

    function updateSnapLeftStrip(tone, label, detail) {
      try {
        const strip = pDoc.querySelector('[data-testid="av-snap-cam-state"]');
        if (!strip) return;
        const statusAttr = strip.getAttribute("data-av-py-status") || "";
        if (statusAttr === "results" || statusAttr === "error" || statusAttr === "working" || statusAttr === "no_face" || statusAttr === "uploaded") {
          return;
        }
        const pill = strip.querySelector(".av-state-pill");
        const det = strip.querySelector(".av-state-strip-label");
        if (pill) {
          pill.classList.remove("tone-waiting", "tone-uploaded", "tone-working", "tone-ready", "tone-error");
          pill.classList.add("tone-" + tone);
          pill.textContent = label;
        }
        if (det) det.textContent = detail;
      } catch (e) {}
    }

    function syncRightPanelState(kind, label) {
      try {
        if (!camState.cfg) return;
        if (camState.cfg.cameraMode === "Upload") {
          clearStampedPanel();
          return;
        }
        const badge = pDoc.querySelector(".results-count-badge");
        const emptyCard = pDoc.querySelector(".live-empty-results-card");
        const emptyTitle = pDoc.querySelector(".live-empty-results-card .empty-results-title");
        const emptyDesc = pDoc.querySelector(".live-empty-results-card .empty-results-desc");
        if (badge && !badge.hasAttribute("data-av-orig-txt")) {
          badge.setAttribute("data-av-orig-cls", badge.className);
          badge.setAttribute("data-av-orig-txt", (badge.textContent || "").trim());
        }
        if (emptyCard && !emptyCard.hasAttribute("data-av-orig-cls")) {
          emptyCard.setAttribute("data-av-orig-cls", emptyCard.className);
          if (emptyTitle) emptyTitle.setAttribute("data-av-orig-txt", (emptyTitle.textContent || "").trim());
          if (emptyDesc) emptyDesc.setAttribute("data-av-orig-txt", (emptyDesc.textContent || "").trim());
        }

        if (camState.cfg.pageMode === "live_camera" && camState.cfg.cameraMode === "Live Stream") {
          const hasCards = pDoc.querySelectorAll(".live-face-result-card").length > 0;
          if (kind === "ready") {
            if (badge && !badge.innerText.includes("face")) {
              badge.className = "results-count-badge badge-live";
              badge.textContent = "Live";
              badge.setAttribute("data-av-cam-stamped", "1");
            }
            if (!hasCards && emptyTitle && emptyTitle.textContent.includes("Waiting for frames")) {
              emptyTitle.textContent = "Live stream active";
              if (emptyDesc) emptyDesc.textContent = "Scanning video frames for faces. Center a face in good lighting to view predictions.";
            }
            return;
          }
          if (kind === "blocked" || kind === "no-camera" || kind === "in-use" || kind === "timeout" || kind === "error") {
            if (badge) {
              badge.className = "results-count-badge badge-error";
              badge.textContent = label;
              badge.setAttribute("data-av-cam-stamped", "1");
            }
            if (emptyCard && emptyTitle && emptyDesc && camState.lastError) {
              emptyCard.classList.remove("analysing-card");
              emptyCard.classList.add("camera-unavailable-card");
              emptyCard.setAttribute("data-av-cam-stamped", "1");
              emptyTitle.textContent = camState.lastError.title;
              emptyDesc.textContent = camState.lastError.body;
            }
            return;
          }
          if (kind === "requesting" || kind === "connecting") {
            if (badge) {
              badge.className = "results-count-badge badge-analysing";
              badge.textContent = label;
              badge.setAttribute("data-av-cam-stamped", "1");
            }
            if (!hasCards && emptyCard && emptyTitle && emptyDesc) {
              emptyCard.classList.remove("camera-unavailable-card");
              emptyCard.classList.add("analysing-card");
              emptyCard.setAttribute("data-av-cam-stamped", "1");
              emptyTitle.textContent = "Waiting for frames…";
              emptyDesc.textContent = "Camera stream is starting; waiting for the first valid video frame.";
            }
            return;
          }
          if (badge && !hasCards) {
            badge.className = "results-count-badge";
            badge.textContent = "Idle";
            badge.setAttribute("data-av-cam-stamped", "1");
          }
          if (!hasCards && emptyCard && emptyTitle && emptyDesc) {
            emptyCard.classList.remove("camera-unavailable-card", "analysing-card");
            emptyTitle.textContent = "Waiting for live stream";
            emptyDesc.textContent = "Click Start on the camera stream to begin real-time face detection.";
          }
          return;
        }

        if (camState.cfg.cameraMode === "Snapshot" && (camState.cfg.pageMode === "emotion" || camState.cfg.pageMode === "live_camera")) {
          const hasPythonActive = !!pDoc.querySelector(".emotion-result-card, .live-face-result-card, .camera-unavailable-card:not([data-av-cam-stamped='1']), .av-processing-lock, .av-skel-card");
          if (hasPythonActive) return;
          const isEmo = camState.cfg.pageMode === "emotion";
          if (kind === "ready") {
            updateSnapLeftStrip("ready", "Camera ready", "Camera live — click Take Photo below to capture a snapshot.");
            if (badge) {
              badge.className = "results-count-badge";
              badge.textContent = "Ready";
              badge.setAttribute("data-av-cam-stamped", "1");
            }
            if (emptyCard && emptyTitle && emptyDesc) {
              emptyCard.classList.remove("camera-unavailable-card", "analysing-card");
              emptyCard.setAttribute("data-av-cam-stamped", "1");
              emptyTitle.textContent = isEmo ? "Camera ready — waiting for snapshot" : "Camera ready — waiting for capture";
              emptyDesc.textContent = isEmo
                ? "Click Take Photo on the camera preview to run facial expression recognition."
                : "Click Take Photo on the camera preview to analyze age and gender.";
            }
            return;
          }
          if (kind === "blocked" || kind === "no-camera" || kind === "in-use" || kind === "timeout" || kind === "error") {
            const errTitle = camState.lastError ? camState.lastError.title : label;
            const errBody = camState.lastError ? camState.lastError.body : "Unable to access camera.";
            updateSnapLeftStrip("error", label, errTitle);
            if (badge) {
              badge.className = "results-count-badge badge-error";
              badge.textContent = label;
              badge.setAttribute("data-av-cam-stamped", "1");
            }
            if (emptyCard && emptyTitle && emptyDesc) {
              emptyCard.classList.remove("analysing-card");
              emptyCard.classList.add("camera-unavailable-card");
              emptyCard.setAttribute("data-av-cam-stamped", "1");
              emptyTitle.textContent = errTitle;
              emptyDesc.textContent = errBody;
            }
            return;
          }
          if (kind === "requesting" || kind === "connecting") {
            const detailMsg = kind === "requesting"
              ? "Allow camera access in your browser prompt."
              : "Connecting camera stream — waiting for the first valid frame.";
            updateSnapLeftStrip("working", label, detailMsg);
            if (badge) {
              badge.className = "results-count-badge badge-analysing";
              badge.textContent = label;
              badge.setAttribute("data-av-cam-stamped", "1");
            }
            if (emptyCard && emptyTitle && emptyDesc) {
              emptyCard.classList.remove("camera-unavailable-card");
              emptyCard.classList.add("analysing-card");
              emptyCard.setAttribute("data-av-cam-stamped", "1");
              emptyTitle.textContent = label + "…";
              emptyDesc.textContent = detailMsg;
            }
            return;
          }
          updateSnapLeftStrip("waiting", "Waiting", isEmo ? "Take a camera snapshot to estimate expressions." : "Click Take Photo when camera preview is live.");
          clearStampedPanel();
        }
      } catch (e) {}
    }

    function syncBadge() {
      const f = pDoc.querySelector('iframe[title*="streamlit_webrtc"]');
      if (f) {
        updateIframeFrameOverlay(f);
        updateStartStopButtons(f);
      }
      if (camState.cfg && camState.cfg.cameraMode === "Upload") {
        clearStampedPanel();
        return;
      }
      if (!pWin.isSecureContext) {
        setBadgeState("blocked", "Blocked");
        syncRightPanelState("blocked", "Blocked");
        return;
      }
      const isLiveMode = !!(camState.cfg && camState.cfg.cameraMode === "Live Stream");
      const isSnapMode = !!(camState.cfg && camState.cfg.cameraMode === "Snapshot");
      const hasTrack = hasLiveVideoTrack();
      const validFrame = hasValidPlayingFrame();
      if (isLiveMode && f && f.contentDocument && !validFrame && !camState.firstFrameArrived && !camState.lastError && !camState.userStopped) {
        const stopBtnPresent = Array.from(f.contentDocument.querySelectorAll("button")).some(
          b => (b.innerText || "").trim().toUpperCase() === "STOP"
        );
        if (stopBtnPresent && !camState.streamConnecting) {
          camState.streamConnecting = true;
          armNoFramesTimer();
          updateIframeFrameOverlay(f);
        }
      }
      if (isSnapMode && hasTrack && !validFrame && !camState.firstFrameArrived && !camState.lastError && !camState.userStopped) {
        if (!camState.streamConnecting) {
          camState.streamConnecting = true;
          armNoFramesTimer();
        }
      }
      if (camState.lastError) {
        const k = camState.lastError.kind;
        let lbl = "Camera unavailable";
        if (k === "blocked") lbl = "Blocked";
        else if (k === "no-camera") lbl = "No camera found";
        else if (k === "in-use") lbl = "In use";
        else if (k === "timeout") lbl = "No frames received";
        setBadgeState(k, lbl);
        syncRightPanelState(k, lbl);
        return;
      }
      if ((isLiveMode || isSnapMode) && (camState.streamConnecting || (hasTrack && !camState.firstFrameArrived && !validFrame))) {
        const lbl = isLiveMode ? "Waiting for frames" : "Connecting";
        setBadgeState("requesting", lbl);
        syncRightPanelState("connecting", lbl);
        return;
      }
      if (validFrame || (hasTrack && camState.firstFrameArrived)) {
        camState.streamConnecting = false;
        camState.probeInFlight = false;
        if (validFrame) camState.firstFrameArrived = true;
        clearNoFramesTimer();
        const readyLabel = isLiveMode ? "Live" : "Camera ready";
        setBadgeState("ready", readyLabel);
        syncRightPanelState("ready", readyLabel);
        return;
      }
      if (camState.probeInFlight) {
        setBadgeState("requesting", "Requesting permission");
        syncRightPanelState("requesting", "Requesting permission");
        return;
      }
      setBadgeState("idle", "Idle");
      syncRightPanelState("idle", "Idle");
    }

    function mapMediaError(err) {
      const name = (err && err.name) || "";
      const msg = (err && err.message) || "";
      if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") {
        return {
          kind: "blocked",
          title: "Camera permission is blocked",
          body: "To enable camera access: 1) Click the camera or lock icon in your browser's address bar, 2) Set Camera permission to Allow for this site, 3) Click Retry camera below (or reload the page)."
        };
      }
      if (name === "NotFoundError" || name === "DevicesNotFoundError") {
        return {
          kind: "no-camera",
          title: "No camera found",
          body: "No webcam or video input device was detected. Connect a camera or check your OS privacy settings, then click Retry camera."
        };
      }
      if (name === "NotReadableError" || name === "TrackStartError" || name === "AbortError") {
        return {
          kind: "in-use",
          title: "Camera is already in use",
          body: "Another application or browser tab is currently using the camera. Close it or switch tabs and click Retry camera."
        };
      }
      if (name === "OverconstrainedError" || name === "ConstraintNotSatisfiedError") {
        return {
          kind: "error",
          title: "Camera resolution unsupported",
          body: "The selected camera rejected the requested stream settings even after falling back to relaxed constraints. Try another camera or click Retry camera."
        };
      }
      return {
        kind: "error",
        title: "Camera error" + (name ? " (" + name + ")" : ""),
        body: msg || "Unable to access the camera. Verify permissions and device connection, then click Retry camera."
      };
    }

    function wireRetryButton() {
      const retryBtn = pDoc.getElementById("live-camera-retry-btn");
      if (retryBtn && !retryBtn.__ageVisionTopWired) {
        retryBtn.__ageVisionTopWired = true;
        retryBtn.addEventListener("click", () => {
          const prevErrKind = camState.lastError ? camState.lastError.kind : "";
          camState.lastError = null;
          camState.userStopped = false;
          camState.firstFrameArrived = false;
          camState.streamConnecting = false;
          renderErrorBanner(null);
          camState.probeDoneForContext = "";
          const shouldAutoStart = !!(camState.cfg && camState.cfg.cameraMode === "Live Stream" && prevErrKind);
          requestPermissionAndPopulate(true).then(() => {
            if (!shouldAutoStart || camState.lastError) return;
            try {
              const f = pDoc.querySelector('iframe[title*="streamlit_webrtc"]');
              if (f && f.contentDocument) {
                const startBtn = Array.from(f.contentDocument.querySelectorAll("button")).find(
                  b => (b.innerText || "").trim().toUpperCase() === "START" && !b.disabled
                );
                if (startBtn) startBtn.click();
              }
            } catch (e) {}
          });
        });
      }
    }

    function renderErrorBanner(mapped) {
      const banner = pDoc.getElementById("live-camera-error-banner");
      if (!banner) return;
      if (!mapped) {
        banner.classList.remove("is-visible");
        return;
      }
      const titleEl = pDoc.getElementById("live-camera-error-title");
      const bodyEl = pDoc.getElementById("live-camera-error-body");
      if (titleEl) titleEl.textContent = mapped.title;
      if (bodyEl) bodyEl.textContent = mapped.body;
      banner.classList.add("is-visible");
      wireRetryButton();
    }

    function normalizeVideoConstraints(rawVideo, preserveSavedDevice) {
      const vObj = (rawVideo && typeof rawVideo === "object") ? rawVideo : {};
      let devId = vObj.deviceId;
      if (!devId && preserveSavedDevice) {
        const saved = getSavedDeviceId();
        if (saved) devId = { ideal: saved };
      }
      const out = {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: vObj.facingMode || "user"
      };
      if (devId) out.deviceId = devId;
      return out;
    }

    function registerStreamTracks(stream, isIframe) {
      if (!stream || typeof stream.getTracks !== "function") return;
      stream.getTracks().forEach(track => {
        camState.tracks.add(track);
        if (isIframe) camState.iframeTracks.add(track);
        track.addEventListener("ended", () => {
          camState.tracks.delete(track);
          camState.iframeTracks.delete(track);
          if (isIframe && camState.cfg && camState.cfg.cameraMode === "Live Stream" && !camState.userStopped && !camState.lastError) {
            const perms = pWin.navigator && pWin.navigator.permissions;
            if (perms && typeof perms.query === "function") {
              perms.query({ name: "camera" }).then(res => {
                if (res && res.state === "denied") {
                  camState.lastError = mapMediaError({ name: "NotAllowedError" });
                  renderErrorBanner(camState.lastError);
                }
                syncBadge();
              }).catch(() => syncBadge());
            } else {
              syncBadge();
            }
          } else {
            syncBadge();
          }
        });
      });
    }

    function wireDeviceSelectEl(selectEl) {
      if (!selectEl || selectEl.__ageVisionTopWired) return;
      selectEl.__ageVisionTopWired = true;
      selectEl.addEventListener("change", () => {
        const newId = selectEl.value;
        setSavedDeviceId(newId);
        const f = pDoc.querySelector('iframe[title*="streamlit_webrtc"]');
        if (f && f.contentDocument) {
          const innerSel = f.contentDocument.querySelector('select[aria-label="Select camera"]');
          if (innerSel && innerSel.value !== newId) {
            const setter = Object.getOwnPropertyDescriptor(
              f.contentWindow.HTMLSelectElement.prototype, "value"
            ).set;
            setter.call(innerSel, newId);
            innerSel.dispatchEvent(new f.contentWindow.Event("change", { bubbles: true }));
          }
        }
      });
    }

    function wireRefreshButton() {
      const refreshBtn = pDoc.getElementById("live-camera-refresh-devices");
      if (refreshBtn && !refreshBtn.__ageVisionTopWired) {
        refreshBtn.__ageVisionTopWired = true;
        refreshBtn.addEventListener("click", () => {
          camState.probeDoneForContext = "";
          requestPermissionAndPopulate(true);
        });
      }
    }

    async function populateVideoDevices() {
      const selectEl = pDoc.getElementById("live-camera-device-select");
      const helpEl = pDoc.getElementById("live-camera-device-help");
      const md = pWin.navigator && pWin.navigator.mediaDevices;
      if (!md || typeof md.enumerateDevices !== "function") return [];
      try {
        const all = await md.enumerateDevices();
        const cams = all.filter(d => d.kind === "videoinput");
        if (!selectEl) return cams;
        selectEl.innerHTML = "";
        const validCams = cams.filter(d => d.deviceId && d.deviceId !== "");
        if (cams.length === 0) {
          const opt = pDoc.createElement("option");
          opt.value = "";
          opt.text = "No camera found";
          opt.disabled = true;
          selectEl.appendChild(opt);
          if (helpEl) helpEl.textContent = "Connect a camera and click Refresh.";
          if (!camState.lastError) {
            camState.lastError = mapMediaError({ name: "NotFoundError" });
            renderErrorBanner(camState.lastError);
            syncBadge();
          }
          return cams;
        }
        if (validCams.length === 0) {
          const opt = pDoc.createElement("option");
          opt.value = "";
          opt.text = "Allow camera access to list cameras…";
          selectEl.appendChild(opt);
          return cams;
        }
        const savedId = getSavedDeviceId();
        let chosenId = validCams.some(d => d.deviceId === savedId) ? savedId : validCams[0].deviceId;
        validCams.forEach((dev, idx) => {
          const opt = pDoc.createElement("option");
          opt.value = dev.deviceId;
          opt.text = dev.label || ("Camera " + (idx + 1));
          if (dev.deviceId === chosenId) opt.selected = true;
          selectEl.appendChild(opt);
        });
        setSavedDeviceId(chosenId);
        if (helpEl) {
          helpEl.textContent = validCams.length + " camera" + (validCams.length === 1 ? "" : "s") + " available. Live stream will use the selected device.";
        }
        wireDeviceSelectEl(selectEl);
        try {
          const f = pDoc.querySelector('iframe[title*="streamlit_webrtc"]');
          if (f && f.contentWindow && f.contentWindow.navigator && f.contentWindow.navigator.mediaDevices) {
            f.contentWindow.navigator.mediaDevices.dispatchEvent(new f.contentWindow.Event("devicechange"));
          }
        } catch (e) {}
        return validCams;
      } catch (e) {
        return [];
      }
    }

    function patchMediaDevices(targetWin, isIframe) {
      try {
        if (!targetWin || !targetWin.navigator || !targetWin.navigator.mediaDevices) return;
        const md = targetWin.navigator.mediaDevices;
        if (md.__ageVisionTopVer === 5) return;
        const origGUM = md.__ageVisionOrigGUM || (md.getUserMedia ? md.getUserMedia.bind(md) : null);
        if (!origGUM) return;
        md.__ageVisionOrigGUM = origGUM;
        md.__ageVisionTopVer = 5;
        md.__ageVisionPatched = true;
        md.getUserMedia = async function(constraints) {
          const req = constraints ? Object.assign({}, constraints) : { video: true };
          const hasVideo = !!req.video;
          if (hasVideo) {
            req.video = normalizeVideoConstraints(req.video, isIframe);
          }
          if (!isIframe) {
            const freed = stopIframeTracks();
            if (freed) {
              await new Promise(r => setTimeout(r, 150));
            }
          }
          camState.lastError = null;
          renderErrorBanner(null);
          camState.probeInFlight = true;
          syncBadge();
          try {
            const stream = await origGUM(req);
            camState.probeInFlight = false;
            registerStreamTracks(stream, isIframe);
            syncBadge();
            populateVideoDevices();
            return stream;
          } catch (err) {
            if (hasVideo && err && (err.name === "OverconstrainedError" || err.name === "ConstraintNotSatisfiedError")) {
              try {
                if (req.video && req.video.deviceId) setSavedDeviceId("");
                const relaxed1 = Object.assign({}, req, {
                  video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }
                });
                const streamR1 = await origGUM(relaxed1);
                camState.probeInFlight = false;
                registerStreamTracks(streamR1, isIframe);
                syncBadge();
                populateVideoDevices();
                return streamR1;
              } catch (err2) {
                if (err2 && (err2.name === "OverconstrainedError" || err2.name === "ConstraintNotSatisfiedError")) {
                  try {
                    const relaxed2 = Object.assign({}, req, { video: true });
                    const streamR2 = await origGUM(relaxed2);
                    camState.probeInFlight = false;
                    registerStreamTracks(streamR2, isIframe);
                    syncBadge();
                    populateVideoDevices();
                    return streamR2;
                  } catch (err3) {
                    err = err3;
                  }
                } else {
                  err = err2;
                }
              }
            }
            camState.probeInFlight = false;
            camState.lastError = mapMediaError(err);
            renderErrorBanner(camState.lastError);
            syncBadge();
            throw err;
          }
        };
      } catch (e) {}
    }

    async function requestPermissionAndPopulate(forcePrompt) {
      if (!pWin.isSecureContext || !pWin.navigator || !pWin.navigator.mediaDevices || !pWin.navigator.mediaDevices.getUserMedia) {
        camState.lastError = {
          kind: "blocked",
          title: "Secure context required",
          body: "Camera access requires http://localhost or HTTPS. Open this app on localhost or over HTTPS."
        };
        renderErrorBanner(camState.lastError);
        syncBadge();
        return;
      }
      if (hasLiveVideoTrack()) {
        await populateVideoDevices();
        syncBadge();
        return;
      }
      if (camState.probeInFlight) return;
      camState.probeInFlight = true;
      camState.lastError = null;
      renderErrorBanner(null);
      syncBadge();
      const origGUM = pWin.navigator.mediaDevices.__ageVisionOrigGUM || pWin.navigator.mediaDevices.getUserMedia.bind(pWin.navigator.mediaDevices);
      let probeStream = null;
      try {
        try {
          probeStream = await origGUM({
            video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
            audio: false
          });
        } catch (err) {
          if (err && (err.name === "OverconstrainedError" || err.name === "ConstraintNotSatisfiedError")) {
            probeStream = await origGUM({ video: true, audio: false });
          } else {
            throw err;
          }
        }
        if (probeStream) {
          probeStream.getTracks().forEach(t => { try { t.stop(); } catch (e) {} });
        }
        camState.probeInFlight = false;
        await populateVideoDevices();
        syncBadge();
      } catch (err) {
        camState.probeInFlight = false;
        camState.lastError = mapMediaError(err);
        renderErrorBanner(camState.lastError);
        const selectEl = pDoc.getElementById("live-camera-device-select");
        if (selectEl) {
          selectEl.innerHTML = "";
          const opt = pDoc.createElement("option");
          opt.value = "";
          opt.text = camState.lastError.title;
          selectEl.appendChild(opt);
        }
        syncBadge();
      }
    }

    function injectWebRtcIframeStyles(iframe) {
      try {
        const doc = iframe && iframe.contentDocument;
        if (!doc || !doc.head) return;
        const isLight = (pDoc.documentElement.getAttribute("data-theme") === "light") ||
          (pDoc.body && pDoc.body.getAttribute("data-theme") === "light") ||
          (function() {
            const appEl = pDoc.querySelector(".stApp");
            if (!appEl) return false;
            const bg = pWin.getComputedStyle(appEl).backgroundColor || "";
            const m = bg.match(/\d+/g);
            return m && m.length >= 3 && ((+m[0] + +m[1] + +m[2]) / 3 > 160);
          })();
        const existing = doc.getElementById("agevision-webrtc-iframe-style");
        const modeTag = isLight ? "light" : "dark";
        if (existing && existing.getAttribute("data-mode") === modeTag) return;
        const surfBg = isLight ? "#F8FAFC" : "#0E0E1A";
        const cardBg = isLight ? "#FFFFFF" : "#141422";
        const borderCol = isLight ? "#CBD5E1" : "#2D2D48";
        const textCol = isLight ? "#0F172A" : "#ECECF6";
        const mutedCol = isLight ? "#475569" : "#9E9EB8";
        const css = `
          html, body, #root {
            background: transparent !important;
            color: ${textCol} !important;
            font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
          }
          .MuiPaper-root {
            background: radial-gradient(circle at 50% 45%, rgba(139, 92, 246, 0.10), ${surfBg} 72%) !important;
            border: 1.5px dashed rgba(139, 92, 246, 0.38) !important;
            border-radius: 14px !important;
            min-height: 240px !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            gap: 10px !important;
            box-shadow: inset 0 0 28px rgba(139, 92, 246, 0.06) !important;
          }
          body:has(video) .MuiPaper-root {
            display: none !important;
          }
          body[data-av-rtc-state="waiting"] .MuiPaper-root::after,
          body[data-av-rtc-state="waiting"] .MuiPaper-root svg[data-testid="VideoLabelIcon"] {
            opacity: 0 !important;
          }
          .MuiPaper-root svg[data-testid="VideoLabelIcon"] {
            color: #8B5CF6 !important;
            background: rgba(139, 92, 246, 0.14) !important;
            border: 1px solid rgba(139, 92, 246, 0.35) !important;
            border-radius: 50% !important;
            padding: 14px !important;
            width: 56px !important;
            height: 56px !important;
            box-sizing: border-box !important;
          }
          .MuiPaper-root::after {
            content: "Camera stream idle — press Start to begin live analysis";
            font-size: 13px;
            font-weight: 500;
            color: ${mutedCol};
            letter-spacing: 0.01em;
          }
          #agevision-webrtc-frame-overlay {
            position: absolute;
            top: 12px;
            left: 12px;
            z-index: 25;
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 6px 12px;
            border-radius: 999px;
            background: rgba(15, 23, 42, 0.84);
            border: 1px solid rgba(167, 139, 250, 0.45);
            color: #F8FAFC;
            font-size: 12.5px;
            font-weight: 600;
            pointer-events: none;
          }
          #agevision-webrtc-frame-overlay .av-wait-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #F59E0B;
            animation: av-pulse 1.1s ease-in-out infinite;
          }
          @keyframes av-pulse {
            0%, 100% { opacity: 0.45; transform: scale(0.9); }
            50% { opacity: 1; transform: scale(1.15); }
          }
          video {
            border-radius: 12px !important;
            background: #0B0B14 !important;
            border: 1px solid ${borderCol} !important;
          }
          button.MuiButton-containedPrimary,
          button.MuiButton-root {
            border-radius: 10px !important;
            font-weight: 600 !important;
            text-transform: none !important;
            letter-spacing: 0.01em !important;
            transition: all 0.15s ease !important;
          }
          button:focus-visible, select:focus-visible {
            outline: 2px solid #A78BFA !important;
            outline-offset: 2px !important;
          }
          button.MuiButton-containedPrimary {
            background: linear-gradient(135deg, #7C3AED 0%, #6D28D9 100%) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(167, 139, 250, 0.35) !important;
            box-shadow: 0 4px 12px rgba(124, 58, 237, 0.30) !important;
            padding: 6px 18px !important;
          }
          button.MuiButton-containedPrimary:hover:not(:disabled) {
            background: linear-gradient(135deg, #8B5CF6 0%, #7C3AED 100%) !important;
          }
          button.MuiButton-containedPrimary:disabled {
            opacity: 0.65 !important;
            cursor: wait !important;
          }
          button.MuiButton-textPrimary,
          button.MuiButton-outlined {
            color: ${textCol} !important;
            background: ${cardBg} !important;
            border: 1px solid ${borderCol} !important;
            padding: 5px 14px !important;
          }
          ${isLight ? `
          :root {
            --primary-color: #7C3AED !important;
            --background-color: #FFFFFF !important;
            --secondary-background-color: #F8FAFC !important;
            --text-color: #0F172A !important;
          }
          body, #root, .MuiBox-root {
            background-color: transparent !important;
            color: #0F172A !important;
          }
          .MuiPaper-root {
            background: radial-gradient(circle at 50% 45%, #EDE9FE 0%, #F8FAFC 74%) !important;
            color: #1E293B !important;
            border-color: rgba(109, 40, 217, 0.35) !important;
          }
          .MuiPaper-root::after {
            color: #334155 !important;
          }
          .MuiPaper-root svg[data-testid="VideoLabelIcon"] {
            color: #6D28D9 !important;
            background: #EDE9FE !important;
            border-color: rgba(109, 40, 217, 0.35) !important;
          }
          button.MuiButton-textInherit {
            color: #0F172A !important;
            background: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            padding: 5px 14px !important;
          }
          button.MuiButton-textInherit:hover,
          button.MuiButton-textPrimary:hover,
          button.MuiButton-outlined:hover {
            background: #F5F3FF !important;
            border-color: #7C3AED !important;
            color: #5B21B6 !important;
          }
          ` : ""}
        `;
        const el = existing || doc.createElement("style");
        el.id = "agevision-webrtc-iframe-style";
        el.setAttribute("data-mode", modeTag);
        el.textContent = css;
        if (!existing) doc.head.appendChild(el);
      } catch (e) {}
    }

    function wireWebRtcIframe() {
      const iframe = pDoc.querySelector('iframe[title*="streamlit_webrtc"]');
      if (!iframe) return;
      const allowAttr = iframe.getAttribute("allow") || "";
      const hasCameraAllow = allowAttr.toLowerCase().split(";").some(p => p.trim().split(" ")[0] === "camera");
      if (!hasCameraAllow) {
        iframe.setAttribute("allow", (allowAttr ? allowAttr + "; " : "") + "camera; microphone; autoplay");
      }
      const setupIframe = () => {
        try {
          if (!iframe.contentWindow || !iframe.contentDocument) return;
          patchMediaDevices(iframe.contentWindow, true);
          injectWebRtcIframeStyles(iframe);
          iframe.contentDocument.querySelectorAll("video").forEach(v => {
            if (!v.__ageVisionFrameWired) {
              v.__ageVisionFrameWired = true;
              const onFrameReady = () => {
                if (v.videoWidth > 0 && v.readyState >= 2) {
                  camState.firstFrameArrived = true;
                  camState.streamConnecting = false;
                  clearNoFramesTimer();
                  updateIframeFrameOverlay(iframe);
                  updateStartStopButtons(iframe);
                  syncBadge();
                }
              };
              v.addEventListener("loadeddata", onFrameReady);
              v.addEventListener("playing", onFrameReady);
              v.addEventListener("resize", onFrameReady);
            }
          });
          const doc = iframe.contentDocument;
          updateIframeFrameOverlay(iframe);
          updateStartStopButtons(iframe);
          if (!doc.__ageVisionDocClickBound) {
            doc.__ageVisionDocClickBound = true;
            doc.addEventListener("click", (ev) => {
              const btn = ev.target && ev.target.closest ? ev.target.closest("button") : null;
              if (!btn) return;
              const txt = (btn.innerText || "").trim().toUpperCase();
              if (txt === "START" || txt === "SELECT DEVICE") {
                pDoc.querySelectorAll("video").forEach(stopTracksOnVideoEl);
                camState.lastError = null;
                renderErrorBanner(null);
                camState.probeInFlight = true;
                if (txt === "START") {
                  camState.userStopped = false;
                  camState.streamConnecting = true;
                  camState.firstFrameArrived = false;
                  armNoFramesTimer();
                }
                setTimeout(syncBadge, 0);
              } else if (txt === "STOP") {
                camState.userStopped = true;
                camState.streamConnecting = false;
                camState.firstFrameArrived = false;
                clearNoFramesTimer();
                setTimeout(() => {
                  stopAllTracks("webrtc-stop-btn");
                }, 150);
              }
            }, true);
          }
        } catch (e) {}
      };
      setupIframe();
      if (!iframe.__ageVisionTopLoadBound) {
        iframe.__ageVisionTopLoadBound = true;
        iframe.addEventListener("load", setupIframe);
      }
    }

    function wireDomControls() {
      wireRefreshButton();
      wireRetryButton();
      wireWebRtcIframe();
      const selectEl = pDoc.getElementById("live-camera-device-select");
      if (selectEl) wireDeviceSelectEl(selectEl);
    }

    patchMediaDevices(pWin, false);

    if (pWin.navigator && pWin.navigator.mediaDevices) {
      camState._deviceChangeHandler = () => { populateVideoDevices(); };
      pWin.navigator.mediaDevices.addEventListener("devicechange", camState._deviceChangeHandler);
      camState.deviceListenerAttached = true;
    }

    camState._pageHideHandler = () => stopAllTracks("pagehide");
    pWin.addEventListener("pagehide", camState._pageHideHandler);

    camState._pointerDownHandler = (ev) => {
      const target = ev.target;
      if (!target || !target.closest) return;
      if (target.closest('section[data-testid="stSidebar"] button')) {
        stopAllTracks("sidebar-nav-pointerdown");
        return;
      }
      const radioLabel = target.closest('[data-testid="stRadio"] label');
      if (radioLabel) {
        const inp = radioLabel.querySelector('input[type="radio"]');
        if (!inp || !inp.checked) {
          stopAllTracks("radio-tab-pointerdown");
        }
      }
    };
    pDoc.addEventListener("pointerdown", camState._pointerDownHandler, true);

    camState._keyDownHandler = (ev) => {
      if (ev.key !== "Enter" && ev.key !== " ") return;
      const target = ev.target;
      if (!target || !target.closest) return;
      if (target.closest('section[data-testid="stSidebar"] button') || target.closest('[data-testid="stRadio"]')) {
        stopAllTracks("nav-or-tab-keydown");
      }
    };
    pDoc.addEventListener("keydown", camState._keyDownHandler, true);

    camState.observer = new pWin.MutationObserver(() => {
      wireDomControls();
      if (camState.tracks.size === 0) return;
      const hasCamUI = !!(pDoc.querySelector('[data-testid="stCameraInput"]') || pDoc.querySelector('iframe[title*="streamlit_webrtc"]'));
      if (!hasCamUI) {
        stopAllTracks("dom-unmount");
      }
    });
    camState.observer.observe(pDoc.body, { childList: true, subtree: true });

    camState.applyConfig = function(cfg) {
      const nextCfg = cfg || { pageMode: "live_camera", cameraMode: "Snapshot", streamPlaying: false };
      const prevContext = camState.context;
      camState.cfg = nextCfg;
      const nextContext = nextCfg.pageMode + ":" + nextCfg.cameraMode;
      if (prevContext && prevContext !== nextContext) {
        stopAllTracks("context-change:" + prevContext + "->" + nextContext);
        clearNoFramesTimer();
        camState.lastError = null;
        camState.firstFrameArrived = false;
        camState.streamConnecting = false;
        camState.probeInFlight = false;
        camState.userStopped = false;
        clearStampedPanel();
      }
      if (nextCfg.cameraMode === "Upload") {
        clearNoFramesTimer();
        camState.firstFrameArrived = false;
        camState.streamConnecting = false;
        camState.probeInFlight = false;
        clearStampedPanel();
      }
      camState.context = nextContext;

      wireDomControls();
      setTimeout(wireDomControls, 80);

      if (nextCfg.pageMode === "live_camera" && nextCfg.cameraMode === "Live Stream") {
        setTimeout(wireWebRtcIframe, 120);
        setTimeout(wireWebRtcIframe, 450);
        const perms = pWin.navigator && pWin.navigator.permissions;
        if (perms && typeof perms.query === "function" && !camState.permStatusBound) {
          camState.permStatusBound = true;
          perms.query({ name: "camera" }).then(res => {
            res.onchange = () => {
              if (res.state === "denied") {
                camState.userStopped = true;
                clickIframeStopButton();
                stopAllTracks("permission-revoked");
                camState.lastError = mapMediaError({ name: "NotAllowedError" });
                renderErrorBanner(camState.lastError);
                syncBadge();
              } else if (res.state === "granted" && camState.lastError && camState.lastError.kind === "blocked") {
                camState.lastError = null;
                renderErrorBanner(null);
                populateVideoDevices();
                syncBadge();
              }
            };
          }).catch(() => {});
        }
        if (camState.probeDoneForContext !== nextContext) {
          camState.probeDoneForContext = nextContext;
          if (perms && typeof perms.query === "function") {
            perms.query({ name: "camera" }).then(res => {
              if (res && res.state === "denied") {
                camState.lastError = mapMediaError({ name: "NotAllowedError" });
                renderErrorBanner(camState.lastError);
                populateVideoDevices();
                syncBadge();
              } else {
                requestPermissionAndPopulate(false);
              }
            }).catch(() => requestPermissionAndPopulate(false));
          } else {
            requestPermissionAndPopulate(false);
          }
        } else {
          populateVideoDevices();
          setTimeout(populateVideoDevices, 120);
        }
      }

      if (camState.pollTimer) {
        pWin.clearInterval(camState.pollTimer);
        camState.pollTimer = null;
      }
      syncBadge();
      if (camState.lastError) renderErrorBanner(camState.lastError);
      camState.pollTimer = pWin.setInterval(() => {
        const stillOnCamPage = !!(
          pDoc.getElementById("live-camera-header-status-pill") ||
          pDoc.querySelector('[data-testid="stCameraInput"]') ||
          pDoc.querySelector('iframe[title*="streamlit_webrtc"]')
        );
        if (!stillOnCamPage) {
          pWin.clearInterval(camState.pollTimer);
          camState.pollTimer = null;
          return;
        }
        wireWebRtcIframe();
        syncBadge();
      }, 250);
    };
    pWin.__ageVisionCamApplyConfig = camState.applyConfig;
  } catch (err) {}
})();"""


def render_camera_coordinator_js(
    page_mode: str = "live_camera",
    camera_mode: str = "Snapshot",
    stream_playing: bool = False,
) -> str:
    """Client-side camera coordinator enforcing consistent 1280x720 constraints,
    permission-first device enumeration, OverconstrainedError retries, iframe allow='camera',
    explicit error banners, live track badge state, and track.stop() cleanup on switch/unmount.
    """
    cfg_json = json.dumps({
        "pageMode": page_mode,
        "cameraMode": camera_mode,
        "streamPlaying": bool(stream_playing),
    })
    top_code_json = json.dumps(_CAM_COORDINATOR_TOP_JS)
    return (
        "<script>\n"
        "(function() {\n"
        "  try {\n"
        f"    const CFG = {cfg_json};\n"
        f"    const TOP_CODE = {top_code_json};\n"
        "    const pWin = window.parent || window;\n"
        "    const pDoc = pWin.document;\n"
        "    if (!pDoc) return;\n"
        "    if (pWin.__ageVisionCamTopVer !== 7) {\n"
        "      const prev = pDoc.getElementById('agevision-cam-top-coordinator');\n"
        "      if (prev) prev.remove();\n"
        "      const s = pDoc.createElement('script');\n"
        "      s.id = 'agevision-cam-top-coordinator';\n"
        "      s.textContent = TOP_CODE;\n"
        "      (pDoc.head || pDoc.documentElement).appendChild(s);\n"
        "    }\n"
        "    if (typeof pWin.__ageVisionCamApplyConfig === 'function') {\n"
        "      pWin.__ageVisionCamApplyConfig(CFG);\n"
        "    }\n"
        "  } catch (e) {}\n"
        "})();\n"
        "</script>"
    )


def render_camera_cleanup_js() -> str:
    """Stop any open camera tracks immediately when navigating away from camera pages."""
    return """<script>
(function() {
  try {
    const pWin = window.parent || window;
    const pDoc = pWin.document;
    const camState = pWin.__ageVisionCam;
    if (camState) {
      if (camState.pollTimer) {
        pWin.clearInterval(camState.pollTimer);
        camState.pollTimer = null;
      }
      if (camState.noFramesTimer) {
        pWin.clearTimeout(camState.noFramesTimer);
        camState.noFramesTimer = null;
      }
      if (typeof camState.stopAll === "function") {
        camState.stopAll("left-camera-page");
      }
      camState.cfg = null;
      camState.context = "";
      camState.probeDoneForContext = "";
      camState.firstFrameArrived = false;
      camState.streamConnecting = false;
      camState.probeInFlight = false;
      camState.userStopped = false;
      camState.lastError = null;
    }
    if (pDoc) {
      pDoc.querySelectorAll(".results-count-badge[data-av-cam-stamped='1']").forEach(b => {
        b.className = b.getAttribute("data-av-orig-cls") || "results-count-badge";
        b.textContent = b.getAttribute("data-av-orig-txt") || "Waiting";
        b.removeAttribute("data-av-cam-stamped");
      });
      pDoc.querySelectorAll(".live-empty-results-card[data-av-cam-stamped='1']").forEach(c => {
        c.className = c.getAttribute("data-av-orig-cls") || "live-empty-results-card";
        const t = c.querySelector(".empty-results-title");
        const d = c.querySelector(".empty-results-desc");
        if (t && t.hasAttribute("data-av-orig-txt")) t.textContent = t.getAttribute("data-av-orig-txt");
        if (d && d.hasAttribute("data-av-orig-txt")) d.textContent = d.getAttribute("data-av-orig-txt");
        c.removeAttribute("data-av-cam-stamped");
      });
    }
  } catch (e) {}
})();
</script>"""


def render_url_hash_sync_js(
    target_hash: str,
    page_id: str,
    full_slug: str = "",
    is_about_page: bool = False,
    scroll_top: bool = False,
    theme_mode: str = "dark",
) -> str:
    """Synchronize location.hash, theme attribute, and Back/Forward navigation."""
    cfg_json = json.dumps({
        "targetHash": target_hash,
        "pageId": page_id,
        "fullSlug": full_slug or target_hash,
        "isAboutPage": bool(is_about_page),
        "scrollTop": bool(scroll_top),
        "themeMode": "light" if str(theme_mode).lower() == "light" else "dark",
    })
    return """<script>
(function() {
  try {
    const CFG = __CFG_JSON__;
    const pWin = window.parent || window;
    const pDoc = pWin.document;
    if (!pDoc) return;

    const ABOUT_HASHES = new Set([
      "about-how-it-works",
      "about-model",
      "about-expression-model",
      "about-dataset-training",
      "about-evaluation",
      "about-responsible-ai"
    ]);

    const HASH_TO_ROUTE = {
      "home": { pageId: "home", nav: 'section[data-testid="stSidebar"] .st-key-nav_item_home button' },
      "analyze": { pageId: "analyze", nav: 'section[data-testid="stSidebar"] .st-key-nav_item_analyze button' },
      "analyze-single": { pageId: "analyze", sub: 'section[data-testid="stSidebar"] .st-key-sub_item_single button', nav: 'section[data-testid="stSidebar"] .st-key-nav_item_analyze button' },
      "analyze-group": { pageId: "analyze", sub: 'section[data-testid="stSidebar"] .st-key-sub_item_group button', nav: 'section[data-testid="stSidebar"] .st-key-nav_item_analyze button' },
      "facial-emotion-detection": { pageId: "emotion", nav: 'section[data-testid="stSidebar"] .st-key-nav_item_emotion button' },
      "live-camera": { pageId: "camera", nav: 'section[data-testid="stSidebar"] .st-key-nav_item_camera button' },
      "history": { pageId: "history", nav: 'section[data-testid="stSidebar"] .st-key-nav_item_history button' },
      "history-analytics": { pageId: "history", nav: 'section[data-testid="stSidebar"] .st-key-nav_item_history button' },
      "history-emotion": { pageId: "history", nav: 'section[data-testid="stSidebar"] .st-key-nav_item_history button' },
      "settings": { pageId: "settings", nav: 'section[data-testid="stSidebar"] .st-key-nav_item_settings button' },
      "settings-appearance": { pageId: "settings", sub: 'section[data-testid="stSidebar"] .st-key-sub_item_appearance button', nav: 'section[data-testid="stSidebar"] .st-key-nav_item_settings button' },
      "settings-privacy": { pageId: "settings", sub: 'section[data-testid="stSidebar"] .st-key-sub_item_privacy button', nav: 'section[data-testid="stSidebar"] .st-key-nav_item_settings button' },
      "settings-model": { pageId: "settings", sub: 'section[data-testid="stSidebar"] .st-key-sub_item_model button', nav: 'section[data-testid="stSidebar"] .st-key-nav_item_settings button' }
    };
    ABOUT_HASHES.forEach(h => {
      HASH_TO_ROUTE[h] = { pageId: "about", nav: 'section[data-testid="stSidebar"] .st-key-nav_item_about button' };
    });

    pWin.__ageVisionCurrentPageId = CFG.pageId;
    pWin.__ageVisionCurrentSlug = CFG.fullSlug;

    try {
      const themeVal = CFG.themeMode === "light" ? "light" : "dark";
      pDoc.documentElement.setAttribute("data-theme", themeVal);
      if (pDoc.body) pDoc.body.setAttribute("data-theme", themeVal);
      const stApp = pDoc.querySelector(".stApp");
      if (stApp) stApp.setAttribute("data-theme", themeVal);
    } catch (e) {}

    function syncTooltipsAndA11y() {
      try {
        pDoc.querySelectorAll('[data-testid="stFileUploaderFileName"], [data-testid="stFileChipName"]').forEach(fnEl => {
          const fullName = (fnEl.getAttribute("title") || fnEl.textContent || "").trim();
          if (fullName) {
            if (fnEl.getAttribute("title") !== fullName) fnEl.setAttribute("title", fullName);
            const row = fnEl.closest('[data-testid="stFileUploaderFile"], [data-testid="stFileChip"]');
            if (row && row.getAttribute("title") !== fullName) row.setAttribute("title", fullName);
          }
        });
        pDoc.querySelectorAll('[data-testid="stFileUploaderDeleteBtn"] button, [data-testid="stFileChipDeleteBtn"] button').forEach(btn => {
          const lbl = btn.getAttribute("aria-label") || "Remove uploaded file";
          if (!btn.getAttribute("aria-label")) btn.setAttribute("aria-label", lbl);
          if (!btn.getAttribute("title")) btn.setAttribute("title", lbl);
        });
        const colBtn = pDoc.querySelector('button[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapseButton"] button');
        if (colBtn) {
          if (colBtn.getAttribute("aria-label") !== "Collapse sidebar") colBtn.setAttribute("aria-label", "Collapse sidebar");
          if (colBtn.getAttribute("title") !== "Collapse sidebar") colBtn.setAttribute("title", "Collapse sidebar");
        }
        const expBtn = pDoc.querySelector('button[data-testid="stExpandSidebarButton"], [data-testid="stExpandSidebarButton"] button, header[data-testid="stHeader"] button[data-testid="stExpandSidebarButton"]');
        if (expBtn) {
          if (expBtn.getAttribute("aria-label") !== "Expand sidebar") expBtn.setAttribute("aria-label", "Expand sidebar");
          if (expBtn.getAttribute("title") !== "Expand sidebar") expBtn.setAttribute("title", "Expand sidebar");
        }
        pDoc.querySelectorAll('[data-testid="StyledFullScreenButton"], button[title*="View fullscreen"]').forEach(fb => {
          if (!fb.getAttribute("aria-label")) fb.setAttribute("aria-label", "View image fullscreen");
        });
        const prevBtn = pDoc.querySelector('.st-key-history_page_prev button');
        if (prevBtn) prevBtn.setAttribute("aria-label", "Previous page");
        const nextBtn = pDoc.querySelector('.st-key-history_page_next button');
        if (nextBtn) nextBtn.setAttribute("aria-label", "Next page");
        const chipBtn = pDoc.querySelector('.st-key-history_page_chip button');
        if (chipBtn) chipBtn.setAttribute("aria-label", "Current page " + (chipBtn.innerText || "").trim());
      } catch (e) {}
    }
    syncTooltipsAndA11y();
    if (!pWin.__ageVisionA11yObs && pDoc.body) {
      pWin.__ageVisionA11yObs = new pWin.MutationObserver(syncTooltipsAndA11y);
      pWin.__ageVisionA11yObs.observe(pDoc.body, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ["aria-expanded"]
      });
    }

    if (CFG.scrollTop) {
      const resetScroll = () => {
        const mainEl = pDoc.querySelector('[data-testid="stMain"]') || pDoc.querySelector('.main');
        const appView = pDoc.querySelector('[data-testid="stAppViewContainer"]');
        if (mainEl) mainEl.scrollTop = 0;
        if (appView) appView.scrollTop = 0;
        pWin.scrollTo(0, 0);
      };
      resetScroll();
      pWin.requestAnimationFrame(resetScroll);
      setTimeout(resetScroll, 45);
    }

    const curHash = (pWin.location.hash || "").replace(/^#/, "");
    const desiredHash = (CFG.isAboutPage && ABOUT_HASHES.has(curHash)) ? curHash : CFG.targetHash;

    if (pWin.__ageVisionPopHash && pWin.__ageVisionPopHash === curHash) {
      pWin.__ageVisionPopHash = null;
    } else if (curHash !== desiredHash) {
      if (!curHash && !pWin.__ageVisionHasHashHistory) {
        pWin.history.replaceState({ ageVisionHash: desiredHash }, "", "#" + desiredHash);
      } else {
        pWin.history.pushState({ ageVisionHash: desiredHash }, "", "#" + desiredHash);
      }
      pWin.__ageVisionHasHashHistory = true;
    }

    function handleBrowserHashNav() {
      const h = (pWin.location.hash || "").replace(/^#/, "");
      if (!h) return;
      const route = HASH_TO_ROUTE[h];
      if (!route) return;
      if (route.pageId === pWin.__ageVisionCurrentPageId) {
        if (route.pageId === "analyze" && h !== pWin.__ageVisionCurrentSlug) {
          pWin.__ageVisionPopHash = h;
          const btn = (route.sub && pDoc.querySelector(route.sub)) || pDoc.querySelector(route.nav);
          if (btn) btn.click();
        }
        return;
      }
      pWin.__ageVisionPopHash = h;
      const btn = (route.sub && pDoc.querySelector(route.sub)) || pDoc.querySelector(route.nav);
      if (btn) btn.click();
    }

    if (pWin.__ageVisionHashSyncListener) {
      pWin.removeEventListener("popstate", pWin.__ageVisionHashSyncListener);
      pWin.removeEventListener("hashchange", pWin.__ageVisionHashSyncListener);
    }
    pWin.__ageVisionHashSyncListener = handleBrowserHashNav;
    pWin.addEventListener("popstate", handleBrowserHashNav);
    pWin.addEventListener("hashchange", handleBrowserHashNav);
  } catch (e) {}
})();
</script>""".replace("__CFG_JSON__", cfg_json)


LIVE_CAMERA_CSS = """
<style>
/* ============================================================
   LIVE CAMERA PAGE REDESIGN - HIGH FIDELITY SAAS DASHBOARD
   ============================================================ */

/* Prevent horizontal overflow across all desktop viewports */
html, body, .stApp, [data-testid="stAppViewContainer"] {
    overflow-x: hidden !important;
    max-width: 100vw !important;
}

.stApp [data-testid="stHorizontalBlock"] > div[data-testid="column"] {
    min-width: 0 !important;
    box-sizing: border-box !important;
}

/* Responsive Main Container */
.stMainBlockContainer.block-container,
[data-testid="stMainBlockContainer"],
[data-testid="stAppViewContainer"] .block-container {
    max-width: 1400px !important;
    width: 100% !important;
    box-sizing: border-box !important;
    padding-left: 36px !important;
    padding-right: 36px !important;
}

@media (max-width: 1366px) {
    .stMainBlockContainer.block-container,
    [data-testid="stMainBlockContainer"],
    [data-testid="stAppViewContainer"] .block-container {
        padding-left: 24px !important;
        padding-right: 24px !important;
    }
}

@media (max-width: 991px) {
    .stMainBlockContainer.block-container,
    [data-testid="stMainBlockContainer"],
    [data-testid="stAppViewContainer"] .block-container {
        padding-left: 16px !important;
        padding-right: 16px !important;
    }
}

/* Breadcrumb & Top Bar */
.live-camera-header-wrap {
    width: 100% !important;
    margin-bottom: 24px !important;
}

.live-camera-top-row {
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    margin-bottom: 12px !important;
    width: 100% !important;
}

/* Status Pill */
.live-camera-status-pill {
    display: inline-flex !important;
    align-items: center !important;
    gap: 8px !important;
    padding: 6px 14px !important;
    border-radius: 20px !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    transition: all 0.2s ease !important;
}

.live-camera-status-pill .status-dot {
    width: 8px !important;
    height: 8px !important;
    min-width: 8px !important;
    min-height: 8px !important;
    border-radius: 50% !important;
    display: inline-block !important;
}

.live-camera-status-pill.status-idle {
    background: rgba(148, 163, 184, 0.12) !important;
    border: 1px solid rgba(148, 163, 184, 0.30) !important;
    color: #CBD5E1 !important;
}

.live-camera-status-pill.status-ready {
    background: rgba(16, 185, 129, 0.12) !important;
    border: 1px solid rgba(16, 185, 129, 0.35) !important;
    color: #10B981 !important;
}

.live-camera-status-pill.status-init {
    background: rgba(245, 158, 11, 0.12) !important;
    border: 1px solid rgba(245, 158, 11, 0.35) !important;
    color: #F59E0B !important;
}

.live-camera-status-pill.status-error {
    background: rgba(239, 68, 68, 0.12) !important;
    border: 1px solid rgba(239, 68, 68, 0.35) !important;
    color: #EF4444 !important;
}

.live-camera-status-pill.status-processing {
    background: rgba(139, 92, 246, 0.15) !important;
    border: 1px solid rgba(139, 92, 246, 0.35) !important;
    color: #A78BFA !important;
}

/* Heading & Icon */
.camera-title-row {
    display: flex !important;
    align-items: center !important;
    gap: 14px !important;
    margin-bottom: 8px !important;
}

.camera-title-icon-badge {
    width: 44px !important;
    height: 44px !important;
    min-width: 44px !important;
    min-height: 44px !important;
    border-radius: 12px !important;
    background: rgba(124, 58, 237, 0.18) !important;
    border: 1px solid rgba(167, 139, 250, 0.30) !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    flex-shrink: 0 !important;
}

.camera-header-title {
    font-size: 32px !important;
    font-weight: 800 !important;
    color: #FFFFFF !important;
    letter-spacing: -0.02em !important;
    margin: 0 !important;
    line-height: 1.2 !important;
}

.camera-header-desc {
    font-size: 14.5px !important;
    color: #A1A1AA !important;
    line-height: 1.5 !important;
    margin: 0 0 8px 0 !important;
    max-width: 950px !important;
}

/* Full Width Security Banner */
.camera-security-banner {
    display: flex !important;
    align-items: center !important;
    gap: 10px !important;
    padding: 8px 14px !important;
    border-radius: 12px !important;
    background: #18152B !important;
    border: 1px solid rgba(139, 92, 246, 0.22) !important;
    color: #C4B5FD !important;
    font-size: 13px !important;
    line-height: 1.4 !important;
    width: 100% !important;
    margin-top: 6px !important;
    box-sizing: border-box !important;
}

.camera-security-banner .banner-info-icon {
    flex-shrink: 0 !important;
    color: #A78BFA !important;
}

/* Segmented Control for Camera Mode: Live Stream / Snapshot */
.stApp div.st-key-camera_mode_segmented,
div.st-key-camera_mode_segmented {
    width: 100% !important;
    max-width: 100% !important;
    margin-bottom: 10px !important;
}

.stApp div.st-key-camera_mode_segmented div[role="radiogroup"],
div.st-key-camera_mode_segmented div[role="radiogroup"] {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: stretch !important;
    background: #14141F !important;
    border: 1px solid #26263D !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px !important;
    width: 100% !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
}

.stApp div.st-key-camera_mode_segmented div[role="radiogroup"] > div,
div.st-key-camera_mode_segmented div[role="radiogroup"] > div,
.stApp div.st-key-camera_mode_segmented div[role="radiogroup"] > label,
div.st-key-camera_mode_segmented div[role="radiogroup"] > label {
    flex: 1 1 50% !important;
    width: 50% !important;
    min-width: 0 !important;
    display: flex !important;
    margin: 0 !important;
    padding: 0 !important;
    box-sizing: border-box !important;
}

.stApp div.st-key-camera_mode_segmented div[role="radiogroup"] label {
    flex: 1 1 100% !important;
    width: 100% !important;
    min-width: 0 !important;
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    padding: 10px 16px !important;
    border-radius: 9px !important;
    border: 1px solid transparent !important;
    box-shadow: none !important;
    cursor: pointer !important;
    margin: 0 !important;
    background: transparent !important;
    transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
    box-sizing: border-box !important;
}

/* Hide native radio circle while keeping keyboard focusability */
.stApp div.st-key-camera_mode_segmented label input,
.stApp div.st-key-camera_view_toggle label input,
.stApp div.st-key-emotion_mode_segmented label input {
    position: absolute !important;
    opacity: 0 !important;
    width: 1px !important;
    height: 1px !important;
    overflow: hidden !important;
    pointer-events: none !important;
    margin: 0 !important;
    padding: 0 !important;
}
.stApp div.st-key-camera_mode_segmented label > div > div:first-child:not([data-testid="stMarkdownContainer"]),
.stApp div.st-key-camera_mode_segmented [data-testid="stRadioOption"] > div > div:first-child:not([data-testid="stMarkdownContainer"]) {
    position: relative !important;
    width: 0 !important;
    height: 0 !important;
    overflow: hidden !important;
    margin: 0 !important;
    padding: 0 !important;
}
.stApp div.st-key-camera_mode_segmented label:has(input:focus-visible),
.stApp div.st-key-camera_view_toggle label:has(input:focus-visible),
.stApp div.st-key-emotion_mode_segmented label:has(input:focus-visible) {
    outline: 2px solid #A78BFA !important;
    outline-offset: 2px !important;
}

.stApp div.st-key-camera_mode_segmented label > div {
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    width: 100% !important;
}

/* Style label text */
.stApp div.st-key-camera_mode_segmented label [data-testid="stMarkdownContainer"] p {
    font-size: 14.5px !important;
    font-weight: 550 !important;
    color: #A9A9C6 !important;
    margin: 0 !important;
    padding: 0 !important;
    line-height: 1.2 !important;
    text-align: center !important;
    white-space: nowrap !important;
}

.stApp div.st-key-camera_mode_segmented div[role="radiogroup"] div[data-selected="true"] label,
.stApp div.st-key-camera_mode_segmented div[role="radiogroup"] label[data-selected="true"],
.stApp div.st-key-camera_mode_segmented div[role="radiogroup"] label:has(input:checked) {
    background: #25214F !important;
    border: 1px solid #6A59E6 !important;
    box-shadow: none !important;
}

.stApp div.st-key-camera_mode_segmented div[role="radiogroup"] div[data-selected="true"] label [data-testid="stMarkdownContainer"] p,
.stApp div.st-key-camera_mode_segmented div[role="radiogroup"] label[data-selected="true"] [data-testid="stMarkdownContainer"] p,
.stApp div.st-key-camera_mode_segmented div[role="radiogroup"] label:has(input:checked) [data-testid="stMarkdownContainer"] p {
    color: #FFFFFF !important;
    font-weight: 650 !important;
}

/* Card container for camera preview */
.stApp .st-key-camera_display_card,
.stApp .st-key-emo_upload_display_card,
.stApp .st-key-emo_camera_display_card,
.stApp .st-key-live_camera_display_card {
    width: 100% !important;
    background: #14141F !important;
    border: 1px solid #26263D !important;
    border-radius: 16px !important;
    padding: 12px !important;
    box-sizing: border-box !important;
    margin-bottom: 12px !important;
    display: flex !important;
    flex-direction: column !important;
}

/* View Mode Mini Segmented Control (Original / Annotated) */
.stApp div.st-key-camera_view_toggle,
div.st-key-camera_view_toggle {
    display: flex !important;
    justify-content: flex-end !important;
    margin-bottom: 6px !important;
    width: auto !important;
}

.stApp div.st-key-camera_view_toggle div[role="radiogroup"],
div.st-key-camera_view_toggle div[role="radiogroup"] {
    display: inline-flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    background: rgba(22, 19, 39, 0.90) !important;
    border: 1px solid rgba(139, 92, 246, 0.30) !important;
    border-radius: 8px !important;
    padding: 3px !important;
    gap: 2px !important;
    width: auto !important;
    box-sizing: border-box !important;
}

.stApp div.st-key-camera_view_toggle div[role="radiogroup"] > div,
div.st-key-camera_view_toggle div[role="radiogroup"] > div,
.stApp div.st-key-camera_view_toggle div[role="radiogroup"] > label,
div.st-key-camera_view_toggle div[role="radiogroup"] > label {
    display: inline-flex !important;
    margin: 0 !important;
    padding: 0 !important;
    box-sizing: border-box !important;
}

.stApp div.st-key-camera_view_toggle div[role="radiogroup"] label {
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    padding: 5px 12px !important;
    border-radius: 6px !important;
    cursor: pointer !important;
    margin: 0 !important;
    background: transparent !important;
    transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
    box-sizing: border-box !important;
}

.stApp div.st-key-camera_view_toggle label > div > div:first-child:not([data-testid="stMarkdownContainer"]),
.stApp div.st-key-camera_view_toggle [data-testid="stRadioOption"] > div > div:first-child:not([data-testid="stMarkdownContainer"]) {
    position: relative !important;
    width: 0 !important;
    height: 0 !important;
    overflow: hidden !important;
    margin: 0 !important;
    padding: 0 !important;
}

.stApp div.st-key-camera_view_toggle label > div {
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    width: 100% !important;
}

.stApp div.st-key-camera_view_toggle label [data-testid="stMarkdownContainer"] p {
    font-size: 13px !important;
    font-weight: 500 !important;
    color: #9CA3AF !important;
    margin: 0 !important;
    line-height: 1 !important;
    text-align: center !important;
    white-space: nowrap !important;
}

.stApp div.st-key-camera_view_toggle div[role="radiogroup"] div[data-selected="true"] label,
.stApp div.st-key-camera_view_toggle div[role="radiogroup"] label[data-selected="true"],
.stApp div.st-key-camera_view_toggle div[role="radiogroup"] label:has(input:checked) {
    background: #6D3BF2 !important;
}

.stApp div.st-key-camera_view_toggle div[role="radiogroup"] div[data-selected="true"] label [data-testid="stMarkdownContainer"] p,
.stApp div.st-key-camera_view_toggle div[role="radiogroup"] label[data-selected="true"] [data-testid="stMarkdownContainer"] p,
.stApp div.st-key-camera_view_toggle div[role="radiogroup"] label:has(input:checked) [data-testid="stMarkdownContainer"] p {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* Preview Image Frame */
.camera-preview-frame {
    width: 100% !important;
    max-width: 720px !important;
    aspect-ratio: 16 / 9 !important;
    height: auto !important;
    max-height: none !important;
    padding: 14px !important;
    box-sizing: border-box !important;
    border-radius: 12px !important;
    overflow: hidden !important;
    background: #0B0916 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    position: relative !important;
    margin: 0 auto !important;
}

.camera-preview-frame img {
    width: 100% !important;
    height: 100% !important;
    max-width: 100% !important;
    max-height: 100% !important;
    object-fit: contain !important;
    display: block !important;
    margin: 0 auto !important;
    border-radius: 10px !important;
}

.camera-preview-frame .preview-badge-overlay {
    position: absolute !important;
    bottom: 14px !important;
    left: 14px !important;
    background: rgba(14, 12, 26, 0.82) !important;
    backdrop-filter: blur(6px) !important;
    border: 1px solid rgba(139, 92, 246, 0.28) !important;
    color: #C4B5FD !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    padding: 5px 12px !important;
    border-radius: 8px !important;
    z-index: 5 !important;
}

/* Style Streamlit Camera Input with fixed 16:9 contain framing (Live Camera & Emotion Snapshot) */
.stApp div[data-testid="stCameraInput"] {
    width: 100% !important;
    max-width: 720px !important;
    margin: 0 auto !important;
    background: transparent !important;
    border: none !important;
}

.stApp div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamComponent"] {
    width: 100% !important;
}

.stApp div[data-testid="stCameraInput"] div[data-testid="stCameraInputWebcamStyledBox"],
.stApp div[data-testid="stCameraInput"] div[data-testid="stCameraInputContent"],
.stApp div[data-testid="stCameraInput"] div:has(> video),
.stApp div[data-testid="stCameraInput"] div:has(> img) {
    width: 100% !important;
    max-width: 720px !important;
    aspect-ratio: 16 / 9 !important;
    height: auto !important;
    max-height: none !important;
    border-radius: 12px !important;
    background: #0B0916 !important;
    border: 1px solid rgba(139, 92, 246, 0.25) !important;
    overflow: hidden !important;
    margin: 0 auto !important;
}

.stApp div[data-testid="stCameraInput"] video,
.stApp div[data-testid="stCameraInput"] img {
    border-radius: 12px !important;
    width: 100% !important;
    height: 100% !important;
    max-width: 100% !important;
    max-height: none !important;
    aspect-ratio: 16 / 9 !important;
    object-fit: contain !important;
    display: block !important;
    background: #0B0916 !important;
}

.stApp div[data-testid="stCameraInput"] button[data-testid="stCameraInputButton"] {
    background: #6D3BF2 !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    border: none !important;
    margin-top: 10px !important;
    padding: 9px 22px !important;
}

.stApp div[data-testid="stCameraInput"] button[data-testid="stCameraInputButton"]:hover:not(:disabled) {
    background: #7C3AED !important;
    box-shadow: 0 4px 12px rgba(109, 59, 242, 0.35) !important;
}

/* Camera Error & Device Controls inside Live Camera / Emotion pages */
.live-camera-error-banner {
    display: none;
    align-items: flex-start;
    justify-content: space-between;
    gap: 12px;
    background: rgba(239, 68, 68, 0.10) !important;
    border: 1px solid rgba(239, 68, 68, 0.40) !important;
    border-radius: 12px !important;
    padding: 12px 14px !important;
    margin-top: 10px !important;
    margin-bottom: 10px !important;
    color: #FECACA !important;
    font-size: 13px !important;
    line-height: 1.45 !important;
    box-sizing: border-box !important;
}

.live-camera-error-banner.is-visible {
    display: flex !important;
}

.live-camera-error-banner .error-banner-left {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    min-width: 0;
    flex: 1 1 auto;
}

.live-camera-error-banner .error-banner-title {
    font-weight: 700;
    color: #FCA5A5;
    margin-bottom: 3px;
}

.live-camera-error-banner .error-banner-body {
    color: #E2E8F0;
    font-size: 12.5px;
}

.live-camera-error-banner .error-banner-retry-btn {
    background: #6D3BF2 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 6px 12px !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    cursor: pointer !important;
    white-space: nowrap !important;
    flex-shrink: 0 !important;
}

.live-camera-error-banner .error-banner-retry-btn:hover {
    background: #7C3AED !important;
}

.device-select-header-row {
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    margin-bottom: 6px !important;
    gap: 8px !important;
}

.device-select-refresh-btn {
    background: rgba(139, 92, 246, 0.14) !important;
    border: 1px solid rgba(139, 92, 246, 0.35) !important;
    color: #DDD6FE !important;
    border-radius: 7px !important;
    padding: 3px 10px !important;
    font-size: 11.5px !important;
    font-weight: 600 !important;
    cursor: pointer !important;
}

.device-select-refresh-btn:hover {
    background: rgba(139, 92, 246, 0.25) !important;
}

/* Snapshot Action Buttons */
.snapshot-controls-row {
    display: flex !important;
    align-items: center !important;
    gap: 12px !important;
    margin-bottom: 10px !important;
    width: 100% !important;
}

.stApp div.st-key-btn_retake_snapshot,
.stApp div.st-key-btn_clear_photo {
    display: inline-block !important;
    width: 100% !important;
}

.stApp div.st-key-btn_retake_snapshot button,
.stApp div.st-key-btn_clear_photo button {
    white-space: nowrap !important;
    word-break: keep-all !important;
    height: 38px !important;
    min-height: 38px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 8px !important;
    padding: 6px 16px !important;
    border-radius: 10px !important;
    font-size: 13.5px !important;
    width: 100% !important;
    min-width: 0 !important;
    box-sizing: border-box !important;
}

/* Retake Snapshot Button */
.stApp div.st-key-btn_retake_snapshot button {
    background: #6A59E6 !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 10px !important;
    height: 38px !important;
    min-height: 38px !important;
    box-shadow: 0 2px 8px rgba(106, 89, 230, 0.30) !important;
}

.stApp div.st-key-btn_retake_snapshot button:hover {
    background: #7C6EF0 !important;
    box-shadow: 0 4px 14px rgba(106, 89, 230, 0.45) !important;
}

/* Clear Photo Button */
.stApp div.st-key-btn_clear_photo button {
    background: #1A1A2C !important;
    color: #ECECF6 !important;
    font-weight: 500 !important;
    border: 1px solid #34345A !important;
    border-radius: 10px !important;
    height: 38px !important;
    min-height: 38px !important;
}

.stApp div.st-key-btn_clear_photo button:hover {
    background: #25214F !important;
    border-color: #8B7CF6 !important;
    color: #FFFFFF !important;
}

/* Live Camera Stream Card Container */
.stApp .st-key-live-camera-stream-card {
    background: #14141F !important;
    border: 1px solid #26263D !important;
    border-radius: 16px !important;
    padding: 16px !important;
    margin-bottom: 16px !important;
    width: 100% !important;
    box-sizing: border-box !important;
}

.stApp .st-key-live-camera-stream-card iframe[title*="streamlit_webrtc"] {
    width: 100% !important;
    border-radius: 12px !important;
    border: 1px solid #26263D !important;
    background: #0B0B14 !important;
    display: block !important;
    margin: 0 auto !important;
}

/* 4-Cell Stats Strip */
.live-stats-strip {
    display: grid !important;
    grid-template-columns: repeat(4, 1fr) !important;
    gap: 8px !important;
    background: #1A1A2C !important;
    border: 1px solid #34345A !important;
    border-radius: 12px !important;
    padding: 12px 14px !important;
    margin-top: 14px !important;
    width: 100% !important;
    box-sizing: border-box !important;
}

.live-stats-strip .stat-cell {
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
}

.live-stats-strip .stat-val {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 18px !important;
    font-weight: 700 !important;
    color: #ECECF6 !important;
    line-height: 1.2 !important;
}

.live-stats-strip .stat-lbl {
    font-size: 12px !important;
    font-weight: 500 !important;
    color: #B4B4D0 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.04em !important;
    margin-top: 2px !important;
}

/* Facial Expression Settings Card */
.stApp .st-key-live_camera_expr_container,
.stApp .st-key-live_camera_expr_container_stream {
    background: #14141F !important;
    border: 1px solid #26263D !important;
    border-radius: 12px !important;
    padding: 10px 16px !important;
    margin-top: 10px !important;
    width: 100% !important;
    box-sizing: border-box !important;
}

.stApp .st-key-live_camera_expr_container [data-testid="stCheckbox"],
.stApp .st-key-live_camera_expr_container_stream [data-testid="stCheckbox"] {
    margin-bottom: 2px !important;
}

.stApp .st-key-live_camera_expr_container [data-testid="stCheckbox"] label,
.stApp .st-key-live_camera_expr_container_stream [data-testid="stCheckbox"] label {
    font-size: 14px !important;
    font-weight: 600 !important;
    color: #ECECF6 !important;
    display: inline-flex !important;
    align-items: center !important;
    gap: 8px !important;
}

.stApp .st-key-live_camera_expr_container [data-testid="stCheckbox"] input:checked + div,
.stApp .st-key-live_camera_expr_container_stream [data-testid="stCheckbox"] input:checked + div {
    background-color: #6A59E6 !important;
    border-color: #6A59E6 !important;
}

.expression-card-desc {
    font-size: 12.5px !important;
    color: #A9A9C6 !important;
    margin-top: 2px !important;
    margin-left: 28px !important;
    line-height: 1.35 !important;
}

/* Results Panel Header */
.results-panel-header {
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    margin-bottom: 12px !important;
    width: 100% !important;
}

.results-panel-title {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 20px !important;
    font-weight: 700 !important;
    color: #ECECF6 !important;
    margin: 0 !important;
    white-space: nowrap !important;
}

.results-count-badge {
    background: #1A1A2C !important;
    border: 1px solid #34345A !important;
    color: #B4A9FF !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    padding: 4px 12px !important;
    border-radius: 20px !important;
}

/* Individual Face Result Card */
.live-face-result-card {
    background: #14141F !important;
    border: 1px solid #26263D !important;
    border-radius: 16px !important;
    padding: 16px 18px !important;
    box-sizing: border-box !important;
    margin-bottom: 12px !important;
    width: 100% !important;
}

.face-card-header {
    display: flex !important;
    align-items: center !important;
    gap: 14px !important;
    margin-bottom: 14px !important;
}

.face-avatar-circle {
    width: 56px !important;
    height: 56px !important;
    min-width: 56px !important;
    min-height: 56px !important;
    border-radius: 50% !important;
    border: 2px solid #6A59E6 !important;
    background: #1A1A2C !important;
    overflow: hidden !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    flex-shrink: 0 !important;
}

.face-avatar-img {
    width: 100% !important;
    height: 100% !important;
    object-fit: cover !important;
    border-radius: 50% !important;
    display: block !important;
}

.face-card-meta {
    display: flex !important;
    flex-direction: column !important;
    gap: 6px !important;
}

.face-card-title {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 18px !important;
    font-weight: 700 !important;
    color: #ECECF6 !important;
    margin: 0 !important;
    line-height: 1.2 !important;
}

.face-card-pills {
    display: flex !important;
    align-items: center !important;
    gap: 8px !important;
    flex-wrap: wrap !important;
}

.face-pill {
    display: inline-flex !important;
    align-items: center !important;
    gap: 6px !important;
    padding: 3px 12px !important;
    border-radius: 20px !important;
    font-size: 13px !important;
    font-weight: 550 !important;
    line-height: 1.3 !important;
}

.face-pill-gender {
    background: #25214F !important;
    border: 1px solid #6A59E6 !important;
    color: #ECECF6 !important;
}

.face-pill-emotion {
    background: rgba(16, 185, 129, 0.15) !important;
    border: 1px solid rgba(16, 185, 129, 0.35) !important;
    color: #34D399 !important;
}

/* Age Section */
.face-card-age-section {
    display: flex !important;
    align-items: flex-end !important;
    justify-content: space-between !important;
    margin-bottom: 14px !important;
    width: 100% !important;
}

.age-stat-label {
    font-size: 12px !important;
    color: #A9A9C6 !important;
    margin-bottom: 4px !important;
    text-transform: none !important;
}

.age-stat-value {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 36px !important;
    font-weight: 700 !important;
    color: #ECECF6 !important;
    line-height: 1 !important;
    letter-spacing: -0.02em !important;
}

.age-stat-unit {
    font-size: 15px !important;
    font-weight: 500 !important;
    color: #A9A9C6 !important;
    margin-left: 6px !important;
}

.age-group-pill {
    background: #1A1A2C !important;
    border: 1px solid #34345A !important;
    color: #ECECF6 !important;
    padding: 5px 12px !important;
    border-radius: 10px !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    display: inline-block !important;
}

/* Gender Confidence Bar */
.face-card-gender-conf {
    margin-bottom: 12px !important;
    width: 100% !important;
}

.gender-conf-row {
    display: flex !important;
    justify-content: space-between !important;
    align-items: center !important;
    margin-bottom: 6px !important;
    font-size: 13px !important;
}

.gender-conf-label {
    color: #A9A9C6 !important;
}

.gender-conf-val {
    color: #ECECF6 !important;
    font-weight: 700 !important;
}

.gender-conf-bar-track {
    width: 100% !important;
    height: 6px !important;
    background: #1E1E32 !important;
    border-radius: 4px !important;
    overflow: hidden !important;
}

.gender-conf-bar-fill {
    height: 100% !important;
    background: linear-gradient(90deg, #6A59E6 0%, #8B7CF6 100%) !important;
    border-radius: 4px !important;
}

/* Disclaimer */
.face-card-disclaimer {
    display: flex !important;
    align-items: flex-start !important;
    gap: 8px !important;
    font-size: 12px !important;
    color: #A9A9C6 !important;
    line-height: 1.45 !important;
    margin-top: 10px !important;
    padding-top: 10px !important;
    border-top: 1px solid #26263D !important;
}

.face-card-disclaimer .disclaimer-svg {
    color: #8B7CF6 !important;
    flex-shrink: 0 !important;
    margin-top: 2px !important;
}

/* Empty State Card */
.live-empty-results-card {
    background: #14141F !important;
    border: 1px dashed #34345A !important;
    border-radius: 16px !important;
    padding: 24px 18px !important;
    text-align: center !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    box-sizing: border-box !important;
    width: 100% !important;
    min-height: 240px !important;
}

.empty-icon-circle {
    width: 56px !important;
    height: 56px !important;
    border-radius: 50% !important;
    background: rgba(106, 89, 230, 0.15) !important;
    border: 1px solid rgba(139, 124, 246, 0.30) !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    margin-bottom: 14px !important;
}

.empty-icon-circle.error-circle {
    background: rgba(239, 68, 68, 0.15) !important;
    border-color: rgba(239, 68, 68, 0.30) !important;
}

.empty-results-title {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 16px !important;
    font-weight: 650 !important;
    color: #ECECF6 !important;
    margin-bottom: 6px !important;
}

.empty-results-desc {
    font-size: 13.5px !important;
    color: #A9A9C6 !important;
    line-height: 1.5 !important;
    max-width: 320px !important;
}

.results-count-badge.badge-analysing {
    background: rgba(106, 89, 230, 0.18) !important;
    border-color: rgba(139, 124, 246, 0.45) !important;
    color: #DDD6FE !important;
}

.results-count-badge.badge-live {
    background: rgba(16, 185, 129, 0.14) !important;
    border-color: rgba(16, 185, 129, 0.40) !important;
    color: #34D399 !important;
}

.results-count-badge.badge-error {
    background: rgba(239, 68, 68, 0.15) !important;
    border-color: rgba(239, 68, 68, 0.45) !important;
    color: #FCA5A5 !important;
}

.results-count-badge.badge-waiting {
    background: #1A1A2C !important;
    border-color: #34345A !important;
    color: #A9A9C6 !important;
}

.live-empty-results-card.analysing-card {
    border: 1px solid rgba(139, 124, 246, 0.45) !important;
}

.live-empty-results-card.camera-unavailable-card {
    border: 1px solid rgba(239, 68, 68, 0.45) !important;
}

@keyframes agevision-spin {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}

.live-snapshot-spinner {
    width: 26px !important;
    height: 26px !important;
    border: 3px solid rgba(167, 139, 250, 0.25) !important;
    border-top-color: #A78BFA !important;
    border-radius: 50% !important;
    display: inline-block !important;
    animation: agevision-spin 0.8s linear infinite !important;
}

.live-snapshot-warning {
    display: flex !important;
    align-items: flex-start !important;
    gap: 8px !important;
    margin-bottom: 12px !important;
    padding: 10px 12px !important;
    border-radius: 10px !important;
    background: rgba(245, 158, 11, 0.12) !important;
    border: 1px solid rgba(245, 158, 11, 0.35) !important;
    color: #FDE68A !important;
    font-size: 12.5px !important;
    line-height: 1.45 !important;
}

/* Emotion Page Specialized Styles */
.emotion-result-card {
    background: #14141F !important;
    border: 1px solid #26263D !important;
    border-radius: 16px !important;
    padding: 24px !important;
    box-sizing: border-box !important;
    width: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 16px !important;
}

.emotion-result-header {
    display: flex !important;
    align-items: flex-start !important;
    justify-content: space-between !important;
    margin-bottom: 8px !important;
}

.emotion-result-subtitle {
    font-size: 13px !important;
    color: #A9A9C6 !important;
    margin-bottom: 4px !important;
}

.emotion-result-top-class {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 40px !important;
    font-weight: 700 !important;
    color: #B4A9FF !important;
    line-height: 1.1 !important;
    letter-spacing: -0.02em !important;
}

.emotion-conf-subtext {
    font-size: 12.5px !important;
    color: #A0A0C2 !important;
    margin-top: 4px !important;
}

.emotion-bars-container {
    display: flex !important;
    flex-direction: column !important;
    gap: 12px !important;
    margin: 8px 0 !important;
}

.emotion-bar-row {
    display: flex !important;
    align-items: center !important;
    gap: 12px !important;
    width: 100% !important;
}

.emotion-bar-label {
    width: 76px !important;
    min-width: 76px !important;
    font-size: 13.5px !important;
    font-weight: 700 !important;
    color: #ECECF6 !important;
}

.emotion-bar-row.is-top .emotion-bar-label {
    color: #B4A9FF !important;
}

.emotion-bar-track {
    flex: 1 1 auto !important;
    height: 10px !important;
    background: #1E1E32 !important;
    border-radius: 5px !important;
    overflow: hidden !important;
}

.emotion-bar-fill {
    height: 100% !important;
    border-radius: 5px !important;
    background: #3A3A5C !important;
    transition: width 0.3s ease !important;
}

.emotion-bar-row.is-top .emotion-bar-fill {
    background: linear-gradient(90deg, #6A59E6 0%, #8B7CF6 100%) !important;
}

.emotion-bar-pct {
    width: 52px !important;
    min-width: 52px !important;
    text-align: right !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    font-family: 'Space Grotesk', monospace !important;
    color: #A9A9C6 !important;
}

.emotion-bar-row.is-top .emotion-bar-pct {
    font-weight: 700 !important;
    color: #B4A9FF !important;
}

/* Segmented Control for Emotion Mode */
.stApp div.st-key-emotion_mode_segmented,
div.st-key-emotion_mode_segmented {
    width: 100% !important;
    max-width: 100% !important;
    margin-bottom: 0px !important;
}

.stApp div.st-key-emotion_mode_segmented [data-testid="stWidgetLabel"],
.stApp div.st-key-camera_mode_segmented [data-testid="stWidgetLabel"],
.stApp div.st-key-emotion_mode_segmented > label,
div.st-key-emotion_mode_segmented > label {
    display: none !important;
}

.stApp div.st-key-emotion_mode_segmented [data-testid="stRadioOption"] > div > div:first-child,
.stApp div.st-key-camera_mode_segmented [data-testid="stRadioOption"] > div > div:first-child {
    position: relative !important;
    width: 0 !important;
    height: 0 !important;
    overflow: hidden !important;
}

.stApp div.st-key-emotion_mode_segmented,
.stApp div.st-key-emotion_mode_segmented div[data-testid="stRadio"],
.stApp div.st-key-emotion_mode_segmented div[role="radiogroup"] {
    width: 100% !important;
    max-width: 100% !important;
}

.stApp div.st-key-emotion_mode_segmented div[role="radiogroup"],
div.st-key-emotion_mode_segmented div[role="radiogroup"] {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: stretch !important;
    background: #14141F !important;
    border: 1px solid #26263D !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px !important;
    width: 100% !important;
    box-sizing: border-box !important;
}

.stApp div.st-key-emotion_mode_segmented div[role="radiogroup"] > div,
div.st-key-emotion_mode_segmented div[role="radiogroup"] > div,
.stApp div.st-key-emotion_mode_segmented div[role="radiogroup"] > label,
div.st-key-emotion_mode_segmented div[role="radiogroup"] > label {
    flex: 1 1 50% !important;
    width: 50% !important;
    min-width: 0 !important;
    display: flex !important;
    margin: 0 !important;
    padding: 0 !important;
    box-sizing: border-box !important;
}

.stApp div.st-key-emotion_mode_segmented div[role="radiogroup"] label,
.stApp div.st-key-emotion_mode_segmented label[data-testid="stRadioOption"] {
    flex: 1 1 100% !important;
    width: 100% !important;
    min-width: 0 !important;
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    padding: 10px 16px !important;
    border-radius: 9px !important;
    border: 1px solid transparent !important;
    box-shadow: none !important;
    cursor: pointer !important;
    margin: 0 !important;
    background: transparent !important;
    transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
    box-sizing: border-box !important;
}

.stApp div.st-key-emotion_mode_segmented label > div > div:first-child:not([data-testid="stMarkdownContainer"]),
.stApp div.st-key-emotion_mode_segmented [data-testid="stRadioOption"] > div > div:first-child:not([data-testid="stMarkdownContainer"]) {
    position: relative !important;
    width: 0 !important;
    height: 0 !important;
    overflow: hidden !important;
    margin: 0 !important;
    padding: 0 !important;
}

.stApp div.st-key-emotion_mode_segmented label > div {
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    width: 100% !important;
}

.stApp div.st-key-emotion_mode_segmented label [data-testid="stMarkdownContainer"] p {
    font-size: 14.5px !important;
    font-weight: 550 !important;
    color: #A9A9C6 !important;
    margin: 0 !important;
    line-height: 1.2 !important;
    text-align: center !important;
    white-space: nowrap !important;
}

.stApp div.st-key-emotion_mode_segmented div[data-selected="true"] label,
.stApp div.st-key-emotion_mode_segmented label[data-selected="true"],
.stApp div.st-key-emotion_mode_segmented label:has(input:checked) {
    background: #25214F !important;
    border: 1px solid #6A59E6 !important;
    box-shadow: none !important;
}

.stApp div.st-key-emotion_mode_segmented div[data-selected="true"] label [data-testid="stMarkdownContainer"] p,
.stApp div.st-key-emotion_mode_segmented label[data-selected="true"] [data-testid="stMarkdownContainer"] p,
.stApp div.st-key-emotion_mode_segmented label:has(input:checked) [data-testid="stMarkdownContainer"] p {
    color: #FFFFFF !important;
    font-weight: 650 !important;
}

.stApp div.st-key-emotion_mode_segmented div[data-selected="false"] label [data-testid="stMarkdownContainer"] p,
.stApp div.st-key-emotion_mode_segmented label:not(:has(input:checked)) [data-testid="stMarkdownContainer"] p {
    color: #A9A9C6 !important;
    font-weight: 550 !important;
}

/* Top-aligned natural-height columns + sticky Result panel for Facial Emotion Detection */
.stApp [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) {
    align-items: flex-start !important;
}

.stApp [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) > [data-testid="stColumn"] {
    display: flex !important;
    flex-direction: column !important;
    align-self: flex-start !important;
    height: auto !important;
    min-width: 0 !important;
}

.stApp [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) > [data-testid="stColumn"]:last-child {
    position: sticky !important;
    top: 16px !important;
    z-index: 5 !important;
}

.stApp [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {
    gap: 16px !important;
    display: flex !important;
    flex-direction: column !important;
    height: auto !important;
    min-height: 0 !important;
}

.stApp [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) [data-testid="stMarkdownContainer"] {
    margin-bottom: 0 !important;
}

.stApp [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) [data-testid="stElementContainer"]:has(iframe[height="0"]),
.stApp [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) [data-testid="stElementContainer"]:has(> iframe[data-testid="stIFrame"]:not([title*="webrtc"]):not([title*="streamlit_webrtc"])) {
    position: absolute !important;
    width: 0 !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
    pointer-events: none !important;
}

.stApp [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) .av-state-strip {
    margin: 0 !important;
}

.stApp [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) .st-key-emo_upload_display_card,
.stApp [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) .st-key-emo_camera_display_card {
    height: auto !important;
    min-height: 0 !important;
    margin-bottom: 0 !important;
    display: flex !important;
    flex-direction: column !important;
}

.stApp [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) .results-panel-header {
    min-height: 48.6px !important;
    margin-bottom: 0 !important;
}

.stApp [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) .results-panel-title {
    margin: 0 !important;
    padding: 0 !important;
    line-height: 1.2 !important;
}

.stApp [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) .av-processing-lock {
    display: flex !important;
    flex-direction: column !important;
    gap: 16px !important;
    height: auto !important;
}

.stApp [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) .live-empty-results-card,
.stApp [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) .emotion-result-card,
.stApp [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) .av-skel-card {
    height: auto !important;
}

/* Responsive Dashboard Layout (stack <= 900px) */
@media (max-width: 900px) {
    div[data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
    }
    .stApp [data-testid="stHorizontalBlock"]:has(.st-key-emotion_mode_segmented) > [data-testid="stColumn"]:last-child {
        position: static !important;
        top: auto !important;
    }
}

/* ============================================================
   LIGHT THEME OVERRIDES FOR LIVE CAMERA & EMOTION PAGES
   ============================================================ */
.stApp[data-theme="light"] .camera-header-title,
[data-theme="light"] .camera-header-title,
.stApp[data-theme="light"] .results-panel-title,
[data-theme="light"] .results-panel-title,
.stApp[data-theme="light"] .face-card-title,
[data-theme="light"] .face-card-title,
.stApp[data-theme="light"] .age-stat-value,
[data-theme="light"] .age-stat-value,
.stApp[data-theme="light"] .empty-results-title,
[data-theme="light"] .empty-results-title,
.stApp[data-theme="light"] .live-stats-strip .stat-val,
[data-theme="light"] .live-stats-strip .stat-val,
.stApp[data-theme="light"] .gender-conf-val,
[data-theme="light"] .gender-conf-val,
.stApp[data-theme="light"] .emotion-top-value,
[data-theme="light"] .emotion-top-value {
    color: #0F172A !important;
}

.stApp[data-theme="light"] .camera-header-desc,
[data-theme="light"] .camera-header-desc,
.stApp[data-theme="light"] .empty-results-desc,
[data-theme="light"] .empty-results-desc,
.stApp[data-theme="light"] .live-stats-strip .stat-lbl,
[data-theme="light"] .live-stats-strip .stat-lbl,
.stApp[data-theme="light"] .age-stat-label,
[data-theme="light"] .age-stat-label,
.stApp[data-theme="light"] .age-stat-unit,
[data-theme="light"] .age-stat-unit,
.stApp[data-theme="light"] .gender-conf-label,
[data-theme="light"] .gender-conf-label,
.stApp[data-theme="light"] .expression-card-desc,
[data-theme="light"] .expression-card-desc,
.stApp[data-theme="light"] .device-select-help,
[data-theme="light"] .device-select-help,
.stApp[data-theme="light"] .emotion-result-subtitle,
[data-theme="light"] .emotion-result-subtitle,
.stApp[data-theme="light"] .emotion-conf-subtext,
[data-theme="light"] .emotion-conf-subtext,
.stApp[data-theme="light"] .face-card-disclaimer,
[data-theme="light"] .face-card-disclaimer {
    color: var(--text-secondary, #4B4A63) !important;
}

.stApp[data-theme="light"] .emotion-conf-subtext,
[data-theme="light"] .emotion-conf-subtext,
.stApp[data-theme="light"] .face-card-disclaimer,
[data-theme="light"] .face-card-disclaimer {
    color: #6B6A85 !important;
    border-top-color: #E7E5F4 !important;
}

.stApp[data-theme="light"] .face-card-disclaimer svg,
[data-theme="light"] .face-card-disclaimer svg,
.stApp[data-theme="light"] .face-card-disclaimer .disclaimer-svg,
[data-theme="light"] .face-card-disclaimer .disclaimer-svg {
    color: #6B6A85 !important;
    stroke: #6B6A85 !important;
}

.stApp[data-theme="light"] .camera-title-icon-badge,
[data-theme="light"] .camera-title-icon-badge {
    background: #EDE9FE !important;
    border-color: #C4B5FD !important;
    color: var(--accent-text, #6D28D9) !important;
}

.stApp[data-theme="light"] .camera-title-icon-badge svg,
[data-theme="light"] .camera-title-icon-badge svg {
    color: var(--accent-text, #6D28D9) !important;
    stroke: var(--accent-text, #6D28D9) !important;
}

.stApp[data-theme="light"] .camera-preview-frame,
[data-theme="light"] .camera-preview-frame {
    background: #F5F3FF !important;
}

.stApp[data-theme="light"] .camera-security-banner,
[data-theme="light"] .camera-security-banner {
    background: #F5F3FF !important;
    border-color: rgba(124, 58, 237, 0.28) !important;
    color: #3B0764 !important;
}

.stApp[data-theme="light"] .camera-security-banner svg,
[data-theme="light"] .camera-security-banner .banner-info-icon {
    color: var(--accent-text, #6D28D9) !important;
    stroke: var(--accent-text, #6D28D9) !important;
}

.stApp[data-theme="light"] .emotion-result-top-class,
[data-theme="light"] .emotion-result-top-class {
    color: var(--accent-text, #6D28D9) !important;
}

.stApp[data-theme="light"] .emotion-bar-label,
.stApp[data-theme="light"] .emotion-bar-row.is-top .emotion-bar-label,
[data-theme="light"] .emotion-bar-label,
[data-theme="light"] .emotion-bar-row.is-top .emotion-bar-label {
    color: var(--text-primary, #1A1633) !important;
}

.stApp[data-theme="light"] .emotion-bar-pct,
[data-theme="light"] .emotion-bar-pct,
.stApp[data-theme="light"] .emotion-bar-row.is-top .emotion-bar-pct,
[data-theme="light"] .emotion-bar-row.is-top .emotion-bar-pct {
    color: var(--text-secondary, #4B4A63) !important;
}

.stApp[data-theme="light"] .emotion-bar-fill,
[data-theme="light"] .emotion-bar-fill {
    background: #A9A5C7 !important;
}

.stApp[data-theme="light"] .emotion-bar-row.is-top .emotion-bar-fill,
[data-theme="light"] .emotion-bar-row.is-top .emotion-bar-fill {
    background: linear-gradient(90deg, #6D28D9 0%, #8B5CF6 100%) !important;
}

.stApp[data-theme="light"] .st-key-camera_display_card,
.stApp[data-theme="light"] .st-key-emo_upload_display_card,
.stApp[data-theme="light"] .st-key-emo_camera_display_card,
.stApp[data-theme="light"] .st-key-live_camera_display_card,
.stApp[data-theme="light"] .st-key-live-camera-stream-card,
.stApp[data-theme="light"] .st-key-live_camera_expr_container,
.stApp[data-theme="light"] .st-key-live_camera_expr_container_stream,
.stApp[data-theme="light"] .live-face-result-card,
.stApp[data-theme="light"] .live-empty-results-card,
.stApp[data-theme="light"] .emotion-result-card,
.stApp[data-theme="light"] .device-select-container {
    background: #FFFFFF !important;
    border-color: #CBD5E1 !important;
    color: #0F172A !important;
}

.stApp[data-theme="light"] .live-stats-strip {
    background: #F8FAFC !important;
    border-color: #CBD5E1 !important;
}

.stApp[data-theme="light"] div.st-key-camera_mode_segmented div[role="radiogroup"],
.stApp[data-theme="light"] div.st-key-emotion_mode_segmented div[role="radiogroup"] {
    background: #F1F5F9 !important;
    border-color: #CBD5E1 !important;
}

.stApp[data-theme="light"] div.st-key-camera_mode_segmented label [data-testid="stMarkdownContainer"] p,
.stApp[data-theme="light"] div.st-key-emotion_mode_segmented label [data-testid="stMarkdownContainer"] p {
    color: var(--text-secondary, #4B4A63) !important;
}

.stApp[data-theme="light"] div.st-key-camera_mode_segmented div[data-selected="true"] label,
.stApp[data-theme="light"] div.st-key-camera_mode_segmented label[data-selected="true"],
.stApp[data-theme="light"] div.st-key-camera_mode_segmented label:has(input:checked),
.stApp[data-theme="light"] div.st-key-emotion_mode_segmented div[data-selected="true"] label,
.stApp[data-theme="light"] div.st-key-emotion_mode_segmented label[data-selected="true"],
.stApp[data-theme="light"] div.st-key-emotion_mode_segmented label:has(input:checked) {
    background: #EDE9FE !important;
    border-color: #A78BFA !important;
    box-shadow: none !important;
}

.stApp[data-theme="light"] div.st-key-camera_mode_segmented div[data-selected="true"] label [data-testid="stMarkdownContainer"] p,
.stApp[data-theme="light"] div.st-key-camera_mode_segmented label[data-selected="true"] [data-testid="stMarkdownContainer"] p,
.stApp[data-theme="light"] div.st-key-camera_mode_segmented label:has(input:checked) [data-testid="stMarkdownContainer"] p,
.stApp[data-theme="light"] div.st-key-emotion_mode_segmented div[data-selected="true"] label [data-testid="stMarkdownContainer"] p,
.stApp[data-theme="light"] div.st-key-emotion_mode_segmented label[data-selected="true"] [data-testid="stMarkdownContainer"] p,
.stApp[data-theme="light"] div.st-key-emotion_mode_segmented label:has(input:checked) [data-testid="stMarkdownContainer"] p {
    color: var(--text-primary, #1A1633) !important;
}

.stApp[data-theme="light"] .results-count-badge,
.stApp[data-theme="light"] .age-group-pill,
.stApp[data-theme="light"] .face-pill-gender {
    background: #F5F3FF !important;
    border-color: rgba(124, 58, 237, 0.30) !important;
    color: #5B21B6 !important;
}

.stApp[data-theme="light"] .results-count-badge.badge-waiting {
    background: #F1F5F9 !important;
    border-color: #CBD5E1 !important;
    color: var(--text-secondary, #4B4A63) !important;
}

.stApp[data-theme="light"] .face-pill-emotion {
    background: #ECFDF5 !important;
    border-color: #6EE7B7 !important;
    color: #047857 !important;
}

.stApp[data-theme="light"] .live-camera-status-pill.status-idle {
    background: #F1F5F9 !important;
    border-color: #CBD5E1 !important;
    color: var(--text-secondary, #4B4A63) !important;
}

.stApp[data-theme="light"] .live-camera-status-pill.status-ready {
    background: #ECFDF5 !important;
    border-color: #6EE7B7 !important;
    color: #047857 !important;
}

.stApp[data-theme="light"] .live-camera-status-pill.status-init {
    background: #FFFBEB !important;
    border-color: #FCD34D !important;
    color: #B45309 !important;
}

.stApp[data-theme="light"] .live-camera-status-pill.status-error {
    background: #FEF2F2 !important;
    border-color: #FCA5A5 !important;
    color: #B91C1C !important;
}

.stApp[data-theme="light"] .live-camera-status-pill.status-processing {
    background: #EDE9FE !important;
    border-color: #C4B5FD !important;
    color: #6D28D9 !important;
}

.stApp[data-theme="light"] div.st-key-btn_clear_photo button {
    background: #FFFFFF !important;
    border-color: #CBD5E1 !important;
    color: var(--text-primary, #1A1633) !important;
}

.stApp[data-theme="light"] div.st-key-btn_clear_photo button:hover {
    background: #EDE9FE !important;
    border-color: #7C3AED !important;
    color: #5B21B6 !important;
}

.stApp[data-theme="light"] .device-select-dropdown,
.stApp[data-theme="light"] .device-select-refresh-btn {
    background: #F8FAFC !important;
    border-color: #CBD5E1 !important;
    color: #0F172A !important;
}

.stApp[data-theme="light"] .st-key-live_camera_expr_container [data-testid="stCheckbox"] label,
.stApp[data-theme="light"] .st-key-live_camera_expr_container_stream [data-testid="stCheckbox"] label {
    color: #0F172A !important;
}

.stApp[data-theme="light"] .empty-icon-circle {
    background: #F5F3FF !important;
    border-color: rgba(124, 58, 237, 0.25) !important;
}

.stApp[data-theme="light"] .gender-conf-bar-track,
.stApp[data-theme="light"] .emotion-bar-track {
    background: #E7E5F4 !important;
}

/* Skeleton Placeholder Cards (A2/A3) */
@keyframes av-shimmer {
    0% { background-position: 200% 0; }
    100% { background-position: -200% 0; }
}
.av-skel-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr));
    gap: 14px;
    width: 100%;
    margin-top: 10px;
}
.av-skel-card {
    background: #14141F;
    border: 1px solid #26263D;
    border-radius: 16px;
    padding: 18px;
    box-sizing: border-box;
    width: 100%;
}
.av-skel {
    border-radius: 8px;
    background: linear-gradient(90deg, #1E1E32 25%, #2D2D4C 50%, #1E1E32 75%);
    background-size: 200% 100%;
    animation: av-shimmer 1.4s ease-in-out infinite;
}
.av-skel-top { display: flex; flex-direction: column; gap: 10px; margin-bottom: 18px; }
.av-skel-pill { width: 130px; height: 14px; }
.av-skel-hero { width: 180px; height: 36px; border-radius: 10px; }
.av-skel-bars { display: flex; flex-direction: column; gap: 12px; }
.av-skel-bar-row { display: flex; align-items: center; gap: 12px; }
.av-skel-label { width: 72px; height: 12px; flex-shrink: 0; }
.av-skel-track { flex: 1 1 auto; height: 10px; }
.av-skel-pct { width: 42px; height: 12px; flex-shrink: 0; }
.av-skel-caption { margin-top: 14px; font-size: 12.5px; color: #A9A9C6; }
.av-skel-row { display: flex; align-items: center; gap: 14px; }
.av-skel-thumb { width: 76px; height: 76px; border-radius: 10px; flex-shrink: 0; }
.av-skel-avatar { width: 56px; height: 56px; border-radius: 50%; flex-shrink: 0; }
.av-skel-media { width: 100%; height: 220px; border-radius: 12px; margin-top: 14px; }
.av-skel-lines { flex: 1 1 auto; display: flex; flex-direction: column; gap: 10px; }
.av-skel-line-lg { width: 85%; height: 16px; }
.av-skel-line-md { width: 65%; height: 13px; }
.av-skel-line-sm { width: 45%; height: 12px; }
.stApp[data-theme="light"] .av-skel-card,
[data-theme="light"] .av-skel-card {
    background: #FFFFFF;
    border-color: #CBD5E1;
}
.stApp[data-theme="light"] .av-skel,
[data-theme="light"] .av-skel {
    background: linear-gradient(90deg, #E2E8F0 25%, #F1F5F9 50%, #E2E8F0 75%);
    background-size: 200% 100%;
}
.stApp[data-theme="light"] .av-skel-caption,
[data-theme="light"] .av-skel-caption {
    color: #475569;
}
</style>
"""
