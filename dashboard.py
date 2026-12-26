import atexit
import csv
from html import escape
import io
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading

import cv2
import qrcode
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / 'src'
for _path in (str(PROJECT_ROOT), str(SRC_DIR)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

from config import CLASS_PRESETS, ENVIRONMENT_PROFILES, RISK_PRESETS, load_config  # noqa: E402
from dashboard_runtime import DashboardRuntime  # noqa: E402
from logging_config import configure_logging  # noqa: E402
from model_cache import default_model_cache  # noqa: E402
from spatial import SpatialConfig  # noqa: E402


_APP_CONFIG = load_config()
configure_logging(_APP_CONFIG.logging)

_ACTIVE_RUNTIME_LOCK = threading.Lock()
_ACTIVE_RUNTIME_REF = None


def _cleanup_active_runtime():
    with _ACTIVE_RUNTIME_LOCK:
        rt = _ACTIVE_RUNTIME_REF
    if rt is not None:
        try:
            rt.stop(timeout=2.0)
        except Exception:
            pass


if not globals().get('_ACCESSLENS_ATEXIT_REGISTERED'):
    atexit.register(_cleanup_active_runtime)
    _ACCESSLENS_ATEXIT_REGISTERED = True


st.set_page_config(
    page_title='AccessLens · Spatial Perception Studio',
    page_icon='◉',
    layout='wide',
    initial_sidebar_state='expanded',
)


def _inject_theme(high_contrast: bool):
    if high_contrast:
        theme_vars = """
            --al-bg: #000000;
            --al-surface: #0a0a0a;
            --al-surface-2: #141414;
            --al-border: rgba(255, 255, 255, 0.35);
            --al-accent: #00f5d4;
            --al-text: #ffffff;
            --al-muted: #d1d5db;
            --al-ok: #4ade80;
            --al-warn: #fde047;
            --al-danger: #ff5c5c;
        """
    else:
        theme_vars = """
            --al-bg: #0b0f12;
            --al-surface: #12181d;
            --al-surface-2: #172026;
            --al-border: rgba(255, 255, 255, 0.08);
            --al-accent: #4fd1c5;
            --al-text: #eef3f6;
            --al-muted: #8b9aa5;
            --al-ok: #34d399;
            --al-warn: #fbbf24;
            --al-danger: #f87171;
        """

    st.markdown(
        f"""
        <style>
        :root {{
            {theme_vars}
        }}

        #MainMenu, footer, [data-testid="stDecoration"] {{ display: none; }}

        header[data-testid="stHeader"] {{
            background: transparent !important;
            height: 2.4rem !important;
        }}

        .stApp {{
            background: radial-gradient(1200px 600px at 15% -10%, rgba(79, 209, 197, 0.07), transparent 60%), var(--al-bg);
            color: var(--al-text);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }}

        .block-container {{
            padding-top: 2.75rem !important;
            padding-bottom: 1.35rem !important;
            max-width: 1480px;
        }}

        [data-testid="stSidebar"] {{
            background: #0e1418;
            border-right: 1px solid var(--al-border);
        }}

        [data-testid="stSidebar"] .block-container {{
            padding-top: 1.15rem !important;
        }}

        h1, h2, h3, h4 {{
            color: var(--al-text);
            letter-spacing: -0.025em;
            font-weight: 600;
        }}

        .al-topbar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding-bottom: 0.85rem;
            margin-bottom: 0.95rem;
            border-bottom: 1px solid var(--al-border);
            flex-wrap: wrap;
        }}

        .al-brand {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }}

        .al-logo {{
            width: 32px;
            height: 32px;
            border-radius: 9px;
            background: linear-gradient(135deg, rgba(79, 209, 197, 0.25), rgba(79, 209, 197, 0.06));
            border: 1px solid rgba(79, 209, 197, 0.35);
            display: grid;
            place-items: center;
            color: var(--al-accent);
            font-size: 1rem;
        }}

        .al-title {{
            font-size: 1.25rem;
            font-weight: 650;
            color: var(--al-text);
            letter-spacing: -0.02em;
            line-height: 1.1;
        }}

        .al-subtitle {{
            font-size: 0.78rem;
            color: var(--al-muted);
            margin-top: 2px;
        }}

        .al-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.25rem 0.68rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 550;
            letter-spacing: 0.03em;
            background: var(--al-surface);
            border: 1px solid var(--al-border);
            color: var(--al-muted);
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
        }}

        .al-pill-accent {{
            color: var(--al-accent);
            border-color: rgba(79, 209, 197, 0.35);
            background: rgba(79, 209, 197, 0.08);
        }}

        .al-pill-danger {{
            color: var(--al-danger);
            border-color: rgba(248, 113, 113, 0.4);
            background: rgba(248, 113, 113, 0.12);
        }}

        .al-pill-warn {{
            color: var(--al-warn);
            border-color: rgba(251, 191, 36, 0.35);
            background: rgba(251, 191, 36, 0.08);
        }}

        .al-pill-rec {{
            color: #ff6b6b;
            border-color: rgba(255, 107, 107, 0.5);
            background: rgba(255, 107, 107, 0.14);
        }}

        .al-card {{
            background: var(--al-surface);
            border: 1px solid var(--al-border);
            border-radius: 14px;
            padding: 0.9rem 1.0rem;
            margin-bottom: 0.72rem;
        }}

        .al-hero-label {{
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--al-muted);
            margin-bottom: 0.28rem;
        }}

        .al-hero-value {{
            font-size: 1.32rem;
            font-weight: 650;
            letter-spacing: -0.02em;
            color: var(--al-text);
        }}

        .al-hero-desc {{
            font-size: 0.8rem;
            color: var(--al-muted);
            margin-top: 0.28rem;
            line-height: 1.4;
        }}

        .al-kpi-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.55rem;
            margin-bottom: 0.72rem;
        }}

        .al-kpi {{
            background: var(--al-surface);
            border: 1px solid var(--al-border);
            border-radius: 12px;
            padding: 0.68rem 0.78rem;
        }}

        .al-kpi-label {{
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--al-muted);
        }}

        .al-kpi-val {{
            font-size: 1.05rem;
            font-weight: 600;
            color: var(--al-text);
            margin-top: 0.18rem;
            font-variant-numeric: tabular-nums;
        }}

        .al-bar-row {{
            display: grid;
            grid-template-columns: 56px 1fr 40px;
            align-items: center;
            gap: 0.65rem;
            margin: 0.4rem 0;
            font-size: 0.8rem;
        }}

        .al-bar-track {{
            height: 6px;
            background: rgba(255, 255, 255, 0.06);
            border-radius: 999px;
            overflow: hidden;
        }}

        .al-bar-fill {{
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #38b2ac, #4fd1c5);
        }}

        .al-event-item {{
            padding: 0.52rem 0.68rem;
            border-radius: 10px;
            background: var(--al-surface-2);
            border: 1px solid var(--al-border);
            margin-bottom: 0.42rem;
            font-size: 0.8rem;
        }}

        .al-event-top {{
            display: flex;
            justify-content: space-between;
            color: var(--al-text);
            font-weight: 550;
        }}

        .al-event-sub {{
            color: var(--al-muted);
            font-size: 0.74rem;
            margin-top: 0.16rem;
        }}

        .al-empty {{
            min-height: 430px;
            display: grid;
            place-items: center;
            text-align: center;
            background: var(--al-surface);
            border: 1px dashed rgba(255, 255, 255, 0.14);
            border-radius: 14px;
            color: var(--al-muted);
            padding: 2rem;
        }}

        div.stButton > button[kind="primary"] {{
            background: var(--al-accent);
            border-color: var(--al-accent);
            color: #071416;
            font-weight: 650;
            border-radius: 10px;
        }}

        div.stButton > button {{
            border-radius: 10px;
        }}

        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.4rem;
            border-bottom: 1px solid var(--al-border);
        }}

        .stTabs [data-baseweb="tab"] {{
            padding: 0.35rem 0.72rem;
            font-size: 0.82rem;
            color: var(--al-muted);
        }}

        .stTabs [aria-selected="true"] {{
            color: var(--al-accent) !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_state():
    finetuned_exists = (PROJECT_ROOT / 'models' / 'accesslens_homeobjects_best.pt').is_file()
    default_model_profile = (
        'Fine-Tuned Indoor Obstacles (YOLO11s · HomeObjects-3K)'
        if finetuned_exists else 'General COCO (yolov8n.pt)'
    )
    default_imgsz = 640 if finetuned_exists else _APP_CONFIG.pipeline.imgsz
    valid_sizes = (320, 384, 416, 512, 640)
    if default_imgsz not in valid_sizes:
        default_imgsz = min(valid_sizes, key=lambda v: abs(v - int(default_imgsz)))
    defaults = {
        'accesslens_runtime': None,
        'env_profile': 'Custom',
        'model_profile': default_model_profile,
        'custom_weights': _APP_CONFIG.pipeline.yolo_weights,
        'inference_size': default_imgsz,
        'depth_engine_label': 'MiDaS Small v2.1 (Relative · Fastest)',
        'depth_every': _APP_CONFIG.pipeline.skip_depth,
        'audio_enabled': _APP_CONFIG.audio.enabled,
        'audio_volume': _APP_CONFIG.audio.volume,
        'audio_rate': _APP_CONFIG.audio.rate,
        'audio_style': 'Natural Guide (Concise)',
        'audio_cooldowns': None,
        'overlay_mode': _APP_CONFIG.pipeline.overlay_mode.title(),
        'detection_conf': _APP_CONFIG.pipeline.conf,
        'risk_preset': 'Balanced',
        'class_preset': 'All Obstacles',
        'velocity_boost': _APP_CONFIG.spatial.enable_velocity_boost,
        'semantic_weights': _APP_CONFIG.spatial.enable_semantic_weights,
        'floor_seg': True,
        'binaural_cues': True,
        'high_contrast': False,
        'mobile_enabled': _APP_CONFIG.server.mobile_enabled,
        'auto_record': _APP_CONFIG.recording.auto_record,
        'last_dashboard_error': None,
        'last_snapshot_bytes': None,
        'last_snapshot_path': None,
        'find_object_query': '',
        'last_action_message': None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _apply_environment_profile():
    profile_name = st.session_state.get('env_profile')
    if profile_name not in ENVIRONMENT_PROFILES:
        return
    prof = ENVIRONMENT_PROFILES[profile_name]
    finetuned_path = PROJECT_ROOT / 'models' / 'accesslens_homeobjects_best.pt'
    weights = str(prof.get('yolo_weights', 'yolov8n.pt'))
    if 'accesslens_homeobjects_best.pt' in weights:
        if finetuned_path.is_file():
            st.session_state['model_profile'] = 'Fine-Tuned Indoor Obstacles (YOLO11s · HomeObjects-3K)'
        else:
            fallback = str(prof.get('fallback_weights', 'yolov8n.pt'))
            st.session_state['model_profile'] = (
                'General COCO (yolov8n.pt)' if fallback == 'yolov8n.pt' else 'Custom weights path'
            )
            st.session_state['custom_weights'] = fallback
    elif weights == 'yolov8n.pt':
        st.session_state['model_profile'] = 'General COCO (yolov8n.pt)'
    else:
        st.session_state['model_profile'] = 'Custom weights path'
        st.session_state['custom_weights'] = weights

    valid_sizes = (320, 384, 416, 512, 640)
    target_imgsz = int(prof.get('imgsz', 320))
    st.session_state['inference_size'] = (
        target_imgsz if target_imgsz in valid_sizes
        else min(valid_sizes, key=lambda v: abs(v - target_imgsz))
    )
    st.session_state['detection_conf'] = float(prof.get('conf', 0.25))
    depth_backend = str(prof.get('depth_backend', 'midas_small')).lower()
    st.session_state['depth_engine_label'] = (
        'Depth Anything V2 Metric-Indoor (Metres)'
        if 'depth_anything' in depth_backend else 'MiDaS Small v2.1 (Relative · Fastest)'
    )
    st.session_state['depth_every'] = int(prof.get('skip_depth', 3))
    if prof.get('risk_preset') in RISK_PRESETS:
        st.session_state['risk_preset'] = prof['risk_preset']
    if prof.get('class_preset') in CLASS_PRESETS:
        st.session_state['class_preset'] = prof['class_preset']
    st.session_state['velocity_boost'] = bool(prof.get('velocity_boost', True))
    st.session_state['semantic_weights'] = bool(prof.get('semantic_weights', True))
    st.session_state['audio_cooldowns'] = dict(prof.get('audio_cooldowns') or {})


def _inject_keyboard_shortcuts(mjpeg_port: int, is_paused: bool, is_muted: bool):
    cfg_json = json.dumps({
        'port': int(mjpeg_port),
        'paused': bool(is_paused),
        'muted': bool(is_muted),
    })
    components.html(
        f"""
        <script>
        (function() {{
            const parentWin = window.parent;
            if (!parentWin || !parentWin.document) return;
            parentWin._accesslensKeyCfg = {cfg_json};
            if (parentWin._accesslensKeysBound) return;
            parentWin._accesslensKeysBound = true;

            parentWin.document.addEventListener('keydown', function(e) {{
                const cfg = parentWin._accesslensKeyCfg;
                if (!cfg || !cfg.port) return;
                if (e.ctrlKey || e.metaKey || e.altKey) return;
                const target = e.target || parentWin.document.activeElement;
                const tag = target && target.tagName ? target.tagName.toUpperCase() : '';
                if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (target && target.isContentEditable)) {{
                    return;
                }}

                let action = null;
                const key = (e.key || '').toLowerCase();
                if (e.code === 'Space') {{
                    e.preventDefault();
                    cfg.paused = !cfg.paused;
                    action = cfg.paused ? 'pause' : 'resume';
                }} else if (key === 'm') {{
                    cfg.muted = !cfg.muted;
                    action = cfg.muted ? 'mute' : 'unmute';
                }} else if (key === 'd') {{
                    action = 'describe_scene';
                }} else if (key === 'r') {{
                    action = 'repeat_last';
                }} else if (key === 't') {{
                    action = 'read_text';
                }}
                if (!action) return;

                const host = parentWin.location.hostname || 'localhost';
                fetch('http://' + host + ':' + cfg.port + '/api/control', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{ action: action }}),
                }}).catch(function() {{}});
            }});
        }})();
        </script>
        """,
        height=0,
    )


def _get_lan_ip() -> str:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(0.2)
        sock.connect(('8.8.8.8', 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except Exception:
        return '127.0.0.1'


def _make_qr_png(url: str) -> bytes:
    qr = qrcode.QRCode(version=2, box_size=6, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color='#0f172a', back_color='white')
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


def _make_uploaded_video(uploaded):
    suffix = Path(uploaded.name).suffix.lower() or '.mp4'
    with tempfile.NamedTemporaryFile(
        prefix='accesslens-dashboard-',
        suffix=suffix,
        delete=False,
    ) as temporary:
        temporary.write(uploaded.getvalue())
        return temporary.name


def _encode_preview_jpeg(frame, frame_count):
    cached = st.session_state.get('_preview_jpeg_cache')
    if cached is not None and cached[0] == frame_count:
        return cached[1]
    ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    data = encoded.tobytes() if ok else None
    st.session_state['_preview_jpeg_cache'] = (frame_count, data)
    return data


def _build_spatial_config(risk_preset: str, velocity_boost: bool, semantic_weights: bool) -> SpatialConfig:
    low, med = RISK_PRESETS.get(risk_preset, (0.35, 0.65))
    return SpatialConfig(
        low_risk_max=low,
        medium_risk_max=med,
        enable_velocity_boost=bool(velocity_boost),
        enable_semantic_weights=bool(semantic_weights),
    )


def _render_stream_status(runtime, initial_snapshot):
    snapshot = runtime.snapshot(include_frame=False) if runtime is not None else initial_snapshot
    state = snapshot['state']
    state_label = {
        'idle': 'READY',
        'loading': 'LOADING',
        'running': 'LIVE',
        'paused': 'PAUSED',
        'stopping': 'STOPPING',
        'stopped': 'STOPPED',
        'error': 'ERROR',
    }.get(state, state.upper())
    pill_cls = (
        'al-pill al-pill-accent' if state == 'running' else
        'al-pill al-pill-danger' if state == 'error' else
        'al-pill al-pill-warn' if state in ('loading', 'paused', 'stopping') else
        'al-pill'
    )
    frame_count = snapshot.get('frame_count') or 0
    fps_val = snapshot.get('fps') or 0.0
    rec_info = snapshot.get('recording') or {}
    rec_badge = '<span class="al-pill al-pill-rec">● REC</span> ' if rec_info.get('active') else ''
    mode_badge = f'<span class="al-pill">{escape(str(snapshot.get("overlay_mode", "spatial")).upper())}</span> '
    stats_html = (
        f'{rec_badge}{mode_badge}<span class="al-pill">{frame_count} frames · {fps_val:.1f} FPS</span>'
        if frame_count else
        f'{rec_badge}<span class="al-pill">Experimental · Not a safety aid</span>'
    )

    st.markdown(
        f"""
        <div style="display:flex;align-items:center;justify-content:space-between;gap:0.5rem;margin-bottom:0.65rem;flex-wrap:wrap;">
            <span class="{pill_cls}">● {escape(state_label)}</span>
            <div style="display:flex;gap:0.4rem;align-items:center;flex-wrap:wrap;">{stats_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if snapshot.get('error'):
        st.error(snapshot['error'])
    if st.session_state.last_dashboard_error:
        st.error(st.session_state.last_dashboard_error)
    if state == 'loading':
        st.progress(0.35, text='Loading models and input stream…')
    return state, snapshot


def _render_mjpeg_player(mjpeg_port):
    components.html(
        f"""
        <div style="width:100%;background:#12181d;border:1px solid rgba(255,255,255,0.08);border-radius:14px;overflow:hidden;">
          <img id="al-mjpeg" style="width:100%;height:auto;display:block;object-fit:contain;" alt="AccessLens Live Stream" />
        </div>
        <script>
          const img = document.getElementById('al-mjpeg');
          const host = window.location.hostname || 'localhost';
          img.src = 'http://' + host + ':{int(mjpeg_port)}/stream.mjpg';
        </script>
        """,
        height=505,
    )


def _render_video_header_and_feed(runtime, initial_snapshot):
    state, snapshot = _render_stream_status(runtime, initial_snapshot)
    frame = snapshot.get('frame')
    if frame is not None:
        jpeg_bytes = _encode_preview_jpeg(frame, snapshot.get('frame_count', 0))
        if jpeg_bytes is not None:
            st.image(jpeg_bytes, width='stretch')
        else:
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width='stretch')
    else:
        st.markdown(
            """
            <div class="al-empty">
                <div>
                    <div style="font-size:1rem;font-weight:600;color:#eef3f6;margin-bottom:0.3rem;">Ready to perceive</div>
                    <div style="font-size:0.84rem;">Choose a webcam, video file, or RTSP stream in the sidebar and press <b>Start</b>.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    return state


def _events_to_csv(events) -> str:
    buf = io.StringIO()
    fieldnames = ['timestamp', 'object', 'zone', 'risk', 'direction', 'priority', 'alert', 'spoken_alert']
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction='ignore')
    writer.writeheader()
    for ev in events:
        writer.writerow(ev)
    return buf.getvalue()


def _render_insights_panel(runtime, initial_snapshot):
    snapshot = runtime.snapshot(include_frame=False) if runtime is not None else initial_snapshot
    scene = snapshot.get('scene')
    audio_status = snapshot.get('audio_status') or {}
    device_status = snapshot.get('device_status') or {}
    telemetry = snapshot.get('telemetry') or {}
    recording = snapshot.get('recording') or {}
    mobile_status = snapshot.get('mobile_status') or {}
    state = snapshot['state']

    if not scene:
        st.markdown(
            """
            <div class="al-card">
                <div class="al-hero-label">Spatial guidance</div>
                <div class="al-hero-value">Waiting for frames</div>
                <div class="al-hero-desc">Candidate corridor, object risk, telemetry, and alerts appear here once processing starts.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        objects = scene.get('objects') or []
        high_count = sum(obj.get('risk_level') == 'HIGH' for obj in objects)
        medium_count = sum(obj.get('risk_level') == 'MEDIUM' for obj in objects)
        low_count = sum(obj.get('risk_level') == 'LOW' for obj in objects)
        preferred = scene.get('preferred_direction', 'UNKNOWN')
        scene_risk = (
            'NO CLEAR PATH' if preferred == 'NO_CLEAR_PATH' else
            'HIGH' if high_count else
            'MEDIUM' if medium_count else
            'LOW' if low_count else
            'CLEAR'
        )
        direction_display = 'Stop & reassess' if preferred == 'NO_CLEAR_PATH' else preferred.title()
        direction_color = (
            'var(--al-danger)' if preferred == 'NO_CLEAR_PATH' else 'var(--al-accent)'
        )
        risk_color = (
            'var(--al-danger)' if scene_risk in ('HIGH', 'NO CLEAR PATH') else
            'var(--al-warn)' if scene_risk == 'MEDIUM' else
            'var(--al-ok)'
        )
        audio_label = audio_status.get('state', 'IDLE') if audio_status.get('enabled') else 'MUTED'

        st.markdown(
            f"""
            <div class="al-card">
                <div class="al-hero-label">Clearer candidate</div>
                <div class="al-hero-value" style="color:{direction_color};">{escape(direction_display)}</div>
                <div class="al-hero-desc">{escape(scene.get('direction_explanation', ''))}</div>
            </div>
            <div class="al-kpi-grid">
                <div class="al-kpi">
                    <div class="al-kpi-label">Scene risk</div>
                    <div class="al-kpi-val" style="color:{risk_color};">{escape(scene_risk)}</div>
                </div>
                <div class="al-kpi">
                    <div class="al-kpi-label">Objects</div>
                    <div class="al-kpi-val">{len(objects)}</div>
                </div>
                <div class="al-kpi">
                    <div class="al-kpi-label">Audio</div>
                    <div class="al-kpi-val">{escape(str(audio_label))}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        scores = scene.get('corridor_scores') or {}
        bars_html = ['<div class="al-card"><div class="al-hero-label">Corridor clearance (image-space)</div>']
        for zone in ('LEFT', 'CENTRE', 'RIGHT'):
            raw = scores.get(zone)
            val = max(0.0, min(1.0, float(raw))) if raw is not None else 0.0
            pct = int(round(val * 100))
            bars_html.append(
                f'<div class="al-bar-row">'
                f'<span style="color:var(--al-muted);">{zone.title()}</span>'
                f'<div class="al-bar-track"><div class="al-bar-fill" style="width:{pct}%;"></div></div>'
                f'<span style="text-align:right;font-variant-numeric:tabular-nums;">{val:.2f}</span>'
                f'</div>'
            )
        bars_html.append('</div>')
        st.markdown(''.join(bars_html), unsafe_allow_html=True)

    tab_objects, tab_events, tab_telemetry, tab_system = st.tabs(
        ('Objects', 'Events', 'Telemetry', 'System')
    )

    with tab_objects:
        objects = (scene.get('objects') or []) if scene else []
        if objects:
            rows = [
                {
                    'Object': obj.get('class_name', 'object'),
                    'Track': f"#{obj['track_id']}" if obj.get('track_id') is not None else '—',
                    'Zone': obj.get('zone', '—'),
                    'Risk': obj.get('risk_level', '—'),
                    'Depth': (
                        f"{obj['distance_m']:.2f} m"
                        if obj.get('distance_m') is not None else
                        (obj.get('relative_proximity', '').replace('_IN_FRAME', '').title() or 'N/A')
                    ),
                    'Motion': 'Approaching' if obj.get('approaching') else 'Steady',
                }
                for obj in objects
            ]
            st.dataframe(rows, hide_index=True, width='stretch')
        else:
            st.caption('No objects detected in the latest frame.')

    with tab_events:
        events = snapshot.get('events') or []
        if not events:
            st.caption('Scene events will appear as surroundings change.')
        else:
            dl_c1, dl_c2 = st.columns(2)
            with dl_c1:
                st.download_button(
                    'Export JSON',
                    data=json.dumps(events, indent=2),
                    file_name='accesslens_events.json',
                    mime='application/json',
                    key='dl_events_json',
                    width='stretch',
                )
            with dl_c2:
                st.download_button(
                    'Export CSV',
                    data=_events_to_csv(events),
                    file_name='accesslens_events.csv',
                    mime='text/csv',
                    key='dl_events_csv',
                    width='stretch',
                )
            items = []
            for event in events[:8]:
                title = ' · '.join(
                    str(v)
                    for v in (
                        event.get('object') or 'Scene update',
                        event.get('zone') or '',
                        event.get('risk') or '',
                    )
                    if v
                )
                msg = event.get('spoken_alert') or event.get('alert') or 'No new alert'
                items.append(
                    f'<div class="al-event-item">'
                    f'<div class="al-event-top"><span>{escape(title)}</span>'
                    f'<span style="color:var(--al-muted);font-weight:400;">{escape(str(event.get("timestamp", "")))}</span></div>'
                    f'<div class="al-event-sub">{escape(str(msg))}</div>'
                    f'</div>'
                )
            st.markdown(''.join(items), unsafe_allow_html=True)

    with tab_telemetry:
        fps_hist = telemetry.get('fps_history') or []
        if fps_hist:
            st.caption('Real-time Throughput (FPS)')
            st.line_chart({'FPS': fps_hist}, height=150)

        stages = telemetry.get('stages') or {}
        if stages:
            stage_rows = [
                {
                    'Stage': stage_name.title(),
                    'Mean (ms)': f"{stats.get('mean_ms', 0.0):.2f}",
                    'p95 (ms)': f"{stats.get('p95_ms', 0.0):.2f}",
                    'Samples': stats.get('count', 0),
                }
                for stage_name, stats in stages.items()
                if stats.get('count', 0) > 0
            ]
            if stage_rows:
                st.dataframe(stage_rows, hide_index=True, width='stretch')

        sys_metrics = telemetry.get('system') or {}
        vram = sys_metrics.get('gpu_vram_allocated_mb')
        vram_str = f'{vram:.1f} MB' if vram is not None else 'N/A'
        api_url = snapshot.get('api_url')
        endpoints_html = (
            f'<div><span style="color:var(--al-muted);">Health / Metrics:</span> '
            f'<a href="{escape(api_url)}/health" target="_blank" style="color:var(--al-accent);">/health</a> · '
            f'<a href="{escape(api_url)}/metrics" target="_blank" style="color:var(--al-accent);">/metrics</a></div>'
            if api_url else ''
        )
        st.markdown(
            f"""
            <div class="al-card" style="font-size:0.8rem;line-height:1.65;">
                <div><span style="color:var(--al-muted);">CPU:</span> {sys_metrics.get('cpu_percent', 0.0):.1f}% · <span style="color:var(--al-muted);">RAM:</span> {sys_metrics.get('rss_mb', 0.0):.1f} MB · <span style="color:var(--al-muted);">VRAM:</span> {escape(vram_str)}</div>
                <div><span style="color:var(--al-muted);">Processed:</span> {telemetry.get('frames_processed', 0)} · <span style="color:var(--al-muted);">Dropped:</span> {telemetry.get('frames_dropped', 0)} · <span style="color:var(--al-muted);">Reconnects:</span> {telemetry.get('reconnects', 0)}</div>
                {endpoints_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_system:
        cache_stats = default_model_cache.stats()
        gyro = mobile_status.get('gyro') or {}
        mobile_line = (
            f"<div><span style=\"color:var(--al-muted);\">Mobile clients:</span> {mobile_status.get('connected_clients', 0)} "
            f"(Gyro R:{gyro.get('roll', 0):.0f}° P:{gyro.get('pitch', 0):.0f}° Y:{gyro.get('yaw', 0):.0f}°)</div>"
            if mobile_status.get('running') else ''
        )
        rec_line = (
            f"<div><span style=\"color:var(--al-muted);\">Recording:</span> <code>{escape(str(recording.get('session_dir')))}</code> ({recording.get('frames_recorded', 0)} frames)</div>"
            if recording.get('session_dir') else ''
        )
        st.markdown(
            f"""
            <div class="al-card" style="font-size:0.8rem;line-height:1.7;">
                <div><span style="color:var(--al-muted);">YOLO:</span> <code>{escape(str(device_status.get('yolo', 'not started')))}</code></div>
                <div><span style="color:var(--al-muted);">MiDaS:</span> <code>{escape(str(device_status.get('depth', 'not started')))}</code></div>
                <div><span style="color:var(--al-muted);">CUDA:</span> {'Active' if device_status.get('cuda_available') else 'CPU path'}</div>
                <div><span style="color:var(--al-muted);">Model cache:</span> {cache_stats['detectors_cached']} det / {cache_stats['depths_cached']} depth (hits: {cache_stats['hits']})</div>
                <div><span style="color:var(--al-muted);">Last spoken:</span> {escape(str(audio_status.get('last_spoken') or 'None'))}</div>
                {rec_line}
                {mobile_line}
                <div><span style="color:var(--al-muted);">State:</span> {escape(state.upper())}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button('Clear Model Cache', key='clear_model_cache_btn', width='stretch'):
            default_model_cache.clear()
            st.toast('Model cache cleared')
        if audio_status.get('error'):
            st.error(audio_status['error'])


def main():
    _init_state()
    _inject_theme(st.session_state.high_contrast)

    runtime = st.session_state.accesslens_runtime
    snapshot = runtime.snapshot(include_frame=False) if runtime is not None else {
        'state': 'idle',
        'paused': False,
        'error': None,
        'frame': None,
        'scene': None,
        'audio_status': {
            'enabled': st.session_state.audio_enabled,
            'state': 'MUTED' if not st.session_state.audio_enabled else 'IDLE',
            'last_alert': None,
            'last_spoken': None,
            'priority': None,
            'queued': 0,
            'error': None,
        },
        'events': [],
        'frame_count': 0,
        'fps': 0.0,
        'mjpeg_port': None,
        'device_status': {'yolo': 'not started', 'depth': 'not started'},
        'telemetry': {},
        'overlay_mode': st.session_state.overlay_mode.lower(),
        'recording': {'active': False, 'session_dir': None, 'frames_recorded': 0, 'events_recorded': 0},
        'mobile_status': {'running': False, 'connected_clients': 0, 'gyro': {'roll': 0, 'pitch': 0, 'yaw': 0}},
        'api_url': None,
        'conf': st.session_state.detection_conf,
    }

    dev_yolo = (snapshot.get('device_status') or {}).get('yolo', 'idle')
    st.markdown(
        f"""
        <div class="al-topbar">
            <div class="al-brand">
                <div class="al-logo">◉</div>
                <div>
                    <div class="al-title">AccessLens</div>
                    <div class="al-subtitle">Real-time assistive spatial perception studio</div>
                </div>
            </div>
            <div style="display:flex;gap:0.45rem;align-items:center;flex-wrap:wrap;">
                <span class="al-pill al-pill-accent">{escape(str(dev_yolo))} · {snapshot.get('fps', 0.0):.1f} FPS</span>
                <span class="al-pill">Experimental · Not a safety aid</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown('#### Environment Profile')
        st.selectbox(
            'Environment profile',
            ('Custom', *ENVIRONMENT_PROFILES.keys()),
            key='env_profile',
            on_change=_apply_environment_profile,
            label_visibility='collapsed',
        )

        st.markdown('#### Source')
        input_kind = st.radio(
            'Input',
            ('Webcam', 'Video file', 'IP / RTSP Stream', 'Phone Camera (Mobile PWA)'),
            label_visibility='collapsed',
        )
        stream_valid = True
        if input_kind == 'Webcam':
            camera_index = st.selectbox('Camera index', (0, 1, 2, 3), index=0)
            uploaded_video = None
            source = int(camera_index)
        elif input_kind == 'Video file':
            uploaded_video = st.file_uploader(
                'Video file',
                type=('mp4', 'avi', 'mov', 'mkv', 'webm'),
                label_visibility='collapsed',
            )
            source = None
        elif input_kind == 'IP / RTSP Stream':
            uploaded_video = None
            rtsp_url = st.text_input(
                'Stream URL',
                placeholder='rtsp://user:pass@192.168.1.50:554/stream',
            ).strip()
            stream_valid = rtsp_url.lower().startswith(('rtsp://', 'rtsps://', 'http://', 'https://'))
            if rtsp_url and not stream_valid:
                st.caption('URL must start with rtsp://, http://, or https://')
            source = rtsp_url or None
        else:
            uploaded_video = None
            source = 'mobile://camera'
            st.caption('Enables Mobile Companion automatically. Scan the QR code below and tap Stream Rear Camera on your phone.')

        st.markdown('#### View & Detection')
        overlay_choice = st.selectbox(
            'Overlay mode',
            ('Spatial', 'Depth', 'Split', 'Minimal'),
            key='overlay_mode',
        )
        detection_conf = st.slider(
            'Confidence threshold',
            min_value=0.10,
            max_value=0.90,
            step=0.05,
            key='detection_conf',
        )
        risk_preset = st.selectbox(
            'Risk profile',
            tuple(RISK_PRESETS.keys()),
            key='risk_preset',
        )
        class_preset = st.selectbox(
            'Target classes',
            tuple(CLASS_PRESETS.keys()),
            key='class_preset',
        )
        high_contrast = st.toggle('High-contrast UI', key='high_contrast')

        st.markdown('#### Audio')
        audio_enabled = st.toggle('Speech alerts', key='audio_enabled')
        audio_style_label = st.selectbox(
            'Voice style',
            ('Natural Guide (Concise)', 'Classic Safety'),
            key='audio_style',
            disabled=not audio_enabled,
        )
        audio_style_code = 'natural' if 'Natural' in audio_style_label else 'classic'
        binaural_cues = st.toggle('3D binaural stereo cues', key='binaural_cues', disabled=not audio_enabled)
        floor_seg = st.toggle('Walkable floor & drop-off HUD', key='floor_seg')
        audio_volume = st.slider(
            'Volume',
            min_value=0,
            max_value=100,
            key='audio_volume',
            disabled=not audio_enabled,
        )
        audio_rate = st.slider(
            'Rate',
            min_value=-10,
            max_value=10,
            key='audio_rate',
            disabled=not audio_enabled,
        )
        if st.button('Test Alert', width='stretch', disabled=runtime is None):
            if runtime is not None:
                runtime.trigger_test_alert()

        is_phone_source = input_kind == 'Phone Camera (Mobile PWA)'
        with st.expander('Mobile Companion', expanded=is_phone_source):
            mobile_enabled = st.toggle('Enable Mobile WebSocket Server', key='mobile_enabled')
            effective_mobile_enabled = bool(mobile_enabled or is_phone_source)
            if runtime is not None and snapshot.get('mjpeg_port') and effective_mobile_enabled:
                lan_ip = _get_lan_ip()
                mobile_url = f"http://{lan_ip}:{snapshot['mjpeg_port']}/mobile"
                st.code(mobile_url, language=None)
                st.image(_make_qr_png(mobile_url), width=150, caption='Scan on phone (same Wi-Fi)')

        with st.expander('Advanced pipeline', expanded=False):
            finetuned_path = PROJECT_ROOT / 'models' / 'accesslens_homeobjects_best.pt'
            model_options = ['General COCO (yolov8n.pt)']
            if finetuned_path.is_file():
                model_options.insert(0, 'Fine-Tuned Indoor Obstacles (YOLO11s · HomeObjects-3K)')
            model_options.append('Custom weights path')
            if st.session_state.get('model_profile') not in model_options:
                st.session_state['model_profile'] = model_options[0]
            model_profile = st.selectbox('Detector model', tuple(model_options), key='model_profile')
            if model_profile == 'Fine-Tuned Indoor Obstacles (YOLO11s · HomeObjects-3K)':
                model_weights = str(finetuned_path)
            elif model_profile == 'General COCO (yolov8n.pt)':
                model_weights = _APP_CONFIG.pipeline.yolo_weights
            else:
                model_weights = st.text_input('YOLO weights', key='custom_weights')
            inference_size = st.select_slider(
                'Inference size',
                options=(320, 384, 416, 512, 640),
                key='inference_size',
            )
            device_choice = st.selectbox('Compute device', ('auto', 'cuda:0', 'cpu'), index=0)
            precision_choice = st.selectbox('Precision', ('fp16', 'fp32'), index=0)
            depth_engine_label = st.selectbox(
                'Depth engine',
                ('MiDaS Small v2.1 (Relative · Fastest)', 'Depth Anything V2 Metric-Indoor (Metres)'),
                key='depth_engine_label',
            )
            depth_backend = (
                'depth_anything_v2_metric'
                if 'Depth Anything' in depth_engine_label else 'midas_small'
            )
            process_every = st.number_input(
                'Analyze every Nth frame',
                min_value=1,
                max_value=10,
                value=_APP_CONFIG.pipeline.process_every,
            )
            depth_every = st.number_input(
                'Depth every Nth frame',
                min_value=1,
                max_value=30,
                key='depth_every',
            )
            velocity_boost = st.toggle('Approach velocity boost', key='velocity_boost')
            semantic_weights = st.toggle('Semantic hazard weights', key='semantic_weights')
            use_model_cache = st.toggle('Reuse GPU model cache', value=_APP_CONFIG.pipeline.use_model_cache)
            auto_record = st.toggle('Auto-record sessions', key='auto_record')

        st.markdown('---')
        active = snapshot['state'] in ('loading', 'running', 'paused', 'stopping')
        is_paused = snapshot['state'] == 'paused' or bool(snapshot.get('paused'))
        start_disabled = active or (
            input_kind == 'Video file' and uploaded_video is None
        ) or (
            input_kind == 'IP / RTSP Stream' and (not source or not stream_valid)
        )

        start_col, pause_col, stop_col = st.columns(3)
        with start_col:
            start_clicked = st.button(
                'Start',
                type='primary',
                width='stretch',
                disabled=start_disabled,
            )
        with pause_col:
            pause_clicked = st.button(
                'Resume' if is_paused else 'Pause',
                width='stretch',
                disabled=runtime is None or snapshot['state'] not in ('running', 'paused'),
            )
        with stop_col:
            stop_clicked = st.button(
                'Stop',
                width='stretch',
                disabled=runtime is None or not active,
            )

        rec_col, snap_col = st.columns(2)
        is_recording = bool((snapshot.get('recording') or {}).get('active'))
        with rec_col:
            rec_clicked = st.button(
                'Stop Rec' if is_recording else 'Record',
                width='stretch',
                disabled=runtime is None or snapshot['state'] not in ('running', 'paused'),
            )
        with snap_col:
            snap_clicked = st.button(
                'Snapshot',
                width='stretch',
                disabled=runtime is None or snapshot.get('frame_count', 0) == 0,
            )

        if start_clicked:
            temporary_path = None
            try:
                temporary_source = False
                if input_kind == 'Video file':
                    source = _make_uploaded_video(uploaded_video)
                    temporary_path = source
                    temporary_source = True
                with _ACTIVE_RUNTIME_LOCK:
                    prev_rt = _ACTIVE_RUNTIME_REF
                if prev_rt is not None and prev_rt is not runtime:
                    prev_rt.stop(timeout=2.0)

                spatial_cfg = _build_spatial_config(risk_preset, velocity_boost, semantic_weights)
                new_runtime = DashboardRuntime(
                    source=source,
                    yolo_weights=model_weights,
                    imgsz=int(inference_size),
                    skip_depth=int(depth_every),
                    process_every=int(process_every),
                    audio_enabled=bool(audio_enabled),
                    audio_volume=int(audio_volume),
                    audio_rate=int(audio_rate),
                    audio_style=audio_style_code,
                    audio_cooldowns=st.session_state.get('audio_cooldowns'),
                    source_is_temporary=temporary_source,
                    conf=float(detection_conf),
                    device=device_choice,
                    precision=precision_choice,
                    depth_backend=depth_backend,
                    allowed_classes=CLASS_PRESETS.get(class_preset),
                    overlay_mode=overlay_choice.lower(),
                    spatial_config=spatial_cfg,
                    use_model_cache=bool(use_model_cache),
                    mjpeg_host=_APP_CONFIG.server.mjpeg_host,
                    mjpeg_port=_APP_CONFIG.server.mjpeg_port,
                    api_token=_APP_CONFIG.server.api_token,
                    mobile_enabled=effective_mobile_enabled,
                    mobile_host=_APP_CONFIG.server.mobile_host,
                    mobile_port=_APP_CONFIG.server.mobile_port,
                    reconnect_attempts=_APP_CONFIG.pipeline.reconnect_attempts,
                    reconnect_delay_s=_APP_CONFIG.pipeline.reconnect_delay_s,
                    recording_dir=_APP_CONFIG.recording.output_dir,
                    auto_record=bool(auto_record),
                    enable_floor_seg=bool(floor_seg),
                    enable_binaural_cues=bool(binaural_cues),
                )
                new_runtime.start()
                with _ACTIVE_RUNTIME_LOCK:
                    globals()['_ACTIVE_RUNTIME_REF'] = new_runtime
                st.session_state.accesslens_runtime = new_runtime
                st.session_state.last_dashboard_error = None
                st.session_state.last_snapshot_bytes = None
                st.session_state['_synced_audio'] = (
                    bool(audio_enabled),
                    int(audio_volume),
                    int(audio_rate),
                    audio_style_code,
                    tuple(sorted((st.session_state.get('audio_cooldowns') or {}).items())),
                )
                st.session_state['_synced_overlay'] = overlay_choice.lower()
                st.session_state['_synced_det'] = (float(detection_conf), CLASS_PRESETS.get(class_preset))
                st.session_state['_synced_spatial'] = spatial_cfg
                st.rerun()
            except Exception as exc:
                if temporary_path is not None:
                    Path(temporary_path).unlink(missing_ok=True)
                st.session_state.last_dashboard_error = f'{type(exc).__name__}: {exc}'
                st.error(st.session_state.last_dashboard_error)

        if pause_clicked and runtime is not None:
            runtime.set_paused(not is_paused)
            st.rerun()

        if stop_clicked and runtime is not None:
            runtime.stop(timeout=0.5)
            st.rerun()

        if rec_clicked and runtime is not None:
            runtime.set_recording(not is_recording)
            st.rerun()

        if snap_clicked and runtime is not None:
            jpeg_data, saved_path = runtime.capture_snapshot(save_to_disk=True)
            st.session_state.last_snapshot_bytes = jpeg_data
            st.session_state.last_snapshot_path = str(saved_path) if saved_path else None

    if runtime is not None:
        audio_cooldowns = st.session_state.get('audio_cooldowns')
        desired_audio = (
            bool(audio_enabled),
            int(audio_volume),
            int(audio_rate),
            audio_style_code,
            tuple(sorted((audio_cooldowns or {}).items())),
        )
        if st.session_state.get('_synced_audio') is None:
            st.session_state['_synced_audio'] = desired_audio
        elif st.session_state['_synced_audio'] != desired_audio:
            prev_audio = st.session_state['_synced_audio']
            runtime.set_audio_controls(
                enabled=bool(audio_enabled) if prev_audio[0] != desired_audio[0] else None,
                volume=int(audio_volume) if prev_audio[1] != desired_audio[1] else None,
                rate=int(audio_rate) if prev_audio[2] != desired_audio[2] else None,
                style=audio_style_code if prev_audio[3] != desired_audio[3] else None,
                cooldowns=audio_cooldowns if prev_audio[4] != desired_audio[4] else None,
            )
            st.session_state['_synced_audio'] = desired_audio

        desired_overlay = overlay_choice.lower()
        if st.session_state.get('_synced_overlay') is None:
            st.session_state['_synced_overlay'] = desired_overlay
        elif st.session_state['_synced_overlay'] != desired_overlay:
            runtime.set_overlay_mode(desired_overlay)
            st.session_state['_synced_overlay'] = desired_overlay

        target_classes = CLASS_PRESETS.get(class_preset)
        desired_det = (float(detection_conf), target_classes)
        if st.session_state.get('_synced_det') is None:
            st.session_state['_synced_det'] = desired_det
        elif st.session_state['_synced_det'] != desired_det:
            runtime.set_detection_controls(
                conf=float(detection_conf),
                allowed_classes=target_classes,
            )
            st.session_state['_synced_det'] = desired_det

        desired_spatial = _build_spatial_config(risk_preset, velocity_boost, semantic_weights)
        if st.session_state.get('_synced_spatial') is None:
            st.session_state['_synced_spatial'] = desired_spatial
        elif st.session_state['_synced_spatial'] != desired_spatial:
            runtime.set_spatial_config(desired_spatial)
            st.session_state['_synced_spatial'] = desired_spatial
        snapshot = runtime.snapshot(include_frame=False)

    active_session = snapshot['state'] in ('loading', 'running', 'paused', 'stopping')
    feed_column, insight_column = st.columns([1.75, 1], gap='large')

    if runtime is not None and active_session:
        with feed_column:
            mjpeg_port = snapshot.get('mjpeg_port')
            if mjpeg_port:
                @st.fragment(run_every=0.5)
                def _live_status_fragment():
                    current_state, _ = _render_stream_status(runtime, snapshot)
                    if current_state not in ('loading', 'running', 'paused', 'stopping'):
                        st.rerun()

                _live_status_fragment()
                _render_mjpeg_player(mjpeg_port)
                _inject_keyboard_shortcuts(
                    mjpeg_port=mjpeg_port,
                    is_paused=(snapshot['state'] == 'paused' or bool(snapshot.get('paused'))),
                    is_muted=not bool((snapshot.get('audio_status') or {}).get('enabled', True)),
                )
            else:
                @st.fragment(run_every=0.25)
                def _live_loading_fragment():
                    current_state, current_snap = _render_stream_status(runtime, snapshot)
                    if current_snap.get('mjpeg_port') or current_state not in ('loading', 'running', 'paused', 'stopping'):
                        st.rerun()

                _live_loading_fragment()
                st.markdown(
                    '<div class="al-empty">Starting GPU pipeline and live video stream…</div>',
                    unsafe_allow_html=True,
                )

            qa_c1, qa_c2, qa_c3 = st.columns(3)
            with qa_c1:
                if st.button('Describe Scene (D)', key='qa_describe_btn', width='stretch'):
                    msg = runtime.describe_current_scene()
                    st.session_state.last_action_message = msg
                    st.toast(msg)
            with qa_c2:
                if st.button('Read Sign (T)', key='qa_read_sign_btn', width='stretch'):
                    res = runtime.read_visible_text()
                    st.session_state.last_action_message = res.get('summary')
                    st.toast(res.get('summary') or 'Sign check complete.')
            with qa_c3:
                if st.button('Repeat Last (R)', key='qa_repeat_btn', width='stretch'):
                    msg = runtime.repeat_last_alert()
                    st.session_state.last_action_message = msg
                    st.toast(msg)

            find_c1, find_c2 = st.columns([3, 1])
            with find_c1:
                find_query = st.text_input(
                    'Find object',
                    key='find_object_query',
                    placeholder='Find object (e.g. chair, door, person)…',
                    label_visibility='collapsed',
                )
            with find_c2:
                if st.button('Find', key='qa_find_btn', width='stretch'):
                    clean_q = str(find_query or '').strip()
                    if clean_q:
                        msg = runtime.find_object(clean_q)
                        st.session_state.last_action_message = msg
                        st.toast(msg)
            if st.session_state.get('last_action_message'):
                st.caption(f"Last query: {st.session_state['last_action_message']}")
            st.caption('Shortcuts: Space Pause/Resume · M Mute/Unmute · D Describe · R Repeat · T Read Sign')

            if st.session_state.last_snapshot_bytes:
                sc1, sc2 = st.columns([2, 1])
                with sc1:
                    st.caption(f"Snapshot saved: {st.session_state.last_snapshot_path or 'in memory'}")
                with sc2:
                    st.download_button(
                        'Download Snapshot',
                        data=st.session_state.last_snapshot_bytes,
                        file_name='accesslens_snapshot.jpg',
                        mime='image/jpeg',
                        key='dl_latest_snapshot',
                        width='stretch',
                    )
        with insight_column:
            @st.fragment(run_every=0.75)
            def _live_insights_fragment():
                _render_insights_panel(runtime, snapshot)

            _live_insights_fragment()
    else:
        with feed_column:
            _render_video_header_and_feed(runtime, snapshot)
            if st.session_state.last_snapshot_bytes:
                st.download_button(
                    'Download Last Snapshot',
                    data=st.session_state.last_snapshot_bytes,
                    file_name='accesslens_snapshot.jpg',
                    mime='image/jpeg',
                    key='dl_idle_snapshot',
                )
        with insight_column:
            _render_insights_panel(runtime, snapshot)


if __name__ == '__main__':
    main()
