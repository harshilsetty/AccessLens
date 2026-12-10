import atexit
from html import escape
import sys
from pathlib import Path
import tempfile

import cv2
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
from dashboard_runtime import DashboardRuntime


st.set_page_config(
    page_title='AccessLens',
    page_icon='◉',
    layout='wide',
    initial_sidebar_state='expanded',
)

st.markdown(
    """
    <style>
    :root {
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
    }

    #MainMenu, footer, [data-testid="stDecoration"] { display: none; }

    .stApp {
        background: radial-gradient(1200px 600px at 15% -10%, rgba(79, 209, 197, 0.07), transparent 60%), var(--al-bg);
        color: var(--al-text);
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 1.5rem !important;
        max-width: 1440px;
    }

    [data-testid="stSidebar"] {
        background: #0e1418;
        border-right: 1px solid var(--al-border);
    }

    [data-testid="stSidebar"] .block-container {
        padding-top: 1.25rem !important;
    }

    h1, h2, h3, h4 {
        color: var(--al-text);
        letter-spacing: -0.025em;
        font-weight: 600;
    }

    .al-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        padding-bottom: 0.9rem;
        margin-bottom: 1rem;
        border-bottom: 1px solid var(--al-border);
    }

    .al-brand {
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }

    .al-logo {
        width: 30px;
        height: 30px;
        border-radius: 9px;
        background: linear-gradient(135deg, rgba(79, 209, 197, 0.25), rgba(79, 209, 197, 0.06));
        border: 1px solid rgba(79, 209, 197, 0.35);
        display: grid;
        place-items: center;
        color: var(--al-accent);
        font-size: 0.95rem;
    }

    .al-title {
        font-size: 1.25rem;
        font-weight: 650;
        color: var(--al-text);
        letter-spacing: -0.02em;
        line-height: 1.1;
    }

    .al-subtitle {
        font-size: 0.78rem;
        color: var(--al-muted);
        margin-top: 2px;
    }

    .al-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.26rem 0.68rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 550;
        letter-spacing: 0.03em;
        background: var(--al-surface);
        border: 1px solid var(--al-border);
        color: var(--al-muted);
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
    }

    .al-pill-accent {
        color: var(--al-accent);
        border-color: rgba(79, 209, 197, 0.3);
        background: rgba(79, 209, 197, 0.08);
    }

    .al-pill-danger {
        color: var(--al-danger);
        border-color: rgba(248, 113, 113, 0.35);
        background: rgba(248, 113, 113, 0.1);
    }

    .al-pill-warn {
        color: var(--al-warn);
        border-color: rgba(251, 191, 36, 0.3);
        background: rgba(251, 191, 36, 0.08);
    }

    .al-card {
        background: var(--al-surface);
        border: 1px solid var(--al-border);
        border-radius: 14px;
        padding: 0.95rem 1.05rem;
        margin-bottom: 0.75rem;
    }

    .al-hero-label {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--al-muted);
        margin-bottom: 0.3rem;
    }

    .al-hero-value {
        font-size: 1.35rem;
        font-weight: 650;
        letter-spacing: -0.02em;
        color: var(--al-text);
    }

    .al-hero-desc {
        font-size: 0.8rem;
        color: var(--al-muted);
        margin-top: 0.3rem;
        line-height: 1.4;
    }

    .al-kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.55rem;
        margin-bottom: 0.75rem;
    }

    .al-kpi {
        background: var(--al-surface);
        border: 1px solid var(--al-border);
        border-radius: 12px;
        padding: 0.7rem 0.8rem;
    }

    .al-kpi-label {
        font-size: 0.69rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: var(--al-muted);
    }

    .al-kpi-val {
        font-size: 1.08rem;
        font-weight: 600;
        color: var(--al-text);
        margin-top: 0.2rem;
        font-variant-numeric: tabular-nums;
    }

    .al-bar-row {
        display: grid;
        grid-template-columns: 56px 1fr 40px;
        align-items: center;
        gap: 0.65rem;
        margin: 0.42rem 0;
        font-size: 0.8rem;
    }

    .al-bar-track {
        height: 6px;
        background: rgba(255, 255, 255, 0.06);
        border-radius: 999px;
        overflow: hidden;
    }

    .al-bar-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #38b2ac, #4fd1c5);
    }

    .al-event-item {
        padding: 0.55rem 0.7rem;
        border-radius: 10px;
        background: var(--al-surface-2);
        border: 1px solid var(--al-border);
        margin-bottom: 0.45rem;
        font-size: 0.8rem;
    }

    .al-event-top {
        display: flex;
        justify-content: space-between;
        color: var(--al-text);
        font-weight: 550;
    }

    .al-event-sub {
        color: var(--al-muted);
        font-size: 0.74rem;
        margin-top: 0.18rem;
    }

    .al-empty {
        min-height: 420px;
        display: grid;
        place-items: center;
        text-align: center;
        background: var(--al-surface);
        border: 1px dashed rgba(255, 255, 255, 0.12);
        border-radius: 14px;
        color: var(--al-muted);
        padding: 2rem;
    }

    div.stButton > button[kind="primary"] {
        background: var(--al-accent);
        border-color: var(--al-accent);
        color: #071416;
        font-weight: 650;
        border-radius: 10px;
    }

    div.stButton > button {
        border-radius: 10px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        border-bottom: 1px solid var(--al-border);
    }

    .stTabs [data-baseweb="tab"] {
        padding: 0.35rem 0.75rem;
        font-size: 0.82rem;
        color: var(--al-muted);
    }

    .stTabs [aria-selected="true"] {
        color: var(--al-accent) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_state():
    defaults = {
        'accesslens_runtime': None,
        'audio_enabled': True,
        'audio_volume': 80,
        'audio_rate': 0,
        'last_dashboard_error': None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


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
    stats_html = (
        f'<span class="al-pill">{frame_count} frames · {fps_val:.1f} FPS</span>'
        if frame_count else
        '<span class="al-pill">Experimental · Not a safety aid</span>'
    )

    st.markdown(
        f"""
        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:0.65rem;">
            <span class="{pill_cls}">● {escape(state_label)}</span>
            {stats_html}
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
        height=495,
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
                    <div style="font-size:0.84rem;">Choose a webcam or video file in the sidebar and press <b>Start</b>.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    return state


def _render_insights_panel(runtime, initial_snapshot):
    snapshot = runtime.snapshot(include_frame=False) if runtime is not None else initial_snapshot
    scene = snapshot.get('scene')
    audio_status = snapshot.get('audio_status') or {}
    device_status = snapshot.get('device_status') or {}
    state = snapshot['state']

    if not scene:
        st.markdown(
            """
            <div class="al-card">
                <div class="al-hero-label">Spatial guidance</div>
                <div class="al-hero-value">Waiting for frames</div>
                <div class="al-hero-desc">Candidate corridor, object risk, and audio alerts appear here once processing starts.</div>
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

    tab_objects, tab_events, tab_system = st.tabs(('Objects', 'Events', 'System'))

    with tab_objects:
        objects = (scene.get('objects') or []) if scene else []
        if objects:
            rows = [
                {
                    'Object': obj.get('class_name', 'object'),
                    'Zone': obj.get('zone', '—'),
                    'Risk': obj.get('risk_level', '—'),
                    'Depth': (
                        obj.get('relative_proximity', '').replace('_IN_FRAME', '').title()
                        or 'N/A'
                    ),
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

    with tab_system:
        st.markdown(
            f"""
            <div class="al-card" style="font-size:0.82rem;line-height:1.7;">
                <div><span style="color:var(--al-muted);">YOLO:</span> <code>{escape(str(device_status.get('yolo', 'not started')))}</code></div>
                <div><span style="color:var(--al-muted);">MiDaS:</span> <code>{escape(str(device_status.get('depth', 'not started')))}</code></div>
                <div><span style="color:var(--al-muted);">CUDA:</span> {'Active' if device_status.get('cuda_available') else 'CPU path'}</div>
                <div><span style="color:var(--al-muted);">Last spoken:</span> {escape(str(audio_status.get('last_spoken') or 'None'))}</div>
                <div><span style="color:var(--al-muted);">State:</span> {escape(state.upper())}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if audio_status.get('error'):
            st.error(audio_status['error'])


def main():
    _init_state()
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
    }

    st.markdown(
        """
        <div class="al-topbar">
            <div class="al-brand">
                <div class="al-logo">◉</div>
                <div>
                    <div class="al-title">AccessLens</div>
                    <div class="al-subtitle">Real-time assistive perception</div>
                </div>
            </div>
            <span class="al-pill">Experimental · Not a safety aid</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown('#### Source')
        input_kind = st.radio('Input', ('Webcam', 'Video file'), label_visibility='collapsed')
        if input_kind == 'Webcam':
            camera_index = st.selectbox('Camera index', (0, 1, 2, 3), index=0)
            uploaded_video = None
            source = int(camera_index)
        else:
            uploaded_video = st.file_uploader(
                'Video file',
                type=('mp4', 'avi', 'mov', 'mkv', 'webm'),
                label_visibility='collapsed',
            )
            source = None

        st.markdown('#### Audio')
        audio_enabled = st.toggle('Speech alerts', key='audio_enabled')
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

        with st.expander('Advanced pipeline', expanded=False):
            model_weights = st.text_input('YOLO weights', value='yolov8n.pt')
            inference_size = st.select_slider(
                'Inference size',
                options=(320, 416, 512, 640),
                value=320,
            )
            process_every = st.number_input(
                'Analyze every Nth frame',
                min_value=1,
                max_value=10,
                value=1,
            )
            depth_every = st.number_input(
                'Depth every Nth frame',
                min_value=1,
                max_value=30,
                value=3,
            )

        st.markdown('---')
        active = snapshot['state'] in ('loading', 'running', 'paused', 'stopping')
        is_paused = snapshot['state'] == 'paused' or bool(snapshot.get('paused'))
        start_col, pause_col, stop_col = st.columns(3)
        with start_col:
            start_clicked = st.button(
                'Start',
                type='primary',
                width='stretch',
                disabled=active or (input_kind == 'Video file' and uploaded_video is None),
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

        if start_clicked:
            temporary_path = None
            try:
                temporary_source = False
                if input_kind == 'Video file':
                    source = _make_uploaded_video(uploaded_video)
                    temporary_path = source
                    temporary_source = True
                runtime = DashboardRuntime(
                    source=source,
                    yolo_weights=model_weights,
                    imgsz=int(inference_size),
                    skip_depth=int(depth_every),
                    process_every=int(process_every),
                    audio_enabled=bool(audio_enabled),
                    audio_volume=int(audio_volume),
                    audio_rate=int(audio_rate),
                    source_is_temporary=temporary_source,
                )
                runtime.start()
                atexit.register(runtime.stop)
                st.session_state.accesslens_runtime = runtime
                st.session_state.last_dashboard_error = None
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
            runtime.stop(timeout=0.1)
            st.rerun()

    if runtime is not None:
        current_controls = runtime.snapshot(include_frame=False)['audio_status']
        if (
            current_controls.get('enabled') != bool(audio_enabled)
            or runtime.audio_volume != int(audio_volume)
            or runtime.audio_rate != int(audio_rate)
        ):
            runtime.set_audio_controls(
                enabled=bool(audio_enabled),
                volume=int(audio_volume),
                rate=int(audio_rate),
            )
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
        with insight_column:
            @st.fragment(run_every=0.75)
            def _live_insights_fragment():
                _render_insights_panel(runtime, snapshot)

            _live_insights_fragment()
    else:
        with feed_column:
            _render_video_header_and_feed(runtime, snapshot)
        with insight_column:
            _render_insights_panel(runtime, snapshot)


if __name__ == '__main__':
    main()
