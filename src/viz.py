import math
import cv2
import numpy as np

try:
    from .depth import colorize_depth
except ImportError:
    from depth import colorize_depth


RISK_COLORS = {
    'LOW': (60, 200, 60),
    'MEDIUM': (0, 210, 255),
    'HIGH': (0, 0, 255),
}


def risk_to_color(risk):
    if risk < 0.4:
        return (0, 255, 0)
    elif risk < 0.7:
        return (0, 255, 255)
    elif risk < 0.9:
        return (0, 165, 255)
    else:
        return (0, 0, 255)


def draw_overlay(
    frame,
    objects,
    passable_gaps=None,
    spatial=None,
    audio_status=None,
    overlay_mode='spatial',
    depth_map=None,
    fps=None,
    walkable_mask=None,
):
    if spatial is not None:
        return draw_spatial_overlay(
            frame,
            spatial,
            audio_status,
            overlay_mode=overlay_mode,
            depth_map=depth_map,
            fps=fps,
            walkable_mask=walkable_mask,
        )

    vis = frame.copy()
    h, w = frame.shape[:2]

    if passable_gaps:
        for gap in passable_gaps:
            left_obj = gap['left_obj']
            right_obj = gap['right_obj']
            left_x = int((left_obj['bbox'][0] + left_obj['bbox'][2]) / 2)
            right_x = int((right_obj['bbox'][0] + right_obj['bbox'][2]) / 2)
            cv2.line(vis, (left_x, 0), (left_x, h), (0, 255, 0), 2)
            cv2.line(vis, (right_x, 0), (right_x, h), (0, 255, 0), 2)
            gap_center_x = (left_x + right_x) // 2
            gap_width_cm = int(gap['width'] * 100)
            gap_text = f'GAP: {gap_width_cm}cm'
            if not gap['is_perpendicular']:
                gap_text += ' (angled)'
            text_size = cv2.getTextSize(gap_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(
                vis,
                (gap_center_x - text_size[0] // 2 - 5, 10),
                (gap_center_x + text_size[0] // 2 + 5, 35),
                (0, 200, 0),
                -1,
            )
            cv2.putText(
                vis,
                gap_text,
                (gap_center_x - text_size[0] // 2, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

    for obj in objects:
        x1, y1, x2, y2 = map(int, obj['bbox'])
        color = risk_to_color(obj['risk'])
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        if obj.get('polygon') is not None:
            pts = np.array(obj['polygon'], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], True, color, 1)
        label = f"ID{obj['id']} R{obj['risk']:.2f}"
        cv2.putText(vis, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    ph, pw = 180, 180
    overlay = np.zeros((ph, pw, 3), dtype=np.uint8) + 40
    center = (pw // 2, ph - 8)
    for obj in objects:
        x1, y1, x2, y2 = obj['bbox']
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        dx = cx - w / 2
        dy = h - cy
        angle = math.atan2(dx, dy)
        r = max(0.01, 1.0 - obj['risk'])
        max_r = 65
        radpix = int(max_r * (1.0 - r))
        x = int(center[0] + math.sin(angle) * radpix)
        y = int(center[1] - math.cos(angle) * radpix)
        cv2.circle(overlay, (x, y), 6, risk_to_color(obj['risk']), -1)
    oy, ox = h - ph - 8, w - pw - 8
    if oy >= 0 and ox >= 0 and oy + ph <= h and ox + pw <= w:
        vis[oy:oy + ph, ox:ox + pw] = cv2.addWeighted(
            vis[oy:oy + ph, ox:ox + pw], 0.6, overlay, 0.4, 0
        )

    entries = [('Safe', (0, 255, 0)), ('Caution', (0, 255, 255)), ('Warning', (0, 165, 255)), ('Danger', (0, 0, 255))]
    for i, (txt, col) in enumerate(entries):
        y = 10 + i * 20
        cv2.rectangle(vis, (10, y), (28, y + 14), col, -1)
        cv2.putText(vis, txt, (34, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return vis


def _draw_boxes(vis, objects, width, compact=False):
    for obj in objects:
        x1, y1, x2, y2 = map(int, obj['bbox'])
        color = RISK_COLORS.get(obj['risk_level'], (200, 200, 200))
        thickness = 2
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)

        track_id = obj.get('track_id')
        id_prefix = f'#{track_id} ' if track_id is not None else ''
        approach_tag = ' [APPROACHING]' if obj.get('approaching') else ''
        ttc_s = obj.get('ttc_s')
        ttc_tag = f' TTC {ttc_s:.1f}s' if ttc_s is not None and ttc_s <= 5.0 else ''
        dist_m = obj.get('distance_m')
        if compact:
            dist_suffix = f' {dist_m:.1f}m' if dist_m is not None else ''
            label = f"{id_prefix}{obj['class_name']}{dist_suffix} {obj['risk_level']}{approach_tag}{ttc_tag}"
        else:
            proximity = obj.get('relative_proximity')
            if dist_m is not None:
                proximity_label = f'{dist_m:.1f}m'
            else:
                proximity_label = proximity.replace('_IN_FRAME', '') if proximity else 'DEPTH N/A'
            label = (
                f"{id_prefix}{obj['class_name']} {obj['confidence']:.2f} "
                f"{obj['risk_level']} {obj['zone']} {proximity_label}{approach_tag}{ttc_tag}"
            )
        text_y = max(18, y1 - 7)
        text_width = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1
        )[0][0]
        cv2.rectangle(
            vis,
            (x1, max(0, text_y - 16)),
            (min(width - 1, x1 + text_width + 6), text_y + 3),
            (20, 20, 20),
            -1,
        )
        cv2.putText(
            vis,
            label,
            (x1 + 3, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            color,
            1,
            cv2.LINE_AA,
        )


def _draw_banners(vis, spatial, audio_status=None, fps=None):
    height, width = vis.shape[:2]
    preferred = spatial['preferred_direction']
    if preferred == 'NO_CLEAR_PATH':
        direction_text = 'NO CLEAR PATH - REASSESS'
        direction_color = (0, 0, 255)
    else:
        direction_text = f'PREFERRED (OBSTACLE-CLEAR): {preferred}'
        direction_color = (50, 230, 50)
    cv2.rectangle(vis, (0, 0), (width, 36), (20, 20, 20), -1)
    cv2.putText(
        vis,
        direction_text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58 if width >= 480 else 0.46,
        direction_color,
        2,
        cv2.LINE_AA,
    )
    if fps is not None and width >= 360:
        fps_text = f'{fps:.1f} FPS'
        fps_w = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0][0]
        cv2.putText(
            vis,
            fps_text,
            (max(10, width - fps_w - 10), 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (79, 209, 197),
            1,
            cv2.LINE_AA,
        )

    if audio_status is not None:
        audio_priority = audio_status.get('priority') or 'NONE'
        audio_line = (
            f"AUDIO {audio_status.get('state', 'UNKNOWN')} "
            f"| CURRENT PRIORITY {audio_priority}"
        )
        spoken = audio_status.get('last_spoken')
        last_alert = (
            spoken
            or audio_status.get('last_alert')
            or audio_status.get('last_queued')
            or 'None'
        )
        alert_prefix = 'LAST SPOKEN' if spoken else 'LAST ALERT'
        alert_line = f'{alert_prefix}: {last_alert}'
        cv2.rectangle(vis, (0, 36), (width, 82), (20, 20, 20), -1)
        for line_index, text in enumerate((audio_line, alert_line)):
            scale = 0.43
            available_width = max(1, width - 16)
            measured = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1
            )[0][0]
            if measured > available_width:
                max_chars = max(4, int(len(text) * available_width / measured) - 3)
                text = text[:max_chars] + '...'
            cv2.putText(
                vis,
                text,
                (8, 54 + line_index * 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    depth_status = spatial['depth_status'].upper()
    is_metric = spatial.get('depth_convention') == 'metric_depth_meters_smaller_is_closer'
    depth_mode_label = 'METRIC (M)' if is_metric else 'RELATIVE'
    footer_text = f'EXPERIMENTAL - NOT A SAFETY AID | DEPTH {depth_status} {depth_mode_label}'
    footer_top = max(0, height - 27)
    footer_scale = 0.38
    footer_width = cv2.getTextSize(
        footer_text, cv2.FONT_HERSHEY_SIMPLEX, footer_scale, 1
    )[0][0]
    if footer_width + 16 > width:
        footer_scale *= max(0.1, (width - 16) / footer_width)
    cv2.rectangle(vis, (0, footer_top), (width, height - 1), (20, 20, 20), -1)
    cv2.putText(
        vis,
        footer_text,
        (8, max(14, height - 9)),
        cv2.FONT_HERSHEY_SIMPLEX,
        footer_scale,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )


def _render_spatial_panel(frame, spatial, audio_status=None, fps=None, walkable_mask=None):
    vis = frame.copy()
    height, width = vis.shape[:2]
    if walkable_mask is not None and walkable_mask.shape[:2] == (height, width):
        floor_bool = walkable_mask > 0
        if np.any(floor_bool):
            vis[floor_bool] = (
                vis[floor_bool].astype(np.float32) * 0.80
                + np.array([45.0, 190.0, 95.0], dtype=np.float32) * 0.20
            ).astype(np.uint8)
    corridor_left, corridor_top, corridor_right, corridor_bottom = spatial['corridor_roi']
    scores = spatial['corridor_scores']
    preferred = spatial['preferred_direction']

    for zone_index, zone in enumerate(('LEFT', 'CENTRE', 'RIGHT')):
        x1 = int(width * zone_index / 3)
        x2 = int(width * (zone_index + 1) / 3)
        if preferred == 'NO_CLEAR_PATH':
            color = (0, 0, 180)
        elif zone == preferred:
            color = (0, 150, 0)
        else:
            color = (90, 90, 90)
        overlay = vis[corridor_top:corridor_bottom, x1:x2]
        if overlay.size:
            tint = np.empty_like(overlay)
            tint[:] = color
            vis[corridor_top:corridor_bottom, x1:x2] = cv2.addWeighted(
                overlay, 0.82, tint, 0.18, 0
            )
        cv2.rectangle(
            vis,
            (max(x1, corridor_left), corridor_top),
            (min(x2, corridor_right) - 1, corridor_bottom - 1),
            color,
            2 if zone == preferred else 1,
        )
        cv2.putText(
            vis,
            f'{zone} {scores[zone]:.2f}',
            (x1 + 8, min(height - 8, corridor_top + 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    for x in (width // 3, (2 * width) // 3):
        cv2.line(vis, (x, 0), (x, height), (230, 230, 230), 1)

    _draw_boxes(vis, spatial['objects'], width, compact=False)
    _draw_banners(vis, spatial, audio_status=audio_status, fps=fps)
    if spatial.get('dropoff_warning'):
        warn_text = 'CAUTION: SURFACE DROP-OFF / STEP AHEAD'
        tw = cv2.getTextSize(warn_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0][0]
        wx = max(8, (width - tw) // 2)
        wy = max(92, height - 42)
        cv2.rectangle(vis, (wx - 8, wy - 20), (min(width - 4, wx + tw + 8), wy + 6), (0, 0, 210), -1)
        cv2.putText(vis, warn_text, (wx, wy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def _render_depth_panel(frame, spatial, depth_map, audio_status=None, fps=None, with_banners=True):
    height, width = frame.shape[:2]
    is_metric = spatial.get('depth_convention') == 'metric_depth_meters_smaller_is_closer'
    colored = colorize_depth(depth_map, is_metric=is_metric)
    if colored is None or colored.shape[:2] != (height, width):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        vis = cv2.cvtColor((gray * 0.45).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        depth_label = 'DEPTH N/A (INITIALIZING)'
    else:
        vis = colored
        depth_label = 'METRIC DEPTH (METRES)' if is_metric else 'RELATIVE DEPTH (INFERNO)'

    _draw_boxes(vis, spatial['objects'], width, compact=True)
    if with_banners:
        _draw_banners(vis, spatial, audio_status=audio_status, fps=fps)
    else:
        cv2.rectangle(vis, (0, 0), (width, 36), (20, 20, 20), -1)
        cv2.putText(
            vis,
            depth_label,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55 if width >= 480 else 0.45,
            (251, 191, 36),
            2,
            cv2.LINE_AA,
        )
    return vis


def draw_spatial_overlay(
    frame,
    spatial,
    audio_status=None,
    overlay_mode='spatial',
    depth_map=None,
    fps=None,
    walkable_mask=None,
):
    mode = (overlay_mode or 'spatial').lower()
    if mode == 'depth':
        return _render_depth_panel(
            frame, spatial, depth_map, audio_status=audio_status, fps=fps, with_banners=True
        )
    if mode == 'split':
        left = _render_spatial_panel(frame, spatial, audio_status=audio_status, fps=fps, walkable_mask=walkable_mask)
        right = _render_depth_panel(frame, spatial, depth_map, with_banners=False)
        return np.hstack([left, right])
    if mode == 'minimal':
        vis = frame.copy()
        height, width = vis.shape[:2]
        _draw_boxes(vis, spatial['objects'], width, compact=True)
        preferred = spatial['preferred_direction']
        pill_text = 'NO CLEAR PATH' if preferred == 'NO_CLEAR_PATH' else f'PATH: {preferred}'
        pill_color = (0, 0, 255) if preferred == 'NO_CLEAR_PATH' else (50, 230, 50)
        text_w = cv2.getTextSize(pill_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0][0]
        cv2.rectangle(vis, (8, 8), (min(width - 8, text_w + 24), 38), (20, 20, 20), -1)
        cv2.putText(
            vis,
            pill_text,
            (16, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            pill_color,
            2,
            cv2.LINE_AA,
        )
        if fps is not None and width >= 300:
            fps_text = f'{fps:.1f} FPS'
            fw = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0][0]
            cv2.rectangle(vis, (width - fw - 20, 8), (width - 8, 34), (20, 20, 20), -1)
            cv2.putText(
                vis, fps_text, (width - fw - 14, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (79, 209, 197), 1, cv2.LINE_AA
            )
        return vis
    return _render_spatial_panel(frame, spatial, audio_status=audio_status, fps=fps, walkable_mask=walkable_mask)
