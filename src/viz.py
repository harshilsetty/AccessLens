import cv2
import math
import numpy as np
def risk_to_color(risk):
    # green: safe
    if risk < 0.4:
        return (0, 255, 0)        
    # yellow: caution
    elif risk < 0.7:
        return (0, 255, 255)
    # orange: warning
    elif risk < 0.9:
        return (0, 165, 255)      
    # red: danger
    else:
        return (0, 0, 255)
def draw_overlay(frame, objects, passable_gaps=None, spatial=None, audio_status=None):
    if spatial is not None:
        return draw_spatial_overlay(frame, spatial, audio_status)

    vis = frame.copy(); h,w = frame.shape[:2]
    
    # Draw passable gaps first (as background highlights)
    if passable_gaps:
        for gap in passable_gaps:
            # Get gap boundaries
            left_obj = gap['left_obj']
            right_obj = gap['right_obj']
            left_x = int((left_obj['bbox'][0] + left_obj['bbox'][2]) / 2)
            right_x = int((right_obj['bbox'][0] + right_obj['bbox'][2]) / 2)
            
            # Draw green vertical lines to indicate gap boundaries
            cv2.line(vis, (left_x, 0), (left_x, h), (0, 255, 0), 2)
            cv2.line(vis, (right_x, 0), (right_x, h), (0, 255, 0), 2)
            
            # Draw gap info at top
            gap_center_x = (left_x + right_x) // 2
            gap_width_cm = int(gap['width'] * 100)
            gap_text = f"GAP: {gap_width_cm}cm"
            if not gap['is_perpendicular']:
                gap_text += " (angled)"
            
            # Background for text
            text_size = cv2.getTextSize(gap_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(vis, 
                         (gap_center_x - text_size[0]//2 - 5, 10),
                         (gap_center_x + text_size[0]//2 + 5, 35),
                         (0, 200, 0), -1)
            
            cv2.putText(vis, gap_text, 
                       (gap_center_x - text_size[0]//2, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    for obj in objects:
        x1,y1,x2,y2 = map(int, obj['bbox']); color = risk_to_color(obj['risk'])
        cv2.rectangle(vis, (x1,y1), (x2,y2), color, 2)
        if obj.get('polygon') is not None:
            pts = np.array(obj['polygon'], dtype=np.int32).reshape((-1,1,2))
            cv2.polylines(vis, [pts], True, color, 1)
        label = f"ID{obj['id']} R{obj['risk']:.2f}"
        cv2.putText(vis, label, (x1, max(0,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    # polar overlay
    ph,pw = 180,180; overlay = np.zeros((ph,pw,3), dtype=np.uint8) + 40; center=(pw//2, ph-8)
    for obj in objects:
        x1,y1,x2,y2 = obj['bbox']; cx=(x1+x2)/2; cy=(y1+y2)/2; dx = cx - w/2; dy = h - cy
        angle = math.atan2(dx, dy); r = max(0.01, 1.0-obj['risk']); max_r=65; radpix=int(max_r*(1.0-r))
        x=int(center[0]+math.sin(angle)*radpix); y=int(center[1]-math.cos(angle)*radpix)
        cv2.circle(overlay, (x,y), 6, risk_to_color(obj['risk']), -1)
    oy,ox = h-ph-8, w-pw-8
    # Check bounds before overlay
    if oy >= 0 and ox >= 0 and oy+ph <= h and ox+pw <= w:
        vis[oy:oy+ph, ox:ox+pw] = cv2.addWeighted(vis[oy:oy+ph, ox:ox+pw], 0.6, overlay, 0.4, 0)
    # legend
    entries = [('Safe',(0,255,0)),('Caution',(0,255,255)),('Warning',(0,165,255)),('Danger',(0,0,255))]
    for i,(txt,col) in enumerate(entries):
        y=10+i*20; cv2.rectangle(vis,(10,y),(28,y+14),col,-1); cv2.putText(vis, txt, (34,y+12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255),1)
    return vis


def draw_spatial_overlay(frame, spatial, audio_status=None):
    vis = frame.copy()
    height, width = vis.shape[:2]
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
        overlay = vis[corridor_top:corridor_bottom, x1:x2].copy()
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

    risk_colors = {
        'LOW': (60, 200, 60),
        'MEDIUM': (0, 210, 255),
        'HIGH': (0, 0, 255),
    }
    for obj in spatial['objects']:
        x1, y1, x2, y2 = map(int, obj['bbox'])
        color = risk_colors[obj['risk_level']]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        proximity = obj['relative_proximity']
        proximity_label = proximity.replace('_IN_FRAME', '') if proximity else 'DEPTH N/A'
        label = (
            f"{obj['class_name']} {obj['confidence']:.2f} "
            f"{obj['risk_level']} {obj['zone']} {proximity_label}"
        )
        text_y = max(18, y1 - 7)
        text_width = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
        )[0][0]
        cv2.rectangle(
            vis,
            (x1, max(0, text_y - 17)),
            (min(width - 1, x1 + text_width + 6), text_y + 3),
            (20, 20, 20),
            -1,
        )
        cv2.putText(
            vis,
            label,
            (x1 + 3, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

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
        0.62,
        direction_color,
        2,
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
    footer_text = f'EXPERIMENTAL - NOT A SAFETY AID | DEPTH {depth_status} RELATIVE'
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
    return vis
