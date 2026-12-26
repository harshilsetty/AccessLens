from dataclasses import dataclass, replace
import math
import threading
import time


PRIORITY = {
    'LOW': 20,
    'MEDIUM': 50,
    'HIGH': 90,
    'NO_CLEAR_PATH': 100,
}


VALID_AUDIO_STYLES = ('classic', 'natural')

COOLDOWN_KEYS = (
    'low_cooldown',
    'medium_cooldown',
    'high_cooldown',
    'no_path_cooldown',
    'natural_repeat_cooldown',
    'natural_min_gap',
)


@dataclass(frozen=True)
class AudioConfig:
    enabled: bool = True
    volume: int = 100
    rate: int = 0
    style: str = 'classic'
    direction_min_score: float = 0.65
    direction_min_margin: float = 0.12
    low_cooldown: float = 12.0
    medium_cooldown: float = 5.0
    high_cooldown: float = 1.5
    no_path_cooldown: float = 2.0
    natural_repeat_cooldown: float = 12.0
    natural_min_gap: float = 2.5

    def __post_init__(self):
        if str(self.style).lower() not in VALID_AUDIO_STYLES:
            raise ValueError(f'style must be one of {VALID_AUDIO_STYLES}')
        if not 0 <= self.volume <= 100:
            raise ValueError('volume must be between 0 and 100')
        if not -10 <= self.rate <= 10:
            raise ValueError('rate must be between -10 and 10')
        if not 0 <= self.direction_min_score <= 1:
            raise ValueError('direction_min_score must be between 0 and 1')
        if not 0 <= self.direction_min_margin <= 1:
            raise ValueError('direction_min_margin must be between 0 and 1')
        if min(
            self.low_cooldown,
            self.medium_cooldown,
            self.high_cooldown,
            self.no_path_cooldown,
            self.natural_repeat_cooldown,
            self.natural_min_gap,
        ) < 0:
            raise ValueError('cooldown durations cannot be negative')


class AudioGuidance:
    """Select and suppress concise alerts from spatial-engine scene results."""

    def __init__(self, speaker=None, config=None, clock=time.monotonic):
        self.speaker = speaker
        self.config = config or AudioConfig()
        self._clock = clock
        self._lock = threading.Lock()
        self._enabled = self.config.enabled
        self._last_submitted_at = None
        self._last_signature = None
        self._last_priority = 0
        self._last_message = None
        self._last_priority_label = None
        self._last_error = None
        self._last_distance_m = None
        self._was_obstructed = False

    def set_enabled(self, enabled):
        self.update_controls(enabled=enabled)
        return self.status()

    def update_controls(
        self,
        enabled=None,
        volume=None,
        rate=None,
        style=None,
        cooldowns=None,
    ):
        with self._lock:
            was_muted = not self._enabled or self.config.volume == 0
            updates = {}
            if volume is not None:
                updates['volume'] = int(volume)
            if rate is not None:
                updates['rate'] = int(rate)
            if style is not None:
                updates['style'] = str(style).lower()
            if isinstance(cooldowns, dict):
                for key in COOLDOWN_KEYS:
                    if key in cooldowns and cooldowns[key] is not None:
                        updates[key] = float(cooldowns[key])
            if updates:
                self.config = replace(self.config, **updates)
            if enabled is not None:
                self._enabled = bool(enabled)
            is_muted = not self._enabled or self.config.volume == 0
        if (
            was_muted != is_muted
            and self.speaker is not None
            and hasattr(self.speaker, 'set_muted')
        ):
            self.speaker.set_muted(is_muted)
        return self.status()

    def _select_natural_alert(self, scene, score_values, direction, valid_objects):
        # Drop-off / step hazard takes immediate human priority
        if scene.get('dropoff_warning'):
            return {
                'category': 'NO_CLEAR_PATH',
                'priority': PRIORITY['NO_CLEAR_PATH'],
                'urgency': 1.0,
                'message': 'Watch your step, drop-off ahead.',
                'signature': ('DROPOFF',),
                'distance_m': None,
                'approaching': True,
                'zone': 'CENTRE',
                'ttc_s': None,
            }

        if direction == 'NO_CLEAR_PATH':
            return {
                'category': 'NO_CLEAR_PATH',
                'priority': PRIORITY['NO_CLEAR_PATH'],
                'urgency': 1.0,
                'message': 'Blocked ahead, pause.',
                'signature': ('NO_CLEAR_PATH',),
                'distance_m': None,
                'approaching': False,
                'zone': 'CENTRE',
                'ttc_s': None,
            }

        # Ignore LOW-risk background clutter in natural mode
        relevant = [o for o in valid_objects if o.get('risk_level') in ('MEDIUM', 'HIGH')]
        if not relevant:
            if self._was_obstructed:
                return {
                    'category': 'LOW',
                    'priority': PRIORITY['LOW'],
                    'urgency': 0.2,
                    'message': 'All clear ahead.',
                    'signature': ('CLEAR',),
                    'distance_m': None,
                    'approaching': False,
                    'is_clear_cue': True,
                    'zone': 'CENTRE',
                    'ttc_s': None,
                }
            return None

        def rank(obj):
            try:
                risk_score = float(obj.get('risk_score', 0))
                confidence = float(obj.get('confidence', 0))
            except (TypeError, ValueError):
                risk_score, confidence = 0.0, 0.0
            approaching_bonus = 0.15 if obj.get('approaching') else 0.0
            return risk_score + approaching_bonus, confidence

        obstacle = max(relevant, key=rank)
        category = obstacle['risk_level']
        zone = obstacle['zone']
        raw_name = str(obstacle.get('class_name') or 'obstacle').replace('_', ' ').strip()
        if raw_name.isdigit() or not raw_name:
            raw_name = 'obstacle'
        name_cap = raw_name[0].upper() + raw_name[1:]

        loc = {'LEFT': 'on your left', 'CENTRE': 'ahead', 'RIGHT': 'on your right'}[zone]
        dist_m = obstacle.get('distance_m')
        has_dist = (
            not isinstance(dist_m, bool)
            and isinstance(dist_m, (int, float))
            and math.isfinite(dist_m)
            and dist_m > 0
        )
        dist_tag = f', {dist_m:.1f} metres' if has_dist else ''
        approaching = bool(obstacle.get('approaching'))
        raw_ttc = obstacle.get('ttc_s')
        ttc_s = (
            float(raw_ttc)
            if (
                not isinstance(raw_ttc, bool)
                and isinstance(raw_ttc, (int, float))
                and math.isfinite(raw_ttc)
                and raw_ttc >= 0
            )
            else None
        )

        preferred_score = score_values[direction]
        other_scores = [v for z, v in score_values.items() if z != direction]
        margin = preferred_score - max(other_scores)
        has_clear_side = (
            direction in ('LEFT', 'RIGHT')
            and direction != zone
            and preferred_score >= self.config.direction_min_score
            and margin >= self.config.direction_min_margin
        )
        side_word = {'LEFT': 'left', 'RIGHT': 'right'}.get(direction, '')

        if category == 'HIGH':
            if approaching and ttc_s is not None and ttc_s <= 3.0:
                message = f'Watch out, {raw_name} approaching {loc}, {ttc_s:.1f} seconds.'
            elif approaching:
                message = f'Watch out, {raw_name} approaching {loc}{dist_tag}.'
            elif has_clear_side and zone == 'CENTRE':
                message = f'{name_cap} close ahead{dist_tag}, step {side_word}.'
            else:
                message = f'Stop, {raw_name} close {loc}{dist_tag}.'
        else:
            if approaching:
                message = f'{name_cap} moving toward you {loc}.'
            elif has_clear_side and zone == 'CENTRE':
                message = f'{name_cap} ahead{dist_tag}, clearer to your {side_word}.'
            else:
                message = f'{name_cap} {loc}{dist_tag}.'

        try:
            normalized_risk = max(0.0, min(1.0, float(obstacle.get('risk_score', 0.0))))
        except (TypeError, ValueError):
            normalized_risk = 0.5

        return {
            'category': category,
            'priority': PRIORITY[category],
            'urgency': normalized_risk,
            'message': message,
            'signature': (category, raw_name.lower(), zone, direction if has_clear_side else None),
            'distance_m': float(dist_m) if has_dist else None,
            'approaching': approaching,
            'zone': zone,
            'ttc_s': ttc_s,
        }

    def _select_alert(self, scene):
        if not isinstance(scene, dict):
            return None
        objects = scene.get('objects')
        scores = scene.get('corridor_scores')
        direction = scene.get('preferred_direction')
        if not isinstance(objects, list) or not isinstance(scores, dict):
            return None
        if direction not in ('LEFT', 'CENTRE', 'RIGHT', 'NO_CLEAR_PATH'):
            return None
        try:
            score_values = {
                zone: float(scores[zone]) for zone in ('LEFT', 'CENTRE', 'RIGHT')
            }
        except (KeyError, TypeError, ValueError):
            return None
        if any(not 0 <= value <= 1 for value in score_values.values()):
            return None

        valid_objects = []
        for item in objects:
            if not isinstance(item, dict):
                continue
            if (
                item.get('risk_level') not in ('LOW', 'MEDIUM', 'HIGH')
                or item.get('zone') not in ('LEFT', 'CENTRE', 'RIGHT')
            ):
                continue
            try:
                risk_score = float(item['risk_score'])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(risk_score):
                valid_objects.append(item)

        if str(self.config.style).lower() == 'natural':
            return self._select_natural_alert(scene, score_values, direction, valid_objects)

        if direction == 'NO_CLEAR_PATH':
            return {
                'category': 'NO_CLEAR_PATH',
                'priority': PRIORITY['NO_CLEAR_PATH'],
                'urgency': 1.0,
                'message': 'No clear path identified. Please stop and assess.',
                'signature': ('NO_CLEAR_PATH',),
                'zone': 'CENTRE',
            }

        if not valid_objects:
            return None

        def rank(obj):
            try:
                risk_score = float(obj.get('risk_score', 0))
                confidence = float(obj.get('confidence', 0))
            except (TypeError, ValueError):
                risk_score, confidence = 0.0, 0.0
            return risk_score, confidence

        obstacle = max(valid_objects, key=rank)
        category = obstacle['risk_level']
        zone = obstacle['zone']
        location = {
            'LEFT': 'on your left',
            'CENTRE': 'ahead',
            'RIGHT': 'on your right',
        }[zone]
        proximity = obstacle.get('relative_proximity')
        distance_m = obstacle.get('distance_m')
        if isinstance(distance_m, (int, float)) and math.isfinite(distance_m) and distance_m > 0:
            proximity_phrase = f' About {distance_m:.1f} metres away.'
        elif proximity == 'NEARER_IN_FRAME':
            proximity_phrase = ' It appears relatively nearer.'
        else:
            proximity_phrase = ''
        message = None
        if category == 'HIGH':
            message = (
                f'Obstacle {location}.{proximity_phrase} '
                'Please stop and assess.'
            )
        elif category == 'MEDIUM':
            message = f'Obstacle {location}. Move cautiously.'
            preferred_score = score_values[direction]
            other_scores = [
                value for zone_name, value in score_values.items()
                if zone_name != direction
            ]
            margin = preferred_score - max(other_scores)
            if (
                preferred_score >= self.config.direction_min_score
                and margin >= self.config.direction_min_margin
            ):
                side = {
                    'LEFT': 'left',
                    'CENTRE': 'centre',
                    'RIGHT': 'right',
                }[direction]
                message += (
                    f' The {side} side appears comparatively clearer; '
                    'please reassess before moving.'
                )
        else:
            message = f'Object detected {location}.'

        try:
            normalized_risk = max(
                0.0, min(1.0, float(obstacle.get('risk_score', 0.0)))
            )
        except (TypeError, ValueError):
            normalized_risk = 0.0
        signature = (
            category,
            obstacle.get('class_name', obstacle.get('class_id')),
            zone,
            proximity,
            direction,
        )
        return {
            'category': category,
            'priority': PRIORITY[category],
            'urgency': normalized_risk,
            'message': message,
            'signature': signature,
            'zone': zone,
        }

    def submit(self, scene, now=None):
        alert = self._select_alert(scene)
        if alert is None:
            return None
        now = self._clock() if now is None else float(now)
        with self._lock:
            if not self._enabled or self.config.volume == 0 or self.speaker is None:
                return None
            elapsed = (
                float('inf') if self._last_submitted_at is None
                else max(0.0, now - self._last_submitted_at)
            )
            if str(self.config.style).lower() == 'natural':
                is_clear_cue = bool(alert.get('is_clear_cue', False))
                ttc_s = alert.get('ttc_s')
                imminent_ttc = ttc_s is not None and ttc_s <= 2.0
                if is_clear_cue:
                    cooldown = 3.5
                else:
                    cooldown = {
                        'LOW': self.config.natural_repeat_cooldown,
                        'MEDIUM': max(self.config.medium_cooldown, 8.0),
                        'HIGH': max(self.config.high_cooldown, 4.5),
                        'NO_CLEAR_PATH': max(self.config.no_path_cooldown, 5.0),
                    }[alert['category']]
                same_scene = alert['signature'] == self._last_signature
                dist_now = alert.get('distance_m')
                got_much_closer = (
                    dist_now is not None
                    and self._last_distance_m is not None
                    and (self._last_distance_m - dist_now) >= 0.45
                )
                priority_escalation = alert['priority'] > self._last_priority
                if (
                    same_scene
                    and not got_much_closer
                    and not alert.get('approaching')
                    and not imminent_ttc
                ):
                    if elapsed < self.config.natural_repeat_cooldown:
                        return None
                if elapsed < self.config.natural_min_gap and not (
                    priority_escalation or imminent_ttc
                ):
                    return None
                if elapsed < cooldown and not (
                    priority_escalation or got_much_closer or imminent_ttc
                ):
                    return None
            else:
                cooldown = {
                    'LOW': self.config.low_cooldown,
                    'MEDIUM': self.config.medium_cooldown,
                    'HIGH': self.config.high_cooldown,
                    'NO_CLEAR_PATH': self.config.no_path_cooldown,
                }[alert['category']]
                material_change = alert['signature'] != self._last_signature
                priority_escalation = alert['priority'] > self._last_priority
                urgent = alert['category'] in ('HIGH', 'NO_CLEAR_PATH')
                changed_scene_refresh = (
                    material_change
                    and alert['priority'] >= self._last_priority
                    and elapsed >= min(cooldown, 1.0)
                )
                duplicate_within_cooldown = (
                    alert['message'] == self._last_message
                    and elapsed < cooldown
                )
                if duplicate_within_cooldown:
                    return None
                if elapsed < cooldown and not (
                    material_change
                    and (priority_escalation or urgent or changed_scene_refresh)
                ):
                    return None

        try:
            accepted = self.speaker.speak(
                alert['message'],
                urgency=alert['urgency'],
                priority=alert['priority'],
                volume=self.config.volume,
                rate=self.config.rate,
                clear_queue=alert['priority'] >= PRIORITY['HIGH'],
            )
        except Exception as exc:
            self._record_submission(alert, now, error=str(exc))
            return None
        if accepted is False:
            self._record_submission(alert, now)
            return None
        self._record_submission(alert, now)
        return alert

    def _record_submission(self, alert, now, error=None):
        with self._lock:
            self._last_submitted_at = now
            self._last_signature = alert['signature']
            self._last_priority = alert['priority']
            self._last_message = alert['message']
            self._last_priority_label = alert['category']
            self._last_error = error
            self._last_distance_m = alert.get('distance_m')
            self._was_obstructed = not alert.get('is_clear_cue', False) and alert['category'] in ('HIGH', 'NO_CLEAR_PATH')

    def status(self):
        with self._lock:
            enabled = self._enabled
            last_message = self._last_message
            priority = self._last_priority_label
            error = self._last_error
        speaker_status = {}
        if self.speaker is not None:
            try:
                speaker_status = self.speaker.status()
            except Exception as exc:
                error = str(exc)
        speaker_state = speaker_status.get('state', 'unavailable')
        error = error or speaker_status.get('error')
        state = (
            'MUTED' if not enabled or self.config.volume == 0 else
            'ERROR' if error or speaker_state == 'error' else
            speaker_state.upper()
        )
        return {
            'enabled': enabled,
            'state': state,
            'last_alert': last_message,
            'last_spoken': speaker_status.get('last_spoken'),
            'priority': priority or speaker_status.get('last_spoken_priority'),
            'queued': speaker_status.get('queued', 0),
            'error': error,
        }


class MobileSpeechSink:
    """Adapt prioritized alerts to the existing mobile audio command queue."""

    def __init__(self, mobile_server):
        self.mobile_server = mobile_server
        self._last_queued = None

    def speak(self, text, urgency=0.0, **_settings):
        if not self.mobile_server.is_connected():
            return False
        self.mobile_server.send_audio_command(text, urgency=urgency)
        self._last_queued = text
        return True

    def status(self):
        connected = self.mobile_server.is_connected()
        return {
            'state': 'ready' if connected else 'unavailable',
            'last_spoken': None,
            'last_spoken_priority': None,
            'queued': 0,
            'error': None,
            'last_queued': self._last_queued,
        }
