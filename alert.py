# alert.py — Fixed sound alert
import pygame
import threading
import numpy as np

pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)

def _generate_beep(frequency=1000, duration=0.5, volume=0.8):
    sample_rate = 44100
    frames      = int(duration * sample_rate)
    t           = np.linspace(0, duration, frames)
    wave        = (np.sin(2 * np.pi * frequency * t) * volume * 32767).astype(np.int16)
    wave_stereo = np.column_stack([wave, wave])
    return pygame.sndarray.make_sound(wave_stereo)

WARNING_SOUND  = _generate_beep(frequency=800,  duration=0.3)
DANGER_SOUND   = _generate_beep(frequency=1000, duration=0.5)
CRITICAL_SOUND = _generate_beep(frequency=1400, duration=1.0)

_alert_playing = False
_last_alert    = ""

def play_alert(alert_level):
    global _alert_playing, _last_alert
    # Only play if alert changed or not already playing
    if _alert_playing or alert_level == _last_alert:
        return
    def _play():
        global _alert_playing, _last_alert
        _alert_playing = True
        _last_alert    = alert_level
        try:
            if alert_level == "WARNING":
                WARNING_SOUND.play()
                pygame.time.wait(500)
            elif alert_level == "DANGER":
                for _ in range(2):
                    DANGER_SOUND.play()
                    pygame.time.wait(600)
            elif alert_level == "CRITICAL":
                for _ in range(3):
                    CRITICAL_SOUND.play()
                    pygame.time.wait(400)
        finally:
            _alert_playing = False
    threading.Thread(target=_play, daemon=True).start()

def stop_alert():
    global _last_alert
    _last_alert = ""
    pygame.mixer.stop()