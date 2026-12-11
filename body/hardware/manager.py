"""Hardware manager for BEEBO's sensors, L298N 2WD motors, FPV servos, and GC9A01 TFT.

Automatically detects whether Raspberry Pi GPIO / SPI hardware is present. Each component
has both a `connected` validation flag and a dashboard-controllable `enabled` ON/OFF switch.
On laptops / Windows or when hardware is unplugged, all components fail-safe gracefully
without crashing the app.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from body.hardware.pins import HardwarePinConfig

if TYPE_CHECKING:
    from body.state.store import RobotStateStore

logger = logging.getLogger(__name__)

_OBSTACLE_THRESHOLD_CM = 25.0
_SWEEP_ANGLES = (30, 90, 150)


@dataclass(frozen=True)
class MotorStatus:
    connected: bool = False
    enabled: bool = True
    direction: str = "stop"
    left_speed: int = 0
    right_speed: int = 0
    moving: bool = False


@dataclass(frozen=True)
class UltrasonicStatus:
    connected: bool = False
    enabled: bool = True
    distance_cm: float | None = None
    servo_angle: int = 90
    obstacle_detected: bool = False
    scan_map: tuple[tuple[int, float | None], ...] = ()


@dataclass(frozen=True)
class LdrStatus:
    connected: bool = False
    enabled: bool = True
    light_percent: int | None = None
    level_label: str = "Not Detected"


@dataclass(frozen=True)
class CameraMountStatus:
    connected: bool = False
    enabled: bool = True
    pan_angle: int = 90
    tilt_angle: int = 90


@dataclass(frozen=True)
class TftDisplayStatus:
    connected: bool = False
    enabled: bool = True
    resolution: str = "240x240"
    status: str = "Not Detected"


@dataclass(frozen=True)
class HardwareSnapshot:
    motors: MotorStatus = MotorStatus()
    ultrasonic: UltrasonicStatus = UltrasonicStatus()
    ldr: LdrStatus = LdrStatus()
    camera_mount: CameraMountStatus = CameraMountStatus()
    tft_display: TftDisplayStatus = TftDisplayStatus()


class HardwareManager:
    """Validates, toggles, polls, and drives all Raspberry Pi robot hardware safely."""

    def __init__(
        self,
        pins: HardwarePinConfig | None = None,
        store: RobotStateStore | None = None,
        *,
        motors_enabled: bool = True,
        ultrasonic_enabled: bool = True,
        ldr_enabled: bool = True,
        camera_mount_enabled: bool = True,
        tft_enabled: bool = True,
        poll_interval_seconds: float = 1.5,
    ) -> None:
        self._pins = pins or HardwarePinConfig()
        self._store = store
        self._poll_interval = max(0.3, poll_interval_seconds)
        self._lock = threading.Lock()
        self._stop_timer: threading.Timer | None = None

        # Low-level gpiozero / spidev handles (None when not on Pi or unplugged)
        self._gpiozero: Any = None
        self._left_motor: Any = None
        self._right_motor: Any = None
        self._ultrasonic_dev: Any = None
        self._ultra_servo: Any = None
        self._ldr_dev: Any = None
        self._pan_servo: Any = None
        self._tilt_servo: Any = None
        self._spi_dev: Any = None

        self._motors = MotorStatus(enabled=motors_enabled)
        self._ultrasonic = UltrasonicStatus(enabled=ultrasonic_enabled)
        self._ldr = LdrStatus(enabled=ldr_enabled)
        self._camera_mount = CameraMountStatus(enabled=camera_mount_enabled)
        self._tft = TftDisplayStatus(enabled=tft_enabled)

        self.probe_hardware()
        self._publish_snapshot()

    def probe_hardware(self) -> HardwareSnapshot:
        """Detect connected GPIO/SPI hardware without raising on Windows or missing devices."""

        try:
            import gpiozero  # type: ignore[import-not-found]

            self._gpiozero = gpiozero
        except Exception:
            self._gpiozero = None

        with self._lock:
            if self._gpiozero is not None:
                self._probe_motors()
                self._probe_ultrasonic()
                self._probe_ldr()
                self._probe_camera_mount()
            self._probe_tft()
            snap = self._snapshot_unlocked()

        logger.info(
            "[HW] probe complete: motors=%s ultrasonic=%s ldr=%s cam_servos=%s tft=%s",
            snap.motors.connected,
            snap.ultrasonic.connected,
            snap.ldr.connected,
            snap.camera_mount.connected,
            snap.tft_display.connected,
        )
        return snap

    def _probe_motors(self) -> None:
        try:
            gz = self._gpiozero
            self._left_motor = gz.Motor(
                forward=self._pins.motor_left_in1,
                backward=self._pins.motor_left_in2,
                enable=self._pins.motor_left_ena,
                pwm=True,
            )
            self._right_motor = gz.Motor(
                forward=self._pins.motor_right_in3,
                backward=self._pins.motor_right_in4,
                enable=self._pins.motor_right_enb,
                pwm=True,
            )
            self._motors = MotorStatus(connected=True, enabled=self._motors.enabled)
        except Exception as exc:
            logger.debug("[HW] L298N motors not detected: %s", exc)
            self._left_motor = None
            self._right_motor = None
            self._motors = MotorStatus(connected=False, enabled=self._motors.enabled)

    def _probe_ultrasonic(self) -> None:
        try:
            gz = self._gpiozero
            self._ultrasonic_dev = gz.DistanceSensor(
                echo=self._pins.ultrasonic_echo,
                trigger=self._pins.ultrasonic_trig,
                max_distance=3.0,
            )
            try:
                self._ultra_servo = gz.AngularServo(
                    self._pins.ultrasonic_servo, min_angle=0, max_angle=180
                )
                self._ultra_servo.angle = 90
            except Exception:
                self._ultra_servo = None
            self._ultrasonic = UltrasonicStatus(
                connected=True, enabled=self._ultrasonic.enabled, servo_angle=90
            )
        except Exception as exc:
            logger.debug("[HW] HC-SR04 ultrasonic not detected: %s", exc)
            self._ultrasonic_dev = None
            self._ultra_servo = None
            self._ultrasonic = UltrasonicStatus(
                connected=False, enabled=self._ultrasonic.enabled
            )

    def _probe_ldr(self) -> None:
        try:
            gz = self._gpiozero
            self._ldr_dev = gz.DigitalInputDevice(self._pins.ldr_pin, pull_up=False)
            self._ldr = LdrStatus(connected=True, enabled=self._ldr.enabled, level_label="Ready")
        except Exception as exc:
            logger.debug("[HW] LDR sensor not detected: %s", exc)
            self._ldr_dev = None
            self._ldr = LdrStatus(
                connected=False, enabled=self._ldr.enabled, level_label="Not Detected"
            )

    def _probe_camera_mount(self) -> None:
        try:
            gz = self._gpiozero
            self._pan_servo = gz.AngularServo(
                self._pins.camera_pan_servo, min_angle=0, max_angle=180
            )
            self._tilt_servo = gz.AngularServo(
                self._pins.camera_tilt_servo, min_angle=0, max_angle=180
            )
            self._pan_servo.angle = 90
            self._tilt_servo.angle = 90
            self._camera_mount = CameraMountStatus(
                connected=True, enabled=self._camera_mount.enabled, pan_angle=90, tilt_angle=90
            )
        except Exception as exc:
            logger.debug("[HW] 2-axis camera servos not detected: %s", exc)
            self._pan_servo = None
            self._tilt_servo = None
            self._camera_mount = CameraMountStatus(
                connected=False, enabled=self._camera_mount.enabled
            )

    def _probe_tft(self) -> None:
        try:
            import spidev  # type: ignore[import-not-found]

            spi = spidev.SpiDev()
            spi.open(self._pins.tft_spi_bus, self._pins.tft_spi_device)
            spi.max_speed_hz = 24_000_000
            self._spi_dev = spi
            self._tft = TftDisplayStatus(
                connected=True,
                enabled=self._tft.enabled,
                status="Online (240x240)" if self._tft.enabled else "Disabled",
            )
        except Exception as exc:
            logger.debug("[HW] GC9A01 SPI TFT not detected: %s", exc)
            self._spi_dev = None
            self._tft = TftDisplayStatus(
                connected=False,
                enabled=self._tft.enabled,
                status="Not Detected",
            )

    def snapshot(self) -> HardwareSnapshot:
        with self._lock:
            return self._snapshot_unlocked()

    def _snapshot_unlocked(self) -> HardwareSnapshot:
        return HardwareSnapshot(
            motors=self._motors,
            ultrasonic=self._ultrasonic,
            ldr=self._ldr,
            camera_mount=self._camera_mount,
            tft_display=self._tft,
        )

    def _publish_snapshot(self) -> None:
        if self._store is not None:
            self._store.update_hardware(self.snapshot())

    def set_enabled(self, component: str, enabled: bool) -> bool:
        """Toggle a hardware component ON or OFF from the dashboard."""

        key = component.strip().lower()
        with self._lock:
            if key == "motors":
                if not enabled:
                    self._stop_motors_unlocked()
                self._motors = MotorStatus(
                    connected=self._motors.connected,
                    enabled=enabled,
                    direction="stop" if not enabled else self._motors.direction,
                    left_speed=0 if not enabled else self._motors.left_speed,
                    right_speed=0 if not enabled else self._motors.right_speed,
                    moving=False if not enabled else self._motors.moving,
                )
            elif key == "ultrasonic":
                self._ultrasonic = UltrasonicStatus(
                    connected=self._ultrasonic.connected,
                    enabled=enabled,
                    distance_cm=self._ultrasonic.distance_cm if enabled else None,
                    servo_angle=self._ultrasonic.servo_angle,
                    obstacle_detected=self._ultrasonic.obstacle_detected if enabled else False,
                    scan_map=self._ultrasonic.scan_map,
                )
            elif key == "ldr":
                self._ldr = LdrStatus(
                    connected=self._ldr.connected,
                    enabled=enabled,
                    light_percent=self._ldr.light_percent if enabled else None,
                    level_label=(
                        self._ldr.level_label
                        if enabled
                        else ("Disabled" if self._ldr.connected else "Not Detected")
                    ),
                )
            elif key == "camera_mount":
                self._camera_mount = CameraMountStatus(
                    connected=self._camera_mount.connected,
                    enabled=enabled,
                    pan_angle=self._camera_mount.pan_angle,
                    tilt_angle=self._camera_mount.tilt_angle,
                )
            elif key == "tft_display":
                status = (
                    ("Online (240x240)" if enabled else "Disabled")
                    if self._tft.connected
                    else "Not Detected"
                )
                self._tft = TftDisplayStatus(
                    connected=self._tft.connected,
                    enabled=enabled,
                    status=status,
                )
            else:
                return False

        self._publish_snapshot()
        if self._store is not None:
            from body.state.store import LogStatus

            self._store.add_log(
                "HARDWARE",
                f"{key} switched {'ON' if enabled else 'OFF'}",
                status=LogStatus.INFO,
            )
        return True

    def move(self, direction: str, speed: int = 65, duration_s: float = 1.0) -> str:
        """Drive L298N 2WD motors safely with an automatic stop timer."""

        direction = direction.strip().lower()
        speed = max(20, min(100, int(speed)))
        duration_s = max(0.2, min(5.0, float(duration_s)))

        with self._lock:
            if not self._motors.enabled:
                return "2WD motors are switched OFF in the dashboard."
            if direction == "stop":
                self._stop_motors_unlocked()
                msg = "Stopped 2WD motors."
            elif not self._motors.connected:
                return (
                    f"L298N 2WD motor driver is not connected on this device "
                    f"(requested {direction} at {speed}%)."
                )
            else:
                self._cancel_stop_timer_unlocked()
                duty = speed / 100.0
                left_spd, right_spd = self._apply_motor_direction(direction, duty)
                self._motors = MotorStatus(
                    connected=True,
                    enabled=True,
                    direction=direction,
                    left_speed=left_spd,
                    right_speed=right_spd,
                    moving=True,
                )
                self._stop_timer = threading.Timer(duration_s, self.stop_motors)
                self._stop_timer.daemon = True
                self._stop_timer.start()
                msg = f"Moved {direction} at {speed}% for {duration_s:.1f}s."

        self._publish_snapshot()
        return msg

    def stop_motors(self) -> None:
        with self._lock:
            self._stop_motors_unlocked()
        self._publish_snapshot()

    def _stop_motors_unlocked(self) -> None:
        self._cancel_stop_timer_unlocked()
        if self._left_motor is not None:
            try:
                self._left_motor.stop()
            except Exception:
                pass
        if self._right_motor is not None:
            try:
                self._right_motor.stop()
            except Exception:
                pass
        self._motors = MotorStatus(
            connected=self._motors.connected,
            enabled=self._motors.enabled,
            direction="stop",
            left_speed=0,
            right_speed=0,
            moving=False,
        )

    def _cancel_stop_timer_unlocked(self) -> None:
        if self._stop_timer is not None:
            self._stop_timer.cancel()
            self._stop_timer = None

    def _apply_motor_direction(self, direction: str, duty: float) -> tuple[int, int]:
        pct = int(round(duty * 100))
        if self._left_motor is None or self._right_motor is None:
            return 0, 0
        if direction == "forward":
            self._left_motor.forward(duty)
            self._right_motor.forward(duty)
            return pct, pct
        if direction == "backward":
            self._left_motor.backward(duty)
            self._right_motor.backward(duty)
            return -pct, -pct
        if direction == "left":
            self._left_motor.backward(duty)
            self._right_motor.forward(duty)
            return -pct, pct
        if direction == "right":
            self._left_motor.forward(duty)
            self._right_motor.backward(duty)
            return pct, -pct
        self._left_motor.stop()
        self._right_motor.stop()
        return 0, 0

    def scan_obstacles(self, mode: str = "sweep", angle: int = 90) -> str:
        """Measure ultrasonic distance at center, one angle, or a 3-point sweep."""

        with self._lock:
            if not self._ultrasonic.enabled:
                return "Ultrasonic scanner is switched OFF in the dashboard."
            if not self._ultrasonic.connected or self._ultrasonic_dev is None:
                return "Ultrasonic sensor (HC-SR04) is not connected on this device."

            angles = (
                _SWEEP_ANGLES
                if mode == "sweep"
                else (90,)
                if mode == "front"
                else (max(0, min(180, int(angle))),)
            )
            results: list[tuple[int, float | None]] = []
            for deg in angles:
                if self._ultra_servo is not None:
                    try:
                        self._ultra_servo.angle = deg
                        time.sleep(0.18)
                    except Exception:
                        pass
                dist = self._read_ultrasonic_cm_unlocked()
                results.append((deg, dist))

            # Return to center after sweep
            if mode == "sweep" and self._ultra_servo is not None:
                try:
                    self._ultra_servo.angle = 90
                except Exception:
                    pass

            valid = [d for _, d in results if d is not None]
            center = next((d for a, d in results if a == 90), valid[0] if valid else None)
            obstacle = any(d < _OBSTACLE_THRESHOLD_CM for d in valid)
            self._ultrasonic = UltrasonicStatus(
                connected=True,
                enabled=True,
                distance_cm=center,
                servo_angle=90 if mode == "sweep" else angles[-1],
                obstacle_detected=obstacle,
                scan_map=tuple(results),
            )

        self._publish_snapshot()
        parts = [
            f"{deg}deg={f'{d:.1f}cm' if d is not None else 'clear'}" for deg, d in results
        ]
        status = "OBSTACLE NEARBY" if obstacle else "path looks clear"
        return f"Ultrasonic scan ({mode}): {', '.join(parts)} ({status})."

    def _read_ultrasonic_cm_unlocked(self) -> float | None:
        if self._ultrasonic_dev is None:
            return None
        try:
            meters = float(self._ultrasonic_dev.distance)
            return round(meters * 100.0, 1)
        except Exception:
            return None

    def read_ldr_once(self) -> LdrStatus:
        with self._lock:
            if not self._ldr.enabled or not self._ldr.connected or self._ldr_dev is None:
                return self._ldr
            try:
                # Digital LDR modules typically output LOW (0) in bright light, HIGH (1) in dark
                is_dark = bool(self._ldr_dev.value)
                pct = 15 if is_dark else 85
                label = "Dark" if is_dark else "Bright"
                self._ldr = LdrStatus(
                    connected=True, enabled=True, light_percent=pct, level_label=label
                )
            except Exception:
                pass
            return self._ldr

    def move_camera(self, pan: int = 90, tilt: int = 90) -> str:
        """Position the 2-axis FPV camera mount (pan & tilt SG90 servos)."""

        pan = max(0, min(180, int(pan)))
        tilt = max(0, min(180, int(tilt)))
        with self._lock:
            if not self._camera_mount.enabled:
                return "2-axis camera mount servos are switched OFF in the dashboard."
            if not self._camera_mount.connected:
                return (
                    f"2-axis FPV camera servos are not connected on this device "
                    f"(requested pan={pan}, tilt={tilt})."
                )
            if self._pan_servo is not None:
                try:
                    self._pan_servo.angle = pan
                except Exception:
                    pass
            if self._tilt_servo is not None:
                try:
                    self._tilt_servo.angle = tilt
                except Exception:
                    pass
            self._camera_mount = CameraMountStatus(
                connected=True, enabled=True, pan_angle=pan, tilt_angle=tilt
            )
        self._publish_snapshot()
        return f"Moved camera mount to pan={pan} deg, tilt={tilt} deg."

    def read_all_sensors(self) -> str:
        """Poll sensors and return a concise text report for the LLM."""

        self.poll_once()
        snap = self.snapshot()
        u = snap.ultrasonic
        ldr = snap.ldr
        m = snap.motors
        cam = snap.camera_mount
        tft = snap.tft_display

        u_txt = (
            f"{u.distance_cm:.1f} cm at {u.servo_angle}deg"
            if (u.connected and u.enabled and u.distance_cm is not None)
            else ("OFF" if not u.enabled else "Not Connected")
        )
        ldr_txt = (
            f"{ldr.level_label} ({ldr.light_percent}%)"
            if (ldr.connected and ldr.enabled and ldr.light_percent is not None)
            else ("OFF" if not ldr.enabled else "Not Connected")
        )
        m_txt = (
            f"{m.direction} (L:{m.left_speed}% R:{m.right_speed}%)"
            if (m.connected and m.enabled)
            else ("OFF" if not m.enabled else "Not Connected")
        )
        cam_txt = (
            f"pan={cam.pan_angle}deg tilt={cam.tilt_angle}deg"
            if (cam.connected and cam.enabled)
            else ("OFF" if not cam.enabled else "Not Connected")
        )
        return (
            f"Ultrasonic: {u_txt}; LDR Light: {ldr_txt}; 2WD Motors: {m_txt}; "
            f"Camera Servos: {cam_txt}; GC9A01 TFT: {tft.status}."
        )

    def poll_once(self) -> HardwareSnapshot:
        """Sample connected & enabled sensors and publish to RobotStateStore."""

        with self._lock:
            if self._ultrasonic.connected and self._ultrasonic.enabled:
                dist = self._read_ultrasonic_cm_unlocked()
                self._ultrasonic = UltrasonicStatus(
                    connected=True,
                    enabled=True,
                    distance_cm=dist,
                    servo_angle=self._ultrasonic.servo_angle,
                    obstacle_detected=(dist is not None and dist < _OBSTACLE_THRESHOLD_CM),
                    scan_map=self._ultrasonic.scan_map,
                )
        self.read_ldr_once()
        self._publish_snapshot()
        return self.snapshot()

    def run(self, stop: threading.Event) -> None:
        """Background sensor polling loop."""

        while not stop.is_set():
            try:
                self.poll_once()
            except Exception as exc:
                logger.debug("[HW] sensor poll error: %s", exc)
            stop.wait(self._poll_interval)

    def close(self) -> None:
        self.stop_motors()
        for dev in (
            self._left_motor,
            self._right_motor,
            self._ultrasonic_dev,
            self._ultra_servo,
            self._ldr_dev,
            self._pan_servo,
            self._tilt_servo,
            self._spi_dev,
        ):
            if dev is not None:
                try:
                    dev.close()
                except Exception:
                    pass
