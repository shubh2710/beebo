"""BCM GPIO / SPI pin configuration for BEEBO's Raspberry Pi hardware."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HardwarePinConfig:
    """Default Raspberry Pi 4 BCM pin mapping (all configurable via .env if needed)."""

    # L298N H-Bridge 2WD Motor Driver
    motor_left_in1: int = 17
    motor_left_in2: int = 27
    motor_left_ena: int = 12
    motor_right_in3: int = 22
    motor_right_in4: int = 23
    motor_right_enb: int = 13

    # HC-SR04 Ultrasonic Sensor + Scanning SG90 Servo
    ultrasonic_trig: int = 5
    ultrasonic_echo: int = 6
    ultrasonic_servo: int = 18

    # 5mm LDR (Light Dependent Resistor) digital / comparator input pin
    ldr_pin: int = 24

    # 2-Axis FPV Camera Mount (2x SG90 Servos)
    camera_pan_servo: int = 19
    camera_tilt_servo: int = 26

    # 240x240 IPS GC9A01 Round TFT Display (SPI0 CE0)
    tft_spi_bus: int = 0
    tft_spi_device: int = 0
    tft_dc_pin: int = 25
    tft_rst_pin: int = 20
    tft_bl_pin: int = 16
