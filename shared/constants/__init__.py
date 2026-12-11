"""Project-wide constants."""

APP_NAME = "BEEBO"
APP_VERSION = "1.0.0"

SERVICE_BRAIN = "beebo-brain"
SERVICE_BODY = "beebo-body"

API_V1_PREFIX = "/api/v1"

# Actions BRAIN can request from BODY during an agentic chat turn.
ACTION_CAPTURE_IMAGE = "capture_image"
ACTION_RUN_COMMAND = "run_command"
ACTION_MOVE_ROBOT = "move_robot"
ACTION_SCAN_OBSTACLES = "scan_obstacles"
ACTION_READ_SENSORS = "read_sensors"
ACTION_MOVE_CAMERA = "move_camera"
