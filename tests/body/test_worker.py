"""Look worker with a fake camera and fake BRAIN; checks skipping, backoff and the board."""

import threading

import numpy as np

from body.camera.capture import CameraError
from body.communication.board import ReactionBoard
from body.communication.brain_client import LookResult, LookStatus
from body.communication.worker import MAX_BACKOFF_SECONDS, LookSettings, LookWorker
from shared.schemas.health import HealthResponse
from shared.schemas.reaction import Expression, Reaction
from shared.schemas.vision import Observation

_SETTINGS = LookSettings(
    periodic_enabled=True,
    interval_seconds=1.0,
    health_interval_seconds=1.0,
    max_idle_seconds=30.0,
    change_threshold=8.0,
    upload_max_width=320,
    jpeg_quality=70,
)
_NO_PERIODIC = LookSettings(
    periodic_enabled=False,
    interval_seconds=1.0,
    health_interval_seconds=10.0,
    max_idle_seconds=30.0,
    change_threshold=8.0,
    upload_max_width=320,
    jpeg_quality=70,
)
_HAPPY = Reaction(expression=Expression.HAPPY, reason="A person is here.")


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class FakeCamera:
    def __init__(self, value: int = 100) -> None:
        self.value = value

    def read(self) -> np.ndarray | None:
        return np.full((240, 320, 3), self.value, dtype=np.uint8)

    def close(self) -> None:
        pass


class FakeBrain:
    def __init__(self, result: LookResult) -> None:
        self.result = result
        self.sent: list[bytes] = []
        self.healthy = True

    def health(self) -> HealthResponse | None:
        if not self.healthy:
            return None
        return HealthResponse(service="beebo-brain", version="1.0.0")

    def analyze(self, jpeg: bytes) -> LookResult:
        self.sent.append(jpeg)
        return self.result


def _worker(brain: FakeBrain, camera: FakeCamera | None, clock: FakeClock):
    board = ReactionBoard()
    opener = (lambda: camera) if camera is not None else None
    worker = LookWorker(brain, board, _SETTINGS, opener, clock=clock)
    worker.start_camera()
    return worker, board


def test_success_publishes_reaction() -> None:
    brain = FakeBrain(LookResult(LookStatus.OK, reaction=_HAPPY))
    worker, board = _worker(brain, FakeCamera(), FakeClock())
    worker.step()
    assert len(brain.sent) == 1
    assert brain.sent[0].startswith(b"\xff\xd8\xff")
    assert board.online
    assert board.expression() == Expression.HAPPY


def test_unchanged_view_is_skipped_until_idle_limit() -> None:
    brain = FakeBrain(LookResult(LookStatus.OK, reaction=_HAPPY))
    clock = FakeClock()
    camera = FakeCamera()
    worker, _board = _worker(brain, camera, clock)
    worker.step()
    clock.now += 5
    worker.step()
    assert len(brain.sent) == 1
    camera.value = 200
    worker.step()
    assert len(brain.sent) == 2
    clock.now += 31
    worker.step()
    assert len(brain.sent) == 3


def test_offline_brain_backs_off_and_eyes_get_sleepy() -> None:
    brain = FakeBrain(LookResult(LookStatus.OFFLINE, error="refused"))
    worker, board = _worker(brain, FakeCamera(), FakeClock())
    board.publish(_HAPPY)
    for _ in range(10):
        worker.step()
    assert not board.online
    assert board.expression() == Expression.SLEEPY
    assert worker.next_delay() == MAX_BACKOFF_SECONDS


def test_failed_frame_is_retried_next_time() -> None:
    brain = FakeBrain(LookResult(LookStatus.FAILED, error="Could not reach Ollama."))
    clock = FakeClock()
    worker, board = _worker(brain, FakeCamera(), clock)
    worker.step()
    clock.now += 1
    worker.step()
    assert len(brain.sent) == 2
    assert board.online
    assert worker.next_delay() > _SETTINGS.interval_seconds


def test_busy_does_not_count_as_failure() -> None:
    brain = FakeBrain(LookResult(LookStatus.BUSY))
    worker, _board = _worker(brain, FakeCamera(), FakeClock())
    worker.step()
    assert worker.next_delay() == _SETTINGS.interval_seconds


def test_without_camera_only_health_is_checked() -> None:
    brain = FakeBrain(LookResult(LookStatus.OK, reaction=_HAPPY))
    worker, board = _worker(brain, None, FakeClock())
    worker.step()
    assert board.online
    assert board.expression() == Expression.NEUTRAL
    brain.healthy = False
    worker.step()
    assert not board.online
    assert brain.sent == []


def test_success_with_observation_makes_beebo_talk() -> None:
    class RecordingTalker:
        def __init__(self) -> None:
            self.calls: list[tuple[Observation, Reaction]] = []

        def maybe_say(self, observation: Observation, reaction: Reaction) -> bool:
            self.calls.append((observation, reaction))
            return True

    observation = Observation(description="A desk.", objects=["desk"], scene="indoor")
    brain = FakeBrain(LookResult(LookStatus.OK, reaction=_HAPPY, observation=observation))
    talker = RecordingTalker()
    worker = LookWorker(
        brain,
        ReactionBoard(),
        _SETTINGS,
        lambda: FakeCamera(),
        clock=FakeClock(),
        talker=talker,  # type: ignore[arg-type]
    )
    worker.start_camera()
    worker.step()
    assert talker.calls == [(observation, _HAPPY)]


def test_camera_that_fails_to_open_falls_back_to_health_checks() -> None:
    def broken_camera() -> FakeCamera:
        raise CameraError("Could not open camera 0.")

    brain = FakeBrain(LookResult(LookStatus.OK, reaction=_HAPPY))
    worker = LookWorker(brain, ReactionBoard(), _SETTINGS, broken_camera, clock=FakeClock())
    worker.start_camera()
    worker.step()
    assert brain.sent == []


def test_run_opens_and_closes_the_camera() -> None:
    class TrackingCamera(FakeCamera):
        closed = False

        def close(self) -> None:
            self.closed = True

    camera = TrackingCamera()
    brain = FakeBrain(LookResult(LookStatus.OK, reaction=_HAPPY))
    worker = LookWorker(brain, ReactionBoard(), _SETTINGS, lambda: camera, clock=FakeClock())
    stop = threading.Event()
    thread = threading.Thread(target=worker.run, args=(stop,))
    thread.start()
    stop.set()
    thread.join(timeout=3)
    assert camera.closed


def test_default_sends_no_photos_on_a_timer() -> None:
    brain = FakeBrain(LookResult(LookStatus.OK, reaction=_HAPPY))
    worker = LookWorker(brain, ReactionBoard(), _NO_PERIODIC, lambda: FakeCamera(), FakeClock())
    worker.start_camera()
    for _ in range(5):
        worker.step()
    assert brain.sent == []
    assert worker.next_delay() == _NO_PERIODIC.health_interval_seconds


def test_capture_jpeg_takes_one_photo_on_demand() -> None:
    worker = LookWorker(
        FakeBrain(LookResult(LookStatus.OK, reaction=_HAPPY)),
        ReactionBoard(),
        _NO_PERIODIC,
        lambda: FakeCamera(),
        FakeClock(),
    )
    assert worker.capture_jpeg() is None
    worker.start_camera()
    assert worker.camera_ready()
    jpeg = worker.capture_jpeg()
    assert jpeg is not None
    assert jpeg.startswith(b"\xff\xd8\xff")


def test_run_stops_when_event_is_set() -> None:
    brain = FakeBrain(LookResult(LookStatus.OK, reaction=_HAPPY))
    worker, _board = _worker(brain, None, FakeClock())
    stop = threading.Event()
    thread = threading.Thread(target=worker.run, args=(stop,))
    thread.start()
    stop.set()
    thread.join(timeout=3)
    assert not thread.is_alive()
