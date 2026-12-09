"""Safe command execution on BODY (Raspberry Pi / Linux / desktop).

Every command is checked by `shared.safety.validate_command` before execution and runs with
`shell=False`, a hard timeout, and truncated output so it can never harm the Raspberry Pi
or hang BEEBO.
"""

from __future__ import annotations

import logging
import shlex
import subprocess
from dataclasses import dataclass

from shared.safety import validate_command

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CommandResult:
    ok: bool
    output: str
    exit_code: int
    blocked: bool = False


class CommandRunner:
    """Executes safe read-only / diagnostic commands when enabled."""

    def __init__(
        self,
        enabled: bool = True,
        safe_mode: bool = True,
        timeout_seconds: float = 10.0,
        max_output_chars: int = 1500,
    ) -> None:
        self._enabled = enabled
        self._safe_mode = safe_mode
        self._timeout_seconds = timeout_seconds
        self._max_output_chars = max_output_chars

    @property
    def enabled(self) -> bool:
        return self._enabled

    def run(self, command: str) -> CommandResult:
        if not self._enabled:
            return CommandResult(
                ok=False,
                output="Command execution is disabled on this device.",
                exit_code=-1,
                blocked=True,
            )

        allowed, reason = validate_command(command, safe_mode=self._safe_mode)
        if not allowed:
            logger.warning("[CMD] blocked %r: %s", command, reason)
            return CommandResult(ok=False, output=f"Blocked: {reason}", exit_code=-1, blocked=True)

        tokens = shlex.split(command.strip())
        logger.info("[CMD] running: %s", command.strip())
        try:
            proc = subprocess.run(
                tokens,
                shell=False,
                capture_output=True,
                text=True,
                timeout=self._timeout_seconds,
                check=False,
            )
        except FileNotFoundError:
            msg = f"Command '{tokens[0]}' is not installed on this device."
            logger.info("[CMD] not found: %s", tokens[0])
            return CommandResult(ok=False, output=msg, exit_code=127)
        except subprocess.TimeoutExpired:
            msg = f"Command timed out after {self._timeout_seconds:g} seconds."
            logger.warning("[CMD] timeout: %s", command.strip())
            return CommandResult(ok=False, output=msg, exit_code=124)
        except OSError as exc:
            logger.warning("[CMD] failed: %s", exc)
            return CommandResult(ok=False, output=f"Command failed: {exc}", exit_code=1)

        combined = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()
        if stderr:
            combined = f"{combined}\n{stderr}".strip() if combined else stderr
        if not combined:
            combined = "(no output)"
        if len(combined) > self._max_output_chars:
            combined = combined[: self._max_output_chars] + "...(truncated)"

        logger.debug("[CMD] exit=%d output=%r", proc.returncode, combined[:300])
        return CommandResult(ok=proc.returncode == 0, output=combined, exit_code=proc.returncode)
