"""Tests for BODY's safe CommandRunner."""

from body.system.commands import CommandRunner


def test_command_runner_blocks_dangerous_commands() -> None:
    runner = CommandRunner(enabled=True, safe_mode=True)
    result = runner.run("sudo rm -rf /")
    assert result.ok is False
    assert result.blocked is True
    assert "Blocked" in result.output


def test_command_runner_respects_disabled_flag() -> None:
    runner = CommandRunner(enabled=False)
    result = runner.run("uptime")
    assert result.ok is False
    assert result.blocked is True
    assert "disabled" in result.output.lower()


def test_command_runner_handles_missing_binary_gracefully() -> None:
    # `vcgencmd` is Raspberry Pi-only and not present on Windows.
    runner = CommandRunner(enabled=True, safe_mode=True)
    result = runner.run("vcgencmd measure_temp")
    # Either runs on a real Pi (exit 0) or reports not installed (exit 127).
    assert result.exit_code in (0, 127)
    assert result.output
