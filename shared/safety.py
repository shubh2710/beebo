"""Safety guard for running shell/system commands on Raspberry Pi (and desktop).

Enforced on BOTH BRAIN (before asking BODY) and BODY (before executing) for defense in depth.
Blocks shell metacharacters, destructive/privilege commands, and sensitive system paths.
"""

from __future__ import annotations

import os
import shlex

MAX_COMMAND_LENGTH = 200

# Shell operators that allow command chaining, piping, substitution, or redirection.
_FORBIDDEN_OPERATORS = (";", "&&", "||", "|", "`", "$(", "${", ">", "<", "\n", "\r", "&")

# Critical/destructive commands that are ALWAYS blocked, even if safe_mode is relaxed.
BLOCKED_COMMANDS: frozenset[str] = frozenset(
    {
        # Privilege escalation & user/auth management
        "sudo",
        "su",
        "doas",
        "pkexec",
        "passwd",
        "chpasswd",
        "useradd",
        "userdel",
        "usermod",
        "groupadd",
        "groupdel",
        "visudo",
        # Filesystem destruction & disk partitioning
        "rm",
        "rmdir",
        "unlink",
        "shred",
        "wipefs",
        "mkfs",
        "mke2fs",
        "fdisk",
        "sfdisk",
        "cfdisk",
        "parted",
        "dd",
        "format",
        "del",
        "erase",
        "rd",
        "mv",
        "cp",
        "truncate",
        # Power, boot, kernel, mounts, services
        "shutdown",
        "reboot",
        "poweroff",
        "halt",
        "init",
        "telinit",
        "systemctl",
        "service",
        "insmod",
        "rmmod",
        "modprobe",
        "mount",
        "umount",
        "chroot",
        "sysctl",
        "raspi-config",
        "rpi-update",
        # Permissions & ownership
        "chmod",
        "chown",
        "chgrp",
        "chattr",
        "setfacl",
        # Process control
        "kill",
        "killall",
        "pkill",
        # Package managers & network mutation / remote transfer
        "apt",
        "apt-get",
        "dpkg",
        "pip",
        "pip3",
        "npm",
        "iptables",
        "ip6tables",
        "nft",
        "ufw",
        "curl",
        "wget",
        "nc",
        "ncat",
        "netcat",
        "ssh",
        "scp",
        "rsync",
        "ftp",
        "sftp",
        # Shells and script interpreters (prevent bypassing command checks)
        "sh",
        "bash",
        "dash",
        "zsh",
        "fish",
        "csh",
        "ksh",
        "cmd",
        "cmd.exe",
        "powershell",
        "powershell.exe",
        "pwsh",
        "python",
        "python3",
        "perl",
        "ruby",
        "node",
        "eval",
        "exec",
        "xargs",
        "crontab",
    }
)

# Read-only / diagnostic commands allowed in safe_mode (default).
ALLOWED_COMMANDS: frozenset[str] = frozenset(
    {
        "vcgencmd",
        "uptime",
        "df",
        "free",
        "uname",
        "hostname",
        "whoami",
        "date",
        "cal",
        "ls",
        "pwd",
        "lscpu",
        "lsusb",
        "lsblk",
        "ip",
        "ifconfig",
        "iwgetid",
        "iwconfig",
        "ping",
        "cat",
        "head",
        "tail",
        "wc",
        "du",
        "ps",
        "amixer",
        "echo",
        "sensors",
        "pinout",
        "findmnt",
        "nproc",
        "arch",
        "lsb_release",
        "which",
        "id",
    }
)

# Sensitive paths that must never be accessed even by read-only commands like cat/head/tail.
_FORBIDDEN_PATH_FRAGMENTS = (
    "/etc/shadow",
    "/etc/gshadow",
    "/etc/sudoers",
    "/etc/passwd",
    "/boot",
    "/dev/",
    "/proc/sys",
    "/root",
    ".ssh",
    ".env",
)


def validate_command(command: str, safe_mode: bool = True) -> tuple[bool, str]:
    """Check whether `command` is safe to run. Returns (allowed, reason)."""

    cleaned = (command or "").strip()
    if not cleaned:
        return False, "Command is empty."
    if len(cleaned) > MAX_COMMAND_LENGTH:
        return False, f"Command is too long (max {MAX_COMMAND_LENGTH} characters)."

    for op in _FORBIDDEN_OPERATORS:
        if op in cleaned:
            return False, f"Shell operator '{op}' is not allowed for safety."

    try:
        tokens = shlex.split(cleaned)
    except ValueError as exc:
        return False, f"Invalid command syntax: {exc}"

    if not tokens:
        return False, "Command is empty."

    binary = os.path.basename(tokens[0]).lower()
    if binary in BLOCKED_COMMANDS or binary.startswith("mkfs."):
        return False, f"Command '{binary}' is blocked for Raspberry Pi safety."

    lowered_args = [tok.lower() for tok in tokens[1:]]
    for arg in lowered_args:
        for fragment in _FORBIDDEN_PATH_FRAGMENTS:
            if fragment in arg:
                return False, f"Access to sensitive path '{fragment}' is blocked for safety."

    if safe_mode and binary not in ALLOWED_COMMANDS:
        return (
            False,
            f"Command '{binary}' is not in the safe allowlist. "
            "Only safe read-only and diagnostic commands are allowed.",
        )

    # Extra guard: `ping` without a count flag runs forever on Linux.
    if binary == "ping" and not any(a in ("-c", "-n") for a in lowered_args):
        return False, "Use 'ping -c 3 <host>' so ping stops automatically."

    # Extra guard: `ip` must be read-only (no `ip addr add/del`, `ip link set`, `ip route del`).
    if binary == "ip" and any(
        w in lowered_args for w in ("add", "del", "delete", "set", "flush", "replace", "change")
    ):
        return False, "Only read-only 'ip' queries are allowed."

    return True, "ok"
