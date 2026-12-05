from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class SandboxResult:
    ok: bool
    engine: str  # "docker-network-none" | "isolated-audit-vm"
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float
    mounted_files: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "engine": self.engine,
            "exit_code": self.exit_code,
            "stdout": self.stdout[:4000],
            "stderr": self.stderr[:2000],
            "duration_ms": self.duration_ms,
            "mounted_files": self.mounted_files,
        }


def _build_audit_bootstrap_code(workdir: Path) -> str:
    """CPython kernel audit-hook jail blocking all network syscalls and paths outside workdir."""
    workdir_norm = os.path.normcase(os.path.abspath(str(workdir)))
    workdir_prefix = workdir_norm.rstrip("\\/") + os.sep

    stdlib_dir = os.path.normcase(os.path.abspath(str(Path(sys.base_prefix) / "Lib")))
    dlls_dir = os.path.normcase(os.path.abspath(str(Path(sys.base_prefix) / "DLLs")))
    venv_lib_dir = os.path.normcase(os.path.abspath(str(Path(sys.prefix) / "Lib")))
    base_dir = os.path.normcase(os.path.abspath(str(Path(sys.base_prefix))))
    venv_dir = os.path.normcase(os.path.abspath(str(Path(sys.prefix))))
    zip_path = os.path.normcase(
        os.path.abspath(
            str(Path(sys.base_prefix) / f"python{sys.version_info.major}{sys.version_info.minor}.zip")
        )
    )

    readonly_exact = (stdlib_dir, dlls_dir, venv_lib_dir, base_dir, venv_dir, zip_path)
    readonly_prefixes = (stdlib_dir + os.sep, dlls_dir + os.sep, venv_lib_dir + os.sep)

    return f"""import builtins, collections, csv, datetime, encodings.utf_8, json, math, os, pathlib, re, socket, statistics, sys, urllib.request

_WORKDIR_NORM = {workdir_norm!r}
_WORKDIR_PREFIX = {workdir_prefix!r}
_READONLY_EXACT = {readonly_exact!r}
_READONLY_PREFIXES = {readonly_prefixes!r}

os.environ.clear()
os.environ["HOME"] = _WORKDIR_NORM
os.environ["USERPROFILE"] = _WORKDIR_NORM
os.environ["TMPDIR"] = _WORKDIR_NORM
os.environ["TEMP"] = _WORKDIR_NORM
os.environ["TMP"] = _WORKDIR_NORM

def _sandbox_audit_hook(event, args):
    if event.startswith(("socket.", "urllib.", "http.", "ftplib.", "smtplib.", "poplib.", "imaplib.", "telnetlib.")):
        raise PermissionError(f"SANDBOX_NETWORK_BLOCKED: network disabled (--network=none) on event '{{event}}'")
    if event in ("subprocess.Popen", "os.system", "os.spawn", "os.exec", "os.fork", "os.putenv", "ctypes.dlopen", "winreg.OpenKey"):
        raise PermissionError(f"SANDBOX_PROCESS_BLOCKED: host process/registry access denied on '{{event}}'")
    if event in ("open", "os.listdir", "os.scandir", "os.mkdir", "os.remove", "os.unlink", "os.rename", "os.replace", "os.rmdir", "os.chdir", "os.stat"):
        raw = args[0] if args else ""
        if isinstance(raw, int):
            if raw in (0, 1, 2):
                return
            raise PermissionError("SANDBOX_FD_BLOCKED: raw file descriptor denied")
        try:
            norm = os.path.normcase(os.path.abspath(os.fspath(raw)))
        except Exception:
            raise PermissionError("SANDBOX_PATH_INVALID")
        if norm == _WORKDIR_NORM or norm.startswith(_WORKDIR_PREFIX):
            return
        if event in ("open", "os.stat", "os.listdir", "os.scandir"):
            is_read = True
            if event == "open" and len(args) >= 2 and args[1] is not None:
                m_str = str(args[1])
                if any(ch in m_str for ch in ("w", "a", "+", "x")):
                    is_read = False
            if is_read and (norm in _READONLY_EXACT or norm.startswith(_READONLY_PREFIXES)):
                return
        raise PermissionError(f"SANDBOX_FS_BLOCKED: path '{{raw}}' is outside mounted /workspace")

sys.addaudithook(_sandbox_audit_hook)
with builtins.open("_user_task.py", "rb") as _uf:
    _code_obj = builtins.compile(_uf.read(), "_user_task.py", "exec")
exec(_code_obj, {{"__name__": "__main__", "__file__": "_user_task.py"}})
"""


class CodeSandbox:
    """Network-isolated code sandbox mounting ONLY a single ephemeral workdir."""

    def __init__(
        self,
        data_dir: Path,
        skills_root: Path | None = None,
        timeout_seconds: float = 20.0,
        docker_image: str = "python:3.12-slim",
    ) -> None:
        self.data_dir = data_dir
        self.skills_root = skills_root
        self.timeout_seconds = timeout_seconds
        self.docker_image = docker_image
        self._docker_ready: bool | None = None

    def _is_docker_available(self) -> bool:
        if self._docker_ready is not None:
            return self._docker_ready
        docker_bin = shutil.which("docker")
        if not docker_bin:
            self._docker_ready = False
            return False
        try:
            info = subprocess.run(
                [docker_bin, "image", "inspect", self.docker_image],
                capture_output=True,
                text=True,
                timeout=4.0,
            )
            self._docker_ready = info.returncode == 0
        except Exception:
            self._docker_ready = False
        return self._docker_ready

    def _stage_allowed_files(self, workdir: Path, mount_files: list[str] | None) -> list[str]:
        staged: list[str] = []
        safe_data_allowlist = {"catalog.csv"}

        for req in mount_files or ["catalog.csv"]:
            clean = req.strip()
            if clean.startswith("skill:") and self.skills_root is not None:
                rel = clean[6:]
                parts = rel.split("/", 1)
                if len(parts) == 2:
                    candidate = (
                        self.skills_root / Path(parts[0]).name / "scripts" / Path(parts[1]).name
                    ).resolve()
                    if candidate.is_file():
                        shutil.copy2(candidate, workdir / candidate.name)
                        staged.append(candidate.name)
            else:
                fname = Path(clean).name
                if fname in safe_data_allowlist:
                    src = (self.data_dir / fname).resolve()
                    if src.is_file():
                        shutil.copy2(src, workdir / fname)
                        staged.append(fname)
        return staged

    def execute_python(
        self,
        code: str,
        mount_files: list[str] | None = None,
    ) -> SandboxResult:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="desk_sbx_") as tmp:
            workdir = Path(tmp).resolve()
            staged = self._stage_allowed_files(workdir, mount_files)
            user_script = workdir / "_user_task.py"
            user_script.write_text(code, encoding="utf-8")

            if self._is_docker_available():
                cmd = [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "--read-only",
                    "--tmpfs",
                    "/tmp:rw,noexec,nosuid,size=64m",
                    "--memory",
                    "256m",
                    "--cpus",
                    "0.5",
                    "--pids-limit",
                    "64",
                    "--security-opt",
                    "no-new-privileges",
                    "-e",
                    "HOME=/workspace",
                    "-v",
                    f"{workdir}:/workspace:rw",
                    "-w",
                    "/workspace",
                    self.docker_image,
                    "python",
                    "-I",
                    "/workspace/_user_task.py",
                ]
                engine = "docker-network-none"
                env = dict(os.environ)
            else:
                boot_file = workdir / "_sandbox_boot.py"
                boot_file.write_text(_build_audit_bootstrap_code(workdir), encoding="utf-8")
                cmd = [sys.executable, "-I", str(boot_file)]
                engine = "isolated-audit-vm"
                env = {
                    "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
                    "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
                    "HOME": str(workdir),
                    "USERPROFILE": str(workdir),
                    "PYTHONIOENCODING": "utf-8",
                }

            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(workdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_seconds,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return SandboxResult(
                    ok=(proc.returncode == 0),
                    engine=engine,
                    exit_code=proc.returncode,
                    stdout=proc.stdout.strip(),
                    stderr=proc.stderr.strip(),
                    duration_ms=elapsed_ms,
                    mounted_files=staged,
                )
            except subprocess.TimeoutExpired:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return SandboxResult(
                    ok=False,
                    engine=engine,
                    exit_code=124,
                    stdout="",
                    stderr=f"SANDBOX_TIMEOUT: execution exceeded {self.timeout_seconds}s.",
                    duration_ms=elapsed_ms,
                    mounted_files=staged,
                )