"""Loopback-only local dashboard API and static file server."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
PORT = int(os.environ.get("GPT_WEB_PORT", "8765"))
PYTHON = sys.executable
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def inside_workspace(raw: str | None, *, must_exist: bool = True) -> Path:
    if not raw:
        raise ValueError("Path is required")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    try:
        path.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError("Choose a path inside this project workspace") from exc
    if must_exist and not path.exists():
        raise ValueError(f"Path does not exist: {path.relative_to(ROOT)}")
    return path


def scan_files(relative: str = "") -> dict:
    directory = inside_workspace(relative or ".")
    if not directory.is_dir():
        raise ValueError("Selected path is not a directory")
    dirs, files = [], []
    for child in sorted(directory.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower())):
        if child.name.startswith(".") and child.name not in {".venv"}:
            continue
        if child.is_dir():
            dirs.append({"name": child.name, "path": str(child.relative_to(ROOT)), "kind": "directory"})
        elif child.suffix.lower() in {".jsonl", ".ndjson", ".txt", ".text", ".pt", ".pth", ".bin"}:
            files.append({"name": child.name, "path": str(child.relative_to(ROOT)), "kind": child.suffix.lower(), "bytes": child.stat().st_size})
    return {"path": str(directory.relative_to(ROOT)), "directories": dirs, "files": files}


def workspace_relative_path(path: Path) -> str:
    """Return a portable path relative to project root for CLI artifacts/config."""
    return str(path.resolve().relative_to(ROOT.resolve()))


def run_process(command: list[str], cwd: Path, job_id: str, timeout: int | None = None) -> None:
    with JOBS_LOCK:
        JOBS[job_id].update(status="running", started=True)
    try:
        process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        with JOBS_LOCK:
            JOBS[job_id]["pid"] = process.pid
        assert process.stdout is not None
        for raw_line in process.stdout:
            line = raw_line.rstrip("\r\n")
            with JOBS_LOCK:
                job = JOBS[job_id]
                job["output"] = (job["output"] + line + "\n")[-60000:]
                if job.get("kind") == "train":
                    parse_training_progress(job, line)
        code = process.wait(timeout=timeout)
        with JOBS_LOCK:
            JOBS[job_id].update(status="passed" if code == 0 else "failed", exit_code=code)
    except Exception as exc:  # noqa: BLE001 - surfaced in the job panel
        with JOBS_LOCK:
            JOBS[job_id].update(status="failed", error=str(exc))


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "web"), **kwargs)

    def log_message(self, fmt: str, *args) -> None:
        # Do not log user prompt text or local paths to the terminal.
        return

    def send_json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def read_body(self) -> dict:
        size = int(self.headers.get("Content-Length", "0"))
        if size > 1_000_000:
            raise ValueError("Request too large")
        return json.loads(self.rfile.read(size) or b"{}")

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/status":
            try:
                result = subprocess.run([PYTHON, "-m", "gpt_project.cli", "env-check"], cwd=ROOT, capture_output=True,
                                        text=True, timeout=60)
                self.send_json({"ok": result.returncode == 0, "environment": json.loads(result.stdout) if result.stdout else {},
                                "error": result.stderr[-4000:]})
            except Exception as exc:  # noqa: BLE001
                self.send_json({"ok": False, "environment": {}, "error": str(exc)}, 500)
        elif parsed.path == "/api/model-info":
            from urllib.parse import parse_qs
            try:
                size = parse_qs(parsed.query).get("size", ["small"])[0]
                if size not in {"tiny", "small", "gpt50m"}:
                    raise ValueError("Unknown model preset")
                result = subprocess.run([PYTHON, "-c", "from gpt_project.model import GPT,config_for_size,count_parameters; import json,sys; s=sys.argv[1]; c=config_for_size(s); print(json.dumps({'parameters':count_parameters(GPT(c)),'config':c.__dict__}))", size],
                                        cwd=ROOT, capture_output=True, text=True, timeout=120)
                if result.returncode:
                    raise RuntimeError(result.stderr[-2000:])
                detail = json.loads(result.stdout)
                detail.update(label={"tiny": "Tiny", "small": "Small SLM", "gpt50m": "GPT-50M"}[size])
                self.send_json({"ok": True, **detail})
            except Exception as exc:  # noqa: BLE001
                self.send_json({"ok": False, "error": str(exc)}, 400)
        elif parsed.path == "/api/files":
            from urllib.parse import parse_qs
            try:
                relative = parse_qs(parsed.query).get("path", [""])[0]
                self.send_json({"ok": True, **scan_files(relative)})
            except Exception as exc:  # noqa: BLE001
                self.send_json({"ok": False, "error": str(exc)}, 400)
        elif parsed.path == "/api/manifest":
            try:
                manifest = inside_workspace("data/processed/manifest.json")
                self.send_json(json.loads(manifest.read_text(encoding="utf-8")))
            except Exception as exc:  # noqa: BLE001
                self.send_json({"ok": False, "error": str(exc)}, 404)
        elif parsed.path.startswith("/api/jobs/"):
            job_id = parsed.path.rsplit("/", 1)[-1]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if job:
                    self.send_json({"ok": True, "job": dict(job)})
                else:
                    self.send_json({"ok": False, "error": "Job not found"}, 404)
        else:
            if parsed.path == "/":
                self.path = "/index.html"
            super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        try:
            payload = self.read_body()
            route = urlparse(self.path).path
            if route == "/api/prepare":
                source = inside_workspace(payload.get("input"))
                out = inside_workspace(payload.get("output_dir", "data/processed"), must_exist=False)
                cmd = [PYTHON, "-m", "gpt_project.cli", "prepare-data", str(source), "--output-dir", str(out),
                       "--validation-fraction", str(float(payload.get("validation_fraction", 0.1))),
                       "--seed", str(int(payload.get("seed", 1337)))]
                self.start_job("prepare", cmd)
            elif route == "/api/train":
                data = inside_workspace(payload.get("data_dir", "data/processed"))
                output = inside_workspace(payload.get("output_dir", "artifacts/web-run"), must_exist=False)
                size = payload.get("size", "tiny")
                if size not in {"tiny", "small", "gpt50m"}:
                    raise ValueError("Unknown model size")
                steps = bounded_int(payload.get("steps"), 1, 5_000_000, "steps")
                batch = bounded_int(payload.get("batch_size"), 1, 512, "batch size")
                eval_interval = bounded_int(payload.get("eval_interval", 100), 1, 100000, "eval interval")
                eval_batches = bounded_int(payload.get("eval_batches", 10), 1, 10000, "evaluation batches")
                lr = float(payload.get("learning_rate", 0.0003))
                if not 1e-7 <= lr <= 0.1:
                    raise ValueError("Learning rate must be between 1e-7 and 0.1")
                device = payload.get("device", "auto")
                if device not in {"auto", "cpu", "mps", "cuda"}:
                    raise ValueError("Invalid device")
                log_dir = inside_workspace(payload.get("log_dir", "runs/web"), must_exist=False)
                command = [PYTHON, "-m", "gpt_project.cli", "train", "--data-dir", workspace_relative_path(data),
                           "--output-dir", workspace_relative_path(output),
                           "--size", size, "--steps", str(steps), "--batch-size", str(batch), "--learning-rate", str(lr),
                           "--eval-interval", str(eval_interval), "--eval-batches", str(eval_batches), "--device", device,
                           "--seed", str(int(payload.get("seed", 1337))), "--log-dir", workspace_relative_path(log_dir)]
                resume = payload.get("resume")
                if resume:
                    command += ["--resume", workspace_relative_path(inside_workspace(resume))]
                self.start_job("train", command)
            elif route == "/api/test":
                pattern = payload.get("pattern", "all")
                args = ["-m", "pytest", "-q"]
                if pattern == "model": args.append("tests/test_model.py")
                elif pattern == "data": args.append("tests/test_data.py")
                elif pattern == "training": args.append("tests/test_training.py")
                elif pattern == "all": pass
                else: raise ValueError("Unknown test selection")
                self.start_job("tests", [PYTHON, *args])
            elif route == "/api/generate":
                checkpoint = inside_workspace(payload.get("checkpoint"))
                prompt = str(payload.get("prompt", ""))
                if not prompt.strip():
                    raise ValueError("Prompt cannot be empty")
                temp = float(payload.get("temperature", 0.8))
                top_k = bounded_int(payload.get("top_k", 40), 1, 256, "top-k")
                tokens = bounded_int(payload.get("tokens", 100), 1, 8192, "tokens")
                device = payload.get("device", "auto")
                self.start_job("generation", [PYTHON, "-m", "gpt_project.cli", "generate", "--checkpoint", workspace_relative_path(checkpoint),
                                               "--prompt", prompt, "--tokens", str(tokens), "--temperature", str(temp),
                                               "--top-k", str(top_k), "--device", device])
            elif route == "/api/validate":
                checkpoint = inside_workspace(payload.get("checkpoint"))
                data = inside_workspace(payload.get("data_dir", "data/processed"))
                batch = bounded_int(payload.get("batch_size", 1), 1, 512, "batch size")
                batches = bounded_int(payload.get("batches", 10), 1, 10000, "batches")
                device = payload.get("device", "auto")
                self.start_job("validation", [PYTHON, "-m", "gpt_project.cli", "validate", "--checkpoint", workspace_relative_path(checkpoint),
                                               "--data-dir", workspace_relative_path(data), "--batch-size", str(batch), "--batches", str(batches), "--device", device])
            else:
                self.send_json({"ok": False, "error": "Unknown route"}, 404)
        except Exception as exc:  # noqa: BLE001
            self.send_json({"ok": False, "error": str(exc)}, 400)

    def start_job(self, kind: str, command: list[str]) -> None:
        job_id = uuid.uuid4().hex[:12]
        with JOBS_LOCK:
            JOBS[job_id] = {"id": job_id, "kind": kind, "status": "queued", "output": "", "command": command[1:]}
        thread = threading.Thread(target=run_process, args=(command, ROOT, job_id), daemon=True)
        thread.start()
        self.send_json({"ok": True, "job_id": job_id})


def bounded_int(value, minimum: int, maximum: int, label: str) -> int:
    result = int(value)
    if not minimum <= result <= maximum:
        raise ValueError(f"{label} must be between {minimum} and {maximum}")
    return result


def parse_training_progress(job: dict, line: str) -> None:
    """Keep structured live metrics alongside the raw training log."""
    match = re.search(r"\[step\s+(\d+)\s*/\s*(\d+)\]\s+train_loss=([\d.eE+-]+)\s+val_loss=([\d.eE+-]+)", line)
    if match:
        current, total = int(match.group(1)), int(match.group(2))
        job["progress"] = {"step": current, "total_steps": total,
                            "train_loss": float(match.group(3)), "validation_loss": float(match.group(4)),
                            "percent": min(100, round(current / max(total, 1) * 100, 1))}
        return
    match = re.search(r"\[step\s+(\d+)\s*/\s*(\d+)\]\s+train_loss=([\d.eE+-]+)\s+val_loss=([\d.eE+-]+).*elapsed=([\d.]+)s.*step_time=([\d.]+)s(?:.*remaining=([\d.]+)s)?", line)
    if match:
        current, total = int(match.group(1)), int(match.group(2))
        job["progress"] = {"step": current, "total_steps": total,
                            "train_loss": float(match.group(3)), "validation_loss": float(match.group(4)),
                            "elapsed_seconds": float(match.group(5)), "seconds_per_step": float(match.group(6)),
                            "remaining_seconds": float(match.group(7)) if match.group(7) else None,
                            "percent": min(100, round(current / max(total, 1) * 100, 1))}
        return
    match = re.search(r"\[step\s+(\d+)\s*/\s*(\d+)\]\s+train_step_loss=([\d.eE+-]+)", line)
    if match:
        current, total = int(match.group(1)), int(match.group(2))
        job["progress"] = {"step": current, "total_steps": total,
                            "train_step_loss": float(match.group(3)),
                            "percent": min(100, round(current / max(total, 1) * 100, 1))}
        extra = re.search(r"step_time=([\d.]+)s\s+elapsed=([\d.]+)s", line)
        if extra:
            job["progress"].update(seconds_per_step=float(extra.group(1)), elapsed_seconds=float(extra.group(2)))


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Local GPT Lab is running at http://{HOST}:{PORT}")
    print("Only loopback access is enabled. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Local GPT Lab.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
