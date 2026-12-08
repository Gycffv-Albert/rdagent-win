from __future__ import annotations

import csv
import json
import mimetypes
import threading
import time
import uuid
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import pandas as pd

from .agent import AgentConfig, run_research
from .data import generate_demo_panel, load_panel
from .generation import MutationProposalStrategy, create_dsl_llm_strategy
from .proposal import DeterministicProposalStrategy, create_llm_strategy


WEB_DIR = Path(__file__).parent / "web"


def _read_json(path: Path, default: object) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def _as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _as_float(value: object, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if result == result else default
    except (TypeError, ValueError):
        return default


def scan_runs(runs_dir: str | Path) -> list[dict]:
    root = Path(runs_dir)
    if not root.exists():
        return []
    runs: list[dict] = []
    for run_dir in root.iterdir():
        if not run_dir.is_dir():
            continue
        results_path = run_dir / "results.csv"
        if not results_path.exists():
            continue
        try:
            with results_path.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
        except OSError:
            continue
        if not rows:
            continue
        rows.sort(key=lambda row: _as_float(row.get("score"), -999.0), reverse=True)
        best = rows[0]
        config = _read_json(run_dir / "config.json", {})
        accepted = sum(1 for row in rows if _as_bool(row.get("accepted")))
        runs.append(
            {
                "id": run_dir.name,
                "path": str(run_dir.resolve()),
                "modified": datetime.fromtimestamp(run_dir.stat().st_mtime).isoformat(timespec="seconds"),
                "modified_ts": run_dir.stat().st_mtime,
                "count": len(rows),
                "accepted": accepted,
                "best_name": best.get("name", "unknown"),
                "best_score": _as_float(best.get("score")),
                "best_test_ic": _as_float(best.get("test_ic")),
                "start": (config.get("start") if isinstance(config, dict) else None) or "",
                "end": (config.get("end") if isinstance(config, dict) else None) or "",
                "instruments": (config.get("instruments") if isinstance(config, dict) else None) or 0,
            }
        )
    return sorted(runs, key=lambda item: item["modified_ts"], reverse=True)


def _safe_run_dir(runs_dir: Path, run_id: str) -> Path:
    root = runs_dir.resolve()
    candidate = (runs_dir / unquote(run_id)).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError("Invalid run id")
    if not candidate.is_dir():
        raise FileNotFoundError(run_id)
    return candidate


def load_run_detail(runs_dir: str | Path, run_id: str) -> dict:
    root = Path(runs_dir)
    run_dir = _safe_run_dir(root, run_id)
    results_path = run_dir / "results.csv"
    if not results_path.exists():
        raise FileNotFoundError("results.csv")
    with results_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: _as_float(row.get("score"), -999.0), reverse=True)

    families: dict[str, list[dict]] = {}
    for row in rows:
        families.setdefault(str(row.get("family", "unknown")), []).append(row)
    family_summary = []
    for family, family_rows in families.items():
        best = max(family_rows, key=lambda row: _as_float(row.get("score"), -999.0))
        family_summary.append(
            {
                "family": family,
                "count": len(family_rows),
                "best_name": best.get("name", ""),
                "best_score": _as_float(best.get("score")),
                "best_valid_ic": _as_float(best.get("valid_ic")),
            }
        )
    family_summary.sort(key=lambda item: item["best_score"], reverse=True)

    summary_path = run_dir / "summary.md"
    summary = summary_path.read_text(encoding="utf-8") if summary_path.exists() else ""
    return {
        "id": run_dir.name,
        "path": str(run_dir.resolve()),
        "config": _read_json(run_dir / "config.json", {}),
        "knowledge": _read_json(run_dir / "knowledge.json", {}),
        "results": rows,
        "families": family_summary,
        "summary": summary,
    }


def load_factor_series(runs_dir: str | Path, run_id: str) -> dict:
    run_dir = _safe_run_dir(Path(runs_dir), run_id)
    path = run_dir / "best_factor.csv"
    if not path.exists():
        return {"dates": [], "long_short_daily": [], "long_short_cumulative": [], "factor_mean": []}
    frame = pd.read_csv(path, encoding="utf-8-sig")
    required = {"date", "factor", "forward_return"}
    if not required.issubset(frame.columns):
        return {"dates": [], "long_short_daily": [], "long_short_cumulative": [], "factor_mean": []}

    dates: list[str] = []
    spreads: list[float] = []
    factor_means: list[float] = []
    for date, group in frame.groupby("date", sort=True):
        clean = group[["factor", "forward_return"]].dropna()
        if clean.empty:
            continue
        ranks = clean["factor"].rank(method="first", pct=True)
        top = clean.loc[ranks > 0.8, "forward_return"]
        bottom = clean.loc[ranks <= 0.2, "forward_return"]
        if top.empty or bottom.empty:
            continue
        dates.append(str(date))
        spreads.append(float(top.mean() - bottom.mean()))
        factor_means.append(float(clean["factor"].mean()))

    cumulative: list[float] = []
    total = 0.0
    for spread in spreads:
        total += spread
        cumulative.append(total)
    return {
        "dates": dates,
        "long_short_daily": [round(value, 8) for value in spreads],
        "long_short_cumulative": [round(value, 8) for value in cumulative],
        "factor_mean": [round(value, 8) for value in factor_means],
    }


class DashboardState:
    def __init__(self, runs_dir: str | Path) -> None:
        self.runs_dir = Path(runs_dir).resolve()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.active_job: str | None = None

    def list_jobs(self) -> list[dict]:
        with self.lock:
            return sorted(self.jobs.values(), key=lambda item: item["created_ts"], reverse=True)

    def start_job(self, payload: dict) -> dict:
        with self.lock:
            if self.active_job and self.jobs.get(self.active_job, {}).get("status") == "running":
                raise ValueError("已有实验正在运行，请等待完成。")
            mode = str(payload.get("mode", "demo")).lower()
            if mode not in {"demo", "mine"}:
                raise ValueError("mode must be demo or mine")
            data_path = str(payload.get("data", "")).strip()
            if mode == "mine":
                if not data_path:
                    raise ValueError("真实数据模式需要填写数据文件路径。")
                if not Path(data_path).expanduser().exists():
                    raise ValueError(f"数据文件不存在：{data_path}")
            rounds = max(1, min(int(payload.get("rounds", 3)), 50))
            batch_size = max(1, min(int(payload.get("batch_size", 5)), 30))
            provider = str(payload.get("provider", "auto")).lower()
            if provider not in {"auto", "openai", "deepseek"}:
                provider = "auto"
            job_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
            job = {
                "id": job_id,
                "status": "running",
                "mode": mode,
                "created": datetime.now().isoformat(timespec="seconds"),
                "created_ts": time.time(),
                "message": "实验已启动",
                "run_id": None,
            }
            self.jobs[job_id] = job
            self.active_job = job_id

        thread = threading.Thread(target=self._run_job, args=(job_id, payload, rounds, batch_size), daemon=True)
        thread.start()
        return job

    def _run_job(self, job_id: str, payload: dict, rounds: int, batch_size: int) -> None:
        output_dir = self.runs_dir / f"ui-{job_id}"
        try:
            mode = str(payload.get("mode", "demo")).lower()
            output_dir.mkdir(parents=True, exist_ok=True)
            if mode == "demo":
                raw = generate_demo_panel()
                data_path = output_dir / "demo_ohlcv.csv"
                raw.to_csv(data_path, index=False, encoding="utf-8-sig")
                source = str(data_path)
            else:
                source = str(Path(str(payload.get("data", ""))).expanduser())
            panel = load_panel(source)

            include_neutralized = bool(payload.get("neutralize"))
            generator = str(payload.get("generator", "dsl")).lower()
            if generator not in {"dsl", "template"}:
                generator = "dsl"
            strategy = None
            if bool(payload.get("llm")):
                if generator == "dsl":
                    strategy = create_dsl_llm_strategy(
                        model=payload.get("model") or None,
                        provider=str(payload.get("provider", "auto")),
                        api_base=payload.get("api_base") or None,
                        api_key=payload.get("api_key") or None,
                        include_neutralized=include_neutralized,
                    )
                else:
                    strategy = create_llm_strategy(
                        model=payload.get("model") or None,
                        provider=str(payload.get("provider", "auto")),
                        api_base=payload.get("api_base") or None,
                        api_key=payload.get("api_key") or None,
                        include_neutralized=include_neutralized,
                    )
            if strategy is None:
                strategy = (
                    MutationProposalStrategy(include_neutralized=include_neutralized)
                    if generator == "dsl"
                    else DeterministicProposalStrategy(include_neutralized=include_neutralized)
                )
            config = AgentConfig(
                rounds=rounds,
                batch_size=batch_size,
                include_neutralized=include_neutralized,
                generator=generator,
            )
            run_research(panel, config=config, strategy=strategy, output_dir=output_dir, data_source=source)
            with self.lock:
                self.jobs[job_id].update(
                    {
                        "status": "completed",
                        "message": "实验完成",
                        "run_id": output_dir.name,
                        "finished_ts": time.time(),
                    }
                )
                self.active_job = None
        except Exception as exc:  # Keep the server alive and surface the error in the UI.
            with self.lock:
                self.jobs[job_id].update(
                    {
                        "status": "failed",
                        "message": str(exc),
                        "finished_ts": time.time(),
                    }
                )
                self.active_job = None


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "RDAgentWinUI/1.0"

    @property
    def state(self) -> DashboardState:
        return self.server.dashboard_state  # type: ignore[attr-defined]

    def _send_json(self, value: object, status: int = 200) -> None:
        body = json.dumps(value, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, text: str, status: int = 200, content_type: str = "text/plain; charset=utf-8") -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_asset(self, name: str) -> None:
        candidate = (WEB_DIR / name).resolve()
        if WEB_DIR.resolve() not in candidate.parents or not candidate.is_file():
            self._send_text("Not found", 404)
            return
        body = candidate.read_bytes()
        content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        if candidate.suffix in {".html", ".css", ".js"}:
            content_type += "; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = unquote(urlparse(self.path).path)
        try:
            if path in {"/", "/index.html"}:
                self._serve_asset("index.html")
            elif path.startswith("/static/"):
                self._serve_asset(path[len("/static/") :])
            elif path == "/api/runs":
                self._send_json({"runs": scan_runs(self.state.runs_dir)})
            elif path == "/api/jobs":
                self._send_json({"jobs": self.state.list_jobs()})
            elif path.startswith("/api/runs/") and path.endswith("/factor"):
                run_id = path[len("/api/runs/") : -len("/factor")]
                self._send_json(load_factor_series(self.state.runs_dir, run_id))
            elif path.startswith("/api/runs/"):
                run_id = path[len("/api/runs/") :]
                self._send_json(load_run_detail(self.state.runs_dir, run_id))
            else:
                self._send_text("Not found", 404)
        except FileNotFoundError as exc:
            self._send_json({"error": f"Not found: {exc}"}, 404)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception as exc:
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path != "/api/start":
            self._send_text("Not found", 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                raise ValueError("Invalid request body")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
            job = self.state.start_job(payload)
            self._send_json({"job": job}, 202)
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception as exc:
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[ui] {self.address_string()} - {fmt % args}")


def serve_ui(runs_dir: str | Path = "runs", port: int = 8765, open_browser: bool = False) -> None:
    state = DashboardState(runs_dir)
    server = ThreadingHTTPServer(("127.0.0.1", port), DashboardHandler)
    server.dashboard_state = state  # type: ignore[attr-defined]
    url = f"http://127.0.0.1:{port}"
    print(f"RD-Agent-Win UI: {url}")
    print(f"Runs directory: {state.runs_dir}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping UI...")
    finally:
        server.server_close()
