"""启动 CoppeliaSim 并运行两种直线表示的配对实验。"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import runpy
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent



def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_python():
    if sys.platform != "linux" or sys.version_info[:2] != (3, 10):
        raise SystemExit(
            "Use Ubuntu 22.04 / Python 3.10. On Windows use WSL2. "
            "See README.md for environment setup."
        )
    import importlib.util
    required = ("numpy", "pandas",
                "coppeliasim_zmqremoteapi_client")
    missing = [name for name in required
               if importlib.util.find_spec(name) is None]
    if missing:
        raise SystemExit(
            "Missing packages: " + ", ".join(missing)
            + ". Run: python -m pip install -r requirements.txt"
        )
    sys.dont_write_bytecode = True


def find_simulator(explicit):
    location = explicit or os.environ.get("COPPELIASIM_ROOT")
    if not location:
        raise SystemExit(
            "Install CoppeliaSim separately, then pass "
            "--coppeliasim-dir /path/to/CoppeliaSim "
            "or set COPPELIASIM_ROOT."
        )
    directory = Path(location).expanduser().resolve()
    if not (directory / "coppeliaSim.sh").is_file():
        raise ValueError("CoppeliaSim directory must contain coppeliaSim.sh")
    return directory


def check_ports(port):
    if not 1024 <= port <= 65534:
        raise ValueError("端口应在 1024–65534 之间")
    for number in (port, port + 1):
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", number))
            except OSError as exc:
                raise RuntimeError(f"端口 {number} 已被占用，请修改 --port") from exc


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=10)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def simulate(args):
    from main import normalize_experiment_config

    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    values = config["experiments"]["initial"]["values"]
    if args.trials is not None:
        if not 1 <= args.trials <= len(values):
            raise ValueError(f"--trials 应在 1–{len(values)} 之间")
        config["experiments"]["initial"]["values"] = values[:args.trials]
    normalize_experiment_config(config["experiments"])
    if set(config["methods"]) != {"CGA_PROPOSED", "CLASSICAL_POLAR"}:
        raise ValueError("methods 应包含两种直线表示")
    if args.timeout <= 0:
        raise ValueError("--timeout 必须为正")
    check_ports(args.port)
    simulator = find_simulator(args.coppeliasim_dir)
    scene = ROOT / "scene" / "ur5_line_ibvs.ttt"
    scene_digest = file_hash(scene)
    scene_cache = Path(tempfile.gettempdir()) / f"ur5_ibvs_scene_{os.getuid()}"
    scene_cache.mkdir(parents=True, exist_ok=True)
    staged_scene = scene_cache / f"scene_{scene_digest[:16]}.ttt"
    shutil.copyfile(scene, staged_scene)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    output = ROOT / "outputs" / stamp
    output.mkdir(parents=True, exist_ok=False)
    saved_config = output / "config.json"
    saved_config.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    versions = {name: importlib.metadata.version(name) for name in
                ("numpy", "pandas", "coppeliasim_zmqremoteapi_client")}
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": versions,
        "scene_sha256": scene_digest,
        "simulator_directory": str(simulator),
        "rpc_port": args.port,
        "headless": args.headless,
    }
    (output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    child_environment = os.environ.copy()
    child_environment["CGA_RPC_PORT"] = str(args.port)
    child_environment["CGA_OUTPUT_DIR"] = str(output)
    child_environment["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH", "")]))
    server_environment = child_environment.copy()
    for name in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
        server_environment.pop(name, None)
    server = worker = None
    try:
        with (output / "simulator.log").open("w", encoding="utf-8") as log:
            command = [str(simulator / "coppeliaSim.sh")]
            if args.headless:
                command.append("-H")
            command.extend([
                "-GpreferredSandboxLang=lua",
                f"-GzmqRemoteApi.rpcPort={args.port}",
                f"-GwsRemoteApi.port={args.port + 1}",
                str(staged_scene),
            ])
            server = subprocess.Popen(command, cwd=simulator, env=server_environment,
                                      stdout=log, stderr=subprocess.STDOUT,
                                      stdin=subprocess.PIPE, start_new_session=True)
            deadline = time.monotonic() + 60
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"CoppeliaSim 已退出，请查看 {output / 'simulator.log'}")
                try:
                    with socket.create_connection(("127.0.0.1", args.port), timeout=0.3):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"远程接口启动超时，请查看 {output / 'simulator.log'}")
                    time.sleep(0.2)
            print(f"输出目录：{output}", flush=True)
            worker = subprocess.Popen(
                [sys.executable, "-B", str(ROOT / "run.py"), "--worker",
                 "--config", str(saved_config)],
                cwd=ROOT, env=child_environment, start_new_session=True,
            )
            deadline = time.monotonic() + args.timeout
            while worker.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError(f"CoppeliaSim 在实验过程中退出：{output}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"实验运行超时：{output}")
                time.sleep(0.2)
            if worker.returncode:
                raise RuntimeError(f"实验程序退出码为 {worker.returncode}：{output}")
    finally:
        stop_process(worker)
        stop_process(server)


def main():
    parser = argparse.ArgumentParser(description="UR5 four-line IBVS")
    parser.add_argument("action", nargs="?", choices=["simulate"], default="simulate")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--trials", type=int, help="Run the first N initial configurations")
    parser.add_argument("--headless", action="store_true", help="Hide the simulator window")
    parser.add_argument("--coppeliasim-dir", type=Path, help="Use an installed CoppeliaSim directory")
    parser.add_argument("--port", type=int, default=23080)
    parser.add_argument("--timeout", type=float, default=7200, help="Experiment timeout in seconds")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    prepare_python()
    if args.worker:
        sys.argv = [str(ROOT / "main.py"), str(args.config)]
        runpy.run_path(str(ROOT / "main.py"), run_name="__main__")
    else:
        simulate(args)


if __name__ == "__main__":
    main()
