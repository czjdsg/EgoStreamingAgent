"""Start only the local embedding service; never stop another GPU workload."""

from __future__ import annotations

import datetime
import fcntl
import json
import os
from pathlib import Path
import socket
import shutil
import subprocess


def main():
    package = Path(__file__).resolve().parent
    gpu_spec = os.environ.get("EMBEDDING_GPUS", os.environ.get("EMBEDDING_GPU", "0"))
    gpus = [int(value.strip()) for value in gpu_spec.split(",")]
    gpu = gpus[0]
    port = int(os.environ.get("EMBEDDING_PORT", "8067"))
    default_utilization = "0.12" if len(gpus) > 1 else "0.25"
    utilization = float(
        os.environ.get("EMBEDDING_GPU_MEMORY_UTILIZATION", default_utilization)
    )
    if (
        any(value < 0 for value in gpus)
        or len(set(gpus)) != len(gpus)
        or not 1 <= port <= 65535
        or not 0 < utilization < 1
    ):
        raise ValueError("Invalid GPU index, port or memory utilization")
    configured_model = os.environ.get("EMBEDDING_MODEL_PATH")
    if not configured_model:
        raise ValueError("Set EMBEDDING_MODEL_PATH to your downloaded embedding model")
    model = Path(configured_model).expanduser()
    configured_vllm = os.environ.get("EMBEDDING_VLLM") or shutil.which("vllm")
    if not configured_vllm:
        raise FileNotFoundError("Install vLLM in its serving environment or set EMBEDDING_VLLM")
    vllm = Path(configured_vllm)
    if not (model / "model.safetensors.index.json").is_file() or not vllm.is_file():
        raise FileNotFoundError("Local model weights or vLLM executable are missing")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = Path(
        os.environ.get(
            "EMBEDDING_RUN_DIR", str(package / "runs" / f"embedding-{stamp}")
        )
    ).resolve()
    record_path = package / f"embedding-{port}.process.json"
    with (package / f".embedding-{port}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if record_path.exists():
            previous = json.loads(record_path.read_text())
            proc_cmd = Path(f"/proc/{previous['pid']}/cmdline")
            if proc_cmd.exists():
                old_command = (
                    proc_cmd.read_bytes()
                    .replace(b"\x00", b" ")
                    .decode(errors="replace")
                )
                if str(model) in old_command and "--runner pooling" in old_command:
                    raise RuntimeError(
                        f"Embedding PID {previous['pid']} already exists; inspect {record_path}"
                    )
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Port {port} is already in use")
        uuids = [
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    str(value),
                    "--query-gpu=uuid",
                    "--format=csv,noheader",
                ],
                text=True,
            ).strip()
            for value in gpus
        ]
        uuid = ",".join(uuids)
        command = [
            str(vllm),
            "serve",
            str(model),
            "--runner",
            "pooling",
            "--served-model-name",
            "Qwen3-VL-Embedding-8B",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--dtype",
            "bfloat16",
            "--tensor-parallel-size",
            str(len(gpus)),
            "--gpu-memory-utilization",
            str(utilization),
            "--max-model-len",
            "8192",
            "--max-num-seqs",
            "8",
            "--max-num-batched-tokens",
            "4096",
            "--limit-mm-per-prompt",
            '{"image":1,"video":0}',
        ]
        overrides = {
            "CUDA_VISIBLE_DEVICES": uuid,
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "OMP_NUM_THREADS": "8",
            "MKL_NUM_THREADS": "8",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_NO_USAGE_STATS": "1",
        }
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "service.log").open("ab", buffering=0) as log:
            process = subprocess.Popen(
                command,
                cwd=package.parent,
                env={**os.environ, **overrides},
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        record = {
            "status_at_launch": "starting",
            "pid": process.pid,
            "process_group": process.pid,
            "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "physical_gpu": gpu,
            "physical_gpus": gpus,
            "gpu_uuid": uuid,
            "gpu_uuids": uuids,
            "tensor_parallel_size": len(gpus),
            "gpu_memory_utilization": utilization,
            "command": command,
            "environment_overrides": overrides,
            "log": str(directory / "service.log"),
            "base_url": f"http://127.0.0.1:{port}/v1",
            "process_manager": "detached subprocess; no automatic restart",
            "stop_command": f"kill -TERM {process.pid}",
        }
        raw = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
        (directory / "launch.json").write_text(raw)
        temporary = record_path.with_suffix(".tmp")
        temporary.write_text(raw)
        temporary.replace(record_path)
        print(
            json.dumps(
                {
                    "pid": process.pid,
                    "gpu": gpu,
                    "log": record["log"],
                    "status": "starting; check /health",
                }
            )
        )


if __name__ == "__main__":
    main()
