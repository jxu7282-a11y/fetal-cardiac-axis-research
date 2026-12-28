#!/usr/bin/env python3
"""Launch the campaign-v1 Fold-0 arms with a capacity-aware GPU scheduler.

The user cap is at most four physical GPUs, not one experiment per GPU.  This
launcher packs additional jobs onto a GPU only when the currently visible
memory and utilisation leave room, never kills another process, and never
submits an arm that is already running.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "local" / "campaign_v1"
ARMS = {
    "baseline": "nnUNetTrainer_CampaignBaseline",
    "rrg": "nnUNetTrainer_CampaignRRG",
    "film": "nnUNetTrainer_CampaignFiLM",
    "laea": "nnUNetTrainer_CampaignLAEA",
    "stag": "nnUNetTrainer_CampaignSTAG",
    "ahd": "nnUNetTrainer_CampaignAHD",
    "film_laea": "nnUNetTrainer_CampaignFiLM_LAEA",
    "film_ahd": "nnUNetTrainer_CampaignFiLM_AHD",
    "rrg_laea": "nnUNetTrainer_CampaignRRG_LAEA",
    "rrg_ahd": "nnUNetTrainer_CampaignRRG_AHD",
}


def _run(cmd: list[str], *, check: bool = True) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except subprocess.CalledProcessError:
        if check:
            raise
        return ""


def _gpu_inventory() -> tuple[list[dict], list[dict]]:
    gpu_text = _run([
        "nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ])
    gpus: list[dict] = []
    for line in gpu_text.splitlines():
        if not line.strip():
            continue
        index, uuid, used, total, util = [x.strip() for x in line.split(",")]
        gpus.append({
            "index": int(index), "uuid": uuid,
            "used_mib": int(used), "total_mib": int(total), "util_pct": int(util),
        })

    apps: list[dict] = []
    try:
        app_text = _run([
            "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
            "--format=csv,noheader,nounits",
        ])
    except subprocess.CalledProcessError:
        app_text = ""
    process_args = {}
    try:
        ps_text = _run(["ps", "-eo", "pid=,args="], check=False)
        for line in ps_text.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) == 2 and parts[0].isdigit():
                process_args[int(parts[0])] = parts[1]
    except Exception:
        process_args = {}
    for line in app_text.splitlines():
        if not line.strip() or "No running processes" in line:
            continue
        uuid, pid, used, name = [x.strip() for x in line.split(",", 3)]
        apps.append({
            "uuid": uuid, "pid": int(pid), "used_mib": int(used),
            "name": name, "args": process_args.get(int(pid), ""),
        })
    return gpus, apps


def _classify_apps(gpus: list[dict], apps: list[dict], allow_own_trainers: tuple[str, ...] = ()) -> None:
    for gpu in gpus:
        gpu["apps"] = [a for a in apps if a["uuid"] == gpu["uuid"]]

        def own(a: dict) -> bool:
            return any(t and t in a["args"] for t in allow_own_trainers)

        gpu["own_shared"] = [a for a in gpu["apps"] if own(a)]
        gpu["other_heavy"] = [
            a for a in gpu["apps"]
            if a["used_mib"] >= 1500
            and "nnUNetTrainer_Campaign" not in a["args"]
            and not own(a)
        ]
        gpu["campaign"] = [
            a for a in gpu["apps"]
            if "nnUNetTrainer_Campaign" in a["args"] and "nnUNetv2_train" in a["args"]
        ]


def _select_schedule(gpus: list[dict], arms: list[str], *, max_gpus: int,
                     max_jobs_per_gpu: int, mem_per_job: int, max_util: int) -> list[dict]:
    eligible = []
    for gpu in gpus:
        if gpu["other_heavy"]:
            continue
        if gpu["util_pct"] > max_util:
            continue
        free = gpu["total_mib"] - gpu["used_mib"]
        slots = min(max_jobs_per_gpu, max(0, free // mem_per_job))
        if slots <= 0:
            continue
        eligible.append((gpu, slots))
    eligible.sort(key=lambda item: (item[0]["index"], item[0]["uuid"]))
    eligible = eligible[:max_gpus]
    schedule = []
    # Round-robin first so jobs spread across free GPUs before a second job
    # is packed onto an already-used GPU.
    for slot in range(max_jobs_per_gpu):
        for gpu, slots in eligible:
            if slot >= slots:
                continue
            if len(schedule) >= len(arms):
                break
            schedule.append({
                "arm": arms[len(schedule)],
                "trainer": ARMS[arms[len(schedule)]],
                "gpu_index": gpu["index"],
                "gpu_uuid": gpu["uuid"],
                "slot": slot,
            })
        if len(schedule) >= len(arms):
            break
    return schedule


def _running_trainers() -> set[str]:
    try:
        text = _run(["ps", "-eo", "pid=,args="], check=False)
    except Exception:
        return set()
    found = set()
    for line in text.splitlines():
        if "nnUNetv2_train" not in line:
            continue
        for name in ARMS.values():
            if name in line:
                found.add(name)
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="baseline,rrg,film,laea,stag,ahd")
    ap.add_argument("--smoke", action="store_true", help="one epoch and a separate smoke results root")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init", default="local/sel_enc_f0/init/e0r_init_v1.pth",
                    help="base initialization snapshot; use 'none' for scratch")
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--max-gpus", type=int, default=4)
    ap.add_argument("--max-jobs-per-gpu", type=int, default=2)
    ap.add_argument("--mem-per-job", type=int, default=30000)
    ap.add_argument("--max-util", type=int, default=100)
    ap.add_argument("--gpu-indices", default="0,5,6,7",
                    help="restrict to these physical GPU indices (project cap: 0,5,6,7)")
    ap.add_argument("--allow-own-trainers", default="nnUNetTrainer_E0R_DR",
                    help="comma-separated own trainer substrings that may share a selected GPU")
    ap.add_argument("--manifest-name", default="run_manifest.json",
                    help="filename under local/campaign_v1 for the launch manifest")
    ap.add_argument("--wait", action="store_true",
                    help="keep the launcher session alive until all launched runs exit")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    bad = [a for a in arms if a not in ARMS]
    if bad:
        raise SystemExit(f"unknown arms: {bad}; choose from {sorted(ARMS)}")
    if args.smoke and args.epochs == 60:
        args.epochs = 1
    if args.results_root is None:
        args.results_root = str(LOCAL / ("smoke_results_nnunet" if args.smoke else "results_nnunet"))
    init = "" if args.init.strip().lower() in {"", "none", "scratch"} else args.init.strip()
    init_path = (ROOT / init).resolve() if init and not Path(init).is_absolute() else Path(init) if init else None
    if init_path is not None and not init_path.is_file():
        raise SystemExit(f"CAMPAIGN_INIT snapshot not found: {init_path}")

    LOCAL.mkdir(parents=True, exist_ok=True)
    (LOCAL / "logs").mkdir(parents=True, exist_ok=True)
    (LOCAL / "pids").mkdir(parents=True, exist_ok=True)
    (LOCAL / "mplcache").mkdir(parents=True, exist_ok=True)
    Path(args.results_root).mkdir(parents=True, exist_ok=True)

    gpus, apps = _gpu_inventory()
    allow_own = tuple(x.strip() for x in args.allow_own_trainers.split(",") if x.strip())
    _classify_apps(gpus, apps, allow_own)
    if args.gpu_indices:
        allowed = {int(x.strip()) for x in args.gpu_indices.split(",") if x.strip()}
        gpus = [g for g in gpus if g["index"] in allowed]
    running = _running_trainers()
    pending = [a for a in arms if ARMS[a] not in running]
    skipped = [a for a in arms if ARMS[a] in running]
    schedule = _select_schedule(
        gpus, pending, max_gpus=args.max_gpus,
        max_jobs_per_gpu=args.max_jobs_per_gpu,
        mem_per_job=args.mem_per_job, max_util=args.max_util,
    )

    print("GPU inventory:")
    for gpu in gpus:
        print(
            f"  {gpu['index']} {gpu['uuid']} used={gpu['used_mib']}MiB "
            f"free={gpu['total_mib'] - gpu['used_mib']}MiB util={gpu['util_pct']}% "
            f"other_heavy={len(gpu['other_heavy'])} campaign_apps={len(gpu['campaign'])}"
        )
        for app in gpu["apps"]:
            print(f"    pid={app['pid']} used={app['used_mib']}MiB {app['args'][:160]}")
    print("Already running:", skipped or "none")
    print("Schedule:")
    for item in schedule:
        print(f"  arm={item['arm']} gpu={item['gpu_index']} slot={item['slot']} trainer={item['trainer']}")
    unscheduled = pending[len(schedule):]
    if unscheduled:
        print("Unscheduled (no safe capacity):", unscheduled)
    if args.dry_run:
        return 0

    tag = "smoke" if args.smoke else f"formal_e{args.epochs}_s{args.seed}"
    manifest = {
        "launched_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if args.smoke else "formal",
        "epochs": args.epochs,
        "seed": args.seed,
        "init": str(init_path) if init_path else "scratch",
        "results_root": str(Path(args.results_root).resolve()),
        "max_gpus": args.max_gpus,
        "max_jobs_per_gpu": args.max_jobs_per_gpu,
        "gpu_indices_restriction": args.gpu_indices,
        "allow_own_trainers": list(allow_own),
        "gpu_inventory": gpus,
        "already_running": skipped,
        "unscheduled": unscheduled,
        "runs": [],
    }
    env_base = os.environ.copy()
    env_base.update({
        "nnUNet_raw": str(ROOT / "local/nnunet_raw"),
        "nnUNet_preprocessed": str(ROOT / "local/nnunet_preprocessed"),
        "nnUNet_results": str(Path(args.results_root).resolve()),
        "nnUNet_extTrainer": str(ROOT / "src/nnunet_ext"),
        "nnUNet_compile": "0",
        "nnUNet_n_proc_DA": "4",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "MPLCONFIGDIR": str((LOCAL / "mplcache").resolve()),
        "CAMPAIGN_EPOCHS": str(args.epochs),
        "CAMPAIGN_SEED": str(args.seed),
        "CAMPAIGN_INIT": str(init_path) if init_path else "",
        "PYTHONPATH": os.pathsep.join(filter(None, [
            str(ROOT), str(ROOT / "src"), str(ROOT / "experiments"), env_base.get("PYTHONPATH", "")
        ])),
    })
    nnunet_bin = shutil.which("nnUNetv2_train")
    if nnunet_bin is None:
        raise SystemExit("nnUNetv2_train not found on PATH")
    launched = []
    for item in schedule:
        log = LOCAL / "logs" / f"{tag}_{item['arm']}.log"
        cmd = [nnunet_bin, "501", "2d", "0", "-tr", item["trainer"]]
        env = env_base.copy()
        env["CUDA_VISIBLE_DEVICES"] = item["gpu_uuid"]
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "ab", buffering=0) as fh:
            fh.write(("\n=== " + " ".join(cmd) + " ===\n").encode())
            fh.write((f"CUDA_VISIBLE_DEVICES={item['gpu_uuid']} slot={item['slot']}\n").encode())
        with open(log, "ab") as log_fh:
            proc = subprocess.Popen(
                cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True,
            )
        (LOCAL / "pids" / f"{tag}_{item['arm']}.pid").write_text(str(proc.pid) + "\n")
        manifest["runs"].append({
            **item,
            "pid": proc.pid,
            "log": str(log),
            "command": cmd,
            "status": "running",
        })
        launched.append((proc, item["arm"]))
        print(f"started {item['arm']} pid={proc.pid} gpu={item['gpu_index']} log={log}")
    manifest_path = LOCAL / Path(args.manifest_name).name
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"manifest: {manifest_path}")
    if args.wait and launched:
        remaining = dict(launched)
        while remaining:
            for proc, arm in list(remaining.items()):
                returncode = proc.poll()
                if returncode is None:
                    continue
                print(f"finished {arm} pid={proc.pid} returncode={returncode}", flush=True)
                for run in manifest["runs"]:
                    if run["pid"] == proc.pid:
                        run["returncode"] = int(returncode)
                        run["status"] = "completed" if returncode == 0 else "failed"
                remaining.pop(proc)
            if remaining:
                time.sleep(10)
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0 if all(run.get("returncode") == 0 for run in manifest["runs"]) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
