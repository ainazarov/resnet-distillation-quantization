"""Collect paired latency and isolated process-memory runs for all four exports."""

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
APP = "org.fooddiary.benchmark.hw2"
ACTIVITY = APP + "/org.fooddiary.benchmark.Hw2Activity"
ROLES = ("teacher", "plain", "distilled", "resnet18_int8")


def percentile(values, fraction):
    values = sorted(values)
    index = fraction * (len(values) - 1)
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (index - lower) * (values[upper] - values[lower])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(report, reference, mode, role, run):
    assert (report["mode"], report["run"]) == (mode, run)
    assert report["threads"] == 4 and report["batch_size"] == 1 and report["warmups"] == 20
    assert report["photos"] == 101 and report["device_model"] == "SM-S926B"
    assert report["foreground_entire_run"] and not report["debugger_attached"]
    assert not report["power_save_start"] and not report["power_save_end"]
    assert report["thermal_status_start"] == report["thermal_status_end"] == 0
    roles = [role] if mode == "memory" else ROLES
    assert report["asset_sha256"]["reference.json"] == digest(HERE / "app/src/hw2/assets/reference.json")
    for model in roles:
        assert report["asset_sha256"][f"models/{model}.pte"] == reference["pte_sha256"][model]
    if mode == "latency":
        photos = {p["id"]: p for p in reference["photos"]}
        for model in ROLES:
            rows = [r for r in report["rows"] if r["model"] == model]
            assert len(rows) == 101 and {r["id"] for r in rows} == set(photos)
            assert report["summary"][model]["ordered_python_matches"] == 101
            for row in rows:
                assert row["top3"] == row["python_top3"] == photos[row["id"]][model]
                assert row["ordered_match"] and 0 < row["forward_ms"] <= row["jpeg_to_top3_ms"]
    else:
        assert report["model"] == role and report["summary"]["ordered_python_matches"] == 101
        assert report["summary"]["requests"] == 101 and report["samples"]
        samples = [report[k] for k in ("baseline", "loaded", "warmed", "finished")] + report["samples"]
        for row in samples:
            assert 0 < row["pss_kib"] <= row["rss_kib"] <= row["vmhwm_kib"]
        times = [r["elapsed_ms"] for r in report["samples"]]
        assert times == sorted(times) and len(set(times)) == len(times)


def statistics_ms(values):
    return {"mean": statistics.mean(values), "median": statistics.median(values), "min": min(values), "max": max(values)}


def summarize(reports, output, reference):
    latency = [r for r in reports if r["mode"] == "latency"]
    memory = [r for r in reports if r["mode"] == "memory"]
    models = {}
    table = []
    for role in ROLES:
        timings = [row for report in latency for row in report["rows"] if row["model"] == role]
        ram = [r for r in memory if r["model"] == role]
        stats = {
            "median_forward_ms": percentile([r["forward_ms"] for r in timings], .5),
            "p95_jpeg_to_top3_ms": percentile([r["jpeg_to_top3_ms"] for r in timings], .95),
            "latency_requests": len(timings), "latency_runs": len(latency),
            "ordered_python_matches": sum(r["ordered_match"] for r in timings),
            "per_run": [dict(run=r["run"], **r["summary"][role]) for r in latency],
            "memory_runs": len(ram), "pte_sha256": reference["pte_sha256"][role],
        }
        for field in ("baseline_pss_kib", "baseline_rss_kib", "sampled_peak_pss_kib", "sampled_peak_rss_kib",
                      "peak_minus_baseline_pss_kib", "peak_minus_baseline_rss_kib"):
            stats[field.replace("_kib", "_mib")] = statistics_ms([r["summary"][field] / 1024 for r in ram])
        for phase in ("loaded", "warmed", "finished"):
            stats[phase + "_pss_mib"] = statistics_ms([r[phase]["pss_kib"] / 1024 for r in ram])
        intervals = [b["elapsed_ms"] - a["elapsed_ms"] for r in ram
                     for a, b in zip(r["samples"], r["samples"][1:])]
        stats["sampling_interval_ms"] = statistics_ms(intervals)
        stats["memory_sample_count"] = sum(len(r["samples"]) for r in ram)
        models[role] = stats
        table.append({"model": role, "median_forward_ms": stats["median_forward_ms"],
                      "p95_jpeg_to_top3_ms": stats["p95_jpeg_to_top3_ms"],
                      "requests": len(timings),
                      "baseline_pss_mib_mean": stats["baseline_pss_mib"]["mean"],
                      "sampled_peak_pss_mib_mean": stats["sampled_peak_pss_mib"]["mean"],
                      "sampled_peak_pss_mib_min": stats["sampled_peak_pss_mib"]["min"],
                      "sampled_peak_pss_mib_max": stats["sampled_peak_pss_mib"]["max"],
                      "peak_minus_baseline_pss_mib_mean": stats["peak_minus_baseline_pss_mib"]["mean"],
                      "sampled_peak_rss_mib_mean": stats["sampled_peak_rss_mib"]["mean"]})
    result = {"device_model": latency[0]["device_model"], "android_version": latency[0]["android_version"],
              "soc": latency[0].get("soc"), "executorch": latency[0]["executorch"],
              "device_conditions": {
                  "all_foreground": all(r["foreground_entire_run"] for r in reports),
                  "debugger_attached": any(r["debugger_attached"] for r in reports),
                  "power_save_enabled": any(r[k] for r in reports for k in ("power_save_start", "power_save_end")),
                  "thermal_statuses": sorted({r[k] for r in reports for k in ("thermal_status_start", "thermal_status_end")}),
                  "fresh_process_count": len({r["pid"] for r in reports})},
              "threads": 4, "batch_size": 1, "warmups": 20, "photos_per_run": 101,
              "latency_protocol": "Four models in one process, cyclic order rotated per image and run; 3 fresh-process repeats.",
              "memory_protocol": "One model per fresh process; PSS from Debug.MemoryInfo, RSS and VmHWM from /proc/self/status. Sampler sleeps 50 ms between readings; timestamps record actual intervals. Peaks include loading, warmup, inference and release. Table shows mean of three sampled process peaks, plus range and increase above baseline. Memory runs are separate from latency runs.",
              "models": models,
              "run_sha256": {p.name: digest(p) for p in output.glob("*-run-*.json")}}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--serial")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cooldown", type=float, default=20)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reference = json.loads((HERE / "app/src/hw2/assets/reference.json").read_text(encoding="utf-8"))
    target = ["-s", args.serial] if args.serial else ["-d"]

    def adb(*command, check=True):
        result = subprocess.run([args.adb, *target, *command], text=True, capture_output=True, timeout=30)
        if check and result.returncode:
            raise RuntimeError(result.stderr or result.stdout)
        return result

    reports = []
    schedule = [("latency", None, i) for i in range(1, 4)]
    schedule += [("memory", ROLES[(i + offset) % 4], i + 1) for i in range(3) for offset in range(4)]
    for position, (mode, role, run) in enumerate(schedule):
        name = f"{mode}-" + (f"{role}-" if role else "") + f"run-{run}.json"
        destination = args.out / name
        if destination.exists():
            report = json.loads(destination.read_text(encoding="utf-8"))
            validate(report, reference, mode, role, run)
            reports.append(report)
            continue
        policy = adb("shell", "dumpsys", "window", "policy").stdout
        if "mIsShowing=true" in policy or "showing=true" in policy:
            raise RuntimeError("Unlock the phone before running the foreground benchmark")
        adb("shell", "am", "force-stop", APP)
        adb("shell", "run-as", APP, "rm", "-f", "files/hw2.json", "files/error.txt")
        command = ["shell", "am", "start", "-W", "-n", ACTIVITY,
                   "--ez", "benchmark", "true", "--es", "mode", mode, "--ei", "run", str(run)]
        if role:
            command += ["--es", "role", role]
        adb(*command)
        print(f"Started {position + 1}/{len(schedule)} {name}", flush=True)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            error = adb("exec-out", "run-as", APP, "cat", "files/error.txt", check=False)
            if error.returncode == 0 and error.stdout.startswith("Benchmark failed"):
                raise RuntimeError(error.stdout)
            result = adb("exec-out", "run-as", APP, "cat", "files/hw2.json", check=False)
            if result.returncode == 0 and result.stdout.lstrip().startswith("{"):
                report = json.loads(result.stdout)
                validate(report, reference, mode, role, run)
                destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                reports.append(report)
                print(f"Verified {name}", flush=True)
                break
            time.sleep(1)
        else:
            raise TimeoutError(name)
        if position + 1 < len(schedule):
            adb("shell", "am", "force-stop", APP)
            time.sleep(args.cooldown)
    assert len({r["pid"] for r in reports}) == len(reports), "Processes must be fresh"
    print(json.dumps(summarize(reports, args.out, reference), indent=2), flush=True)


if __name__ == "__main__":
    main()
