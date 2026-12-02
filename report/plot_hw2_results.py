"""Regenerate HW2 Android charts and the joined quality/size/latency/RAM table.

Only the new four-model series is used for latency and process RAM. Historical
accuracy and serialized-file sizes are joined by role, with export hashes
checked before the table is written. Existing HW1 figures are never changed.
"""

import csv
import json
from pathlib import Path

from profile_figures import axes_format, np, plt, ru, save, style


ROOT = Path(__file__).resolve().parents[1]
ROLES = ("teacher", "plain", "distilled", "resnet18_int8")
LABELS = ("ResNet-50 FP32", "ResNet-18 CE FP32", "ResNet-18 KD FP32", "ResNet-18 KD INT8")
COLORS = ("#285779", "#82949F", "#37A091", "#006A5E")
INK, GREY = "#20303A", "#536671"


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8-sig"))


def joined_rows(summary):
    teacher = read("results/teacher-test.json")
    students = read("results/student_test.json")["models"]
    quantized = read("results/android_ptq/resnet18_int8_test.json")
    original_exports = read("results/android/export.json")["models"]
    plain_export = read("results/android_ce/export.json")["models"]["plain"]
    int8_export = read("results/android_ptq/export.json")["models"]["resnet18_int8"]
    quality = {"teacher": teacher, **students}
    exports = {"teacher": original_exports["teacher"], "plain": plain_export,
               "distilled": original_exports["distilled"], "resnet18_int8": int8_export}
    rows = []
    for role, label in zip(ROLES, LABELS):
        result, export = summary["models"][role], exports[role]
        assert result["pte_sha256"] == export.get("pte_sha256", export.get("sha256"))
        assert result["latency_requests"] == result["ordered_python_matches"] == 303
        assert result["latency_runs"] == result["memory_runs"] == 3
        if role == "teacher":
            top1, top3 = teacher["top1_percent"], teacher["top3_percent"]
        elif role == "resnet18_int8":
            top1, top3 = quantized["top1_percent"], quantized["top3_percent"]
        else:
            top1, top3 = quality[role]["top1"] * 100, quality[role]["top3"] * 100
        rows.append({"model": role, "label": label, "top1_percent": top1, "top3_percent": top3,
                     "export_bytes": export["bytes"], "export_mb": export["bytes"] / 1e6,
                     "median_forward_ms": result["median_forward_ms"],
                     "p95_jpeg_to_top3_ms": result["p95_jpeg_to_top3_ms"],
                     "sampled_peak_pss_mib_mean": result["sampled_peak_pss_mib"]["mean"],
                     "sampled_peak_pss_mib_min": result["sampled_peak_pss_mib"]["min"],
                     "sampled_peak_pss_mib_max": result["sampled_peak_pss_mib"]["max"],
                     "pte_sha256": result["pte_sha256"]})
    return rows


def latency(rows):
    fig = plt.figure(figsize=(7.05, 2.58))
    fig.text(.015, .94, "Одна серия: четыре модели на Galaxy S24+", fontsize=11.4, weight="bold")
    y = np.arange(4)[::-1]
    for bounds, key, title, labels in (
        ([.245, .19, .30, .60], "median_forward_ms", "Прямой проход · медиана", True),
        ([.635, .19, .30, .60], "p95_jpeg_to_top3_ms", "JPEG → top-3 · p95", False),
    ):
        ax = fig.add_axes(bounds)
        values = [row[key] for row in rows]
        ax.barh(y, values, height=.58, color=COLORS)
        for ypos, value in zip(y, values):
            ax.annotate(ru(value, 2), (value, ypos), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8.9, weight="bold")
        ax.set_yticks(y, LABELS if labels else [""] * 4)
        ax.set_xlim(0, max(values) * 1.34)
        ax.set_ylim(-.6, 3.6)
        ax.set_title(title, fontsize=9.1, loc="left", pad=8)
        axes_format(ax, "мс · меньше — быстрее")
    save(fig, "hw2-latency")


def memory(summary):
    fig = plt.figure(figsize=(7.05, 2.65))
    fig.text(.015, .94, "Память отдельного процесса с одной моделью", fontsize=11.4, weight="bold")
    y = np.arange(4)[::-1]
    for bounds, metric, title, labels in (
        ([.245, .20, .30, .59], "sampled_peak_pss_mib", "PSS · средний максимум", True),
        ([.635, .20, .30, .59], "sampled_peak_rss_mib", "RSS · средний максимум", False),
    ):
        ax = fig.add_axes(bounds)
        stats = [summary["models"][role][metric] for role in ROLES]
        values = [item["mean"] for item in stats]
        errors = [[s["mean"] - s["min"] for s in stats], [s["max"] - s["mean"] for s in stats]]
        ax.barh(y, values, height=.58, color=COLORS, xerr=errors,
                error_kw={"ecolor": INK, "capsize": 3, "linewidth": .8})
        for ypos, item in zip(y, stats):
            ax.annotate(ru(item["mean"], 1), (item["max"], ypos), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8.9, weight="bold")
        ax.set_yticks(y, LABELS if labels else [""] * 4)
        ax.set_xlim(0, max(s["max"] for s in stats) * 1.32)
        ax.set_ylim(-.6, 3.6)
        ax.set_title(title, fontsize=9.1, loc="left", pad=8)
        axes_format(ax, "МиБ · меньше — компактнее")
    fig.text(.245, .015, "Усы: минимум–максимум трёх запусков; максимум наблюдался дискретно.",
             fontsize=8, color=GREY)
    save(fig, "hw2-memory")


def main():
    summary = read("results/hw2/android/summary.json")
    assert summary["threads"] == 4 and summary["batch_size"] == 1 and summary["warmups"] == 20
    rows = joined_rows(summary)
    style()
    latency(rows)
    memory(summary)
    destination = ROOT / "results/hw2/report_metrics.csv"
    with destination.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(destination)


if __name__ == "__main__":
    main()
