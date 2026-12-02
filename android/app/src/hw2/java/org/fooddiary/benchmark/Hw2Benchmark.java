package org.fooddiary.benchmark;

import android.content.Context;
import android.os.Build;
import android.os.Debug;
import android.os.PowerManager;
import android.os.SystemClock;
import org.json.JSONArray;
import org.json.JSONObject;
import org.pytorch.executorch.Module;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.Consumer;

final class Hw2Benchmark {
    static final String[] ROLES = {"teacher", "plain", "distilled", "resnet18_int8"};
    private static final int THREADS = 4;
    private static final int WARMUP = 20;

    static JSONObject run(Context app, String mode, String role, int run, Consumer<String> progress) throws Exception {
        Benchmark.checkDebugger();
        if (!mode.equals("latency") && !mode.equals("memory")) throw new IllegalArgumentException("Unknown mode");
        if (mode.equals("memory") && !Arrays.asList(ROLES).contains(role)) throw new IllegalArgumentException("Unknown model");
        JSONObject hashes = new JSONObject();
        File referenceFile = Benchmark.stage(app, "reference.json", hashes);
        JSONObject reference = new JSONObject(new String(Files.readAllBytes(referenceFile.toPath()), StandardCharsets.UTF_8));
        JSONArray photos = reference.getJSONArray("photos");
        List<String> labels = Files.readAllLines(Benchmark.stage(app, "classes_food101.txt", hashes).toPath());
        File[] images = new File[photos.length()];
        for (int i = 0; i < images.length; i++) {
            JSONObject photo = photos.getJSONObject(i);
            images[i] = Benchmark.stage(app, photo.getString("asset"), hashes);
            if (!photo.getString("sha256").equals(hashes.getString(photo.getString("asset"))))
                throw new IllegalStateException("Changed JPEG");
        }
        String[] selected = mode.equals("memory") ? new String[]{role} : ROLES;
        File[] models = new File[selected.length];
        for (int i = 0; i < selected.length; i++) {
            String asset = "models/" + selected[i] + ".pte";
            models[i] = Benchmark.stage(app, asset, hashes);
            if (!hashes.getString(asset).equals(reference.getJSONObject("pte_sha256").getString(selected[i])))
                throw new IllegalStateException("Changed export");
        }
        PowerManager power = app.getSystemService(PowerManager.class);
        JSONObject report = new JSONObject().put("mode", mode).put("run", run)
                .put("pid", android.os.Process.myPid()).put("device_model", Build.MODEL)
                .put("android_version", Build.VERSION.RELEASE).put("android_sdk", Build.VERSION.SDK_INT)
                .put("threads", THREADS).put("batch_size", 1).put("warmups", WARMUP)
                .put("photos", images.length).put("executorch", "1.5.1")
                .put("file_cache", "warm").put("load_mode", "MMAP")
                .put("start_unix_ms", System.currentTimeMillis()).put("debugger_attached", false)
                .put("asset_sha256", hashes).put("power_save_start", power.isPowerSaveMode())
                .put("thermal_status_start", power.getCurrentThermalStatus());
        if (Build.VERSION.SDK_INT >= 31) report.put("soc", Build.SOC_MODEL);
        if (power.isPowerSaveMode()) throw new IllegalStateException("Turn power saving off");
        JSONObject summary = new JSONObject();
        report.put("summary", summary);
        if (mode.equals("memory")) {
            measureMemory(report, summary, selected[0], models[0], images, photos, labels, progress);
        } else {
            measureLatency(report, summary, run, models, images, photos, labels, progress);
        }
        report.put("power_save_end", power.isPowerSaveMode())
                .put("thermal_status_end", power.getCurrentThermalStatus())
                .put("finish_unix_ms", System.currentTimeMillis());
        Benchmark.checkDebugger();
        return report;
    }

    private static void verify(Module module) {
        module.loadMethod("forward");
        String[] backends = module.getMethodMetadata("forward").getBackends();
        if (!Arrays.asList(backends).contains("XnnpackBackend")) throw new IllegalStateException("Missing XNNPACK");
    }

    private static boolean matches(Benchmark.Measurement value, JSONObject photo, String role) throws Exception {
        JSONArray expected = photo.getJSONArray(role);
        for (int k = 0; k < 3; k++) if (value.top3[k] != expected.getInt(k)) return false;
        return true;
    }

    private static void measureLatency(JSONObject report, JSONObject summary, int run, File[] models,
            File[] images, JSONArray photos, List<String> labels, Consumer<String> progress) throws Exception {
        Module[] modules = new Module[ROLES.length];
        JSONArray rows = new JSONArray();
        long[][] forward = new long[ROLES.length][images.length];
        long[][] elapsed = new long[ROLES.length][images.length];
        int[] agreements = new int[ROLES.length];
        try {
            for (int j = 0; j < modules.length; j++) {
                modules[j] = Module.load(models[j].getAbsolutePath(), Module.LOAD_MODE_MMAP, THREADS);
                verify(modules[j]);
            }
            progress.accept("Warming four models");
            for (int i = 0; i < WARMUP; i++)
                for (int p = 0; p < modules.length; p++)
                    Benchmark.measure(modules[(i + p + run) % modules.length], images[i], labels, false);
            for (int i = 0; i < images.length; i++) {
                JSONObject photo = photos.getJSONObject(i);
                for (int p = 0; p < modules.length; p++) {
                    int j = (i + p + run) % modules.length;
                    Benchmark.Measurement m = Benchmark.measure(modules[j], images[i], labels, false);
                    boolean match = matches(m, photo, ROLES[j]);
                    if (match) agreements[j]++;
                    forward[j][i] = m.forwardNs;
                    elapsed[j][i] = m.elapsedNs;
                    rows.put(new JSONObject().put("id", photo.getString("id")).put("model", ROLES[j])
                            .put("position", p).put("forward_ms", m.forwardNs / 1e6)
                            .put("jpeg_to_top3_ms", m.elapsedNs / 1e6).put("top3", new JSONArray(m.top3))
                            .put("python_top3", photo.getJSONArray(ROLES[j])).put("ordered_match", match));
                }
                if ((i + 1) % 20 == 0) progress.accept("Measured " + (i + 1) + " / " + images.length);
            }
        } finally {
            for (Module module : modules) if (module != null) module.close();
        }
        for (int j = 0; j < ROLES.length; j++)
            summary.put(ROLES[j], new JSONObject().put("median_forward_ms", Benchmark.percentileMs(forward[j], .5))
                    .put("p95_jpeg_to_top3_ms", Benchmark.percentileMs(elapsed[j], .95))
                    .put("ordered_python_matches", agreements[j]).put("requests", images.length));
        report.put("rows", rows);
    }

    private static JSONObject memory(String phase, long origin) throws Exception {
        Debug.MemoryInfo info = new Debug.MemoryInfo();
        Debug.getMemoryInfo(info);
        long rss = -1, highWater = -1;
        for (String line : Files.readAllLines(new File("/proc/self/status").toPath())) {
            if (line.startsWith("VmRSS:")) rss = Long.parseLong(line.trim().split("\\s+")[1]);
            if (line.startsWith("VmHWM:")) highWater = Long.parseLong(line.trim().split("\\s+")[1]);
        }
        return new JSONObject().put("phase", phase)
                .put("elapsed_ms", (SystemClock.elapsedRealtimeNanos() - origin) / 1e6)
                .put("pss_kib", info.getTotalPss()).put("rss_kib", rss).put("vmhwm_kib", highWater);
    }

    private static final class Sampler implements AutoCloseable {
        final long origin = SystemClock.elapsedRealtimeNanos();
        final List<JSONObject> rows = new ArrayList<>();
        volatile String phase = "load";
        volatile boolean running = true;
        volatile Exception failure;
        final Thread thread = new Thread(() -> {
            try {
                while (running) {
                    rows.add(memory(phase, origin));
                    Thread.sleep(50);
                }
            } catch (Exception e) { failure = e; }
        }, "memory-sampler");
        void start() { thread.start(); }
        @Override public void close() throws Exception { running = false; thread.join(); if (failure != null) throw failure; }
    }

    private static void measureMemory(JSONObject report, JSONObject summary, String role, File model,
            File[] images, JSONArray photos, List<String> labels, Consumer<String> progress) throws Exception {
        // Each memory invocation is launched in a fresh process with one loaded model.
        // Sampling runs only in this experiment, never during latency measurements.
        System.gc();
        Thread.sleep(300);
        Sampler sampler = new Sampler();
        JSONObject baseline = memory("baseline", sampler.origin);
        report.put("model", role).put("baseline", baseline).put("sample_sleep_ms", 50)
                .put("measurement", "Process PSS from Debug.MemoryInfo and RSS/VmHWM from /proc/self/status; sampled peaks, KiB.");
        sampler.start();
        int agreements = 0;
        JSONObject loaded, warmed, finished;
        try (Sampler ignored = sampler; Module module = Module.load(model.getAbsolutePath(), Module.LOAD_MODE_MMAP, THREADS)) {
            verify(module);
            loaded = memory("loaded", sampler.origin);
            sampler.phase = "warmup";
            progress.accept("Memory: " + role + " warmup");
            for (int i = 0; i < WARMUP; i++) Benchmark.measure(module, images[i], labels, false);
            warmed = memory("warmed", sampler.origin);
            sampler.phase = "inference";
            for (int i = 0; i < images.length; i++) {
                if (matches(Benchmark.measure(module, images[i], labels, false), photos.getJSONObject(i), role)) agreements++;
            }
            finished = memory("finished", sampler.origin);
            sampler.phase = "release";
        }
        JSONArray samples = new JSONArray(sampler.rows);
        report.put("loaded", loaded).put("warmed", warmed).put("finished", finished).put("samples", samples);
        long peakPss = Math.max(loaded.getLong("pss_kib"), Math.max(warmed.getLong("pss_kib"), finished.getLong("pss_kib")));
        long peakRss = Math.max(loaded.getLong("rss_kib"), Math.max(warmed.getLong("rss_kib"), finished.getLong("rss_kib")));
        for (JSONObject sample : sampler.rows) {
            peakPss = Math.max(peakPss, sample.getLong("pss_kib"));
            peakRss = Math.max(peakRss, sample.getLong("rss_kib"));
        }
        summary.put("sampled_peak_pss_kib", peakPss).put("sampled_peak_rss_kib", peakRss)
                .put("baseline_pss_kib", baseline.getLong("pss_kib")).put("baseline_rss_kib", baseline.getLong("rss_kib"))
                .put("peak_minus_baseline_pss_kib", peakPss - baseline.getLong("pss_kib"))
                .put("peak_minus_baseline_rss_kib", peakRss - baseline.getLong("rss_kib"))
                .put("sample_count", samples.length()).put("ordered_python_matches", agreements).put("requests", images.length);
    }

    static void save(Context app, JSONObject result) throws Exception {
        File temporary = new File(app.getFilesDir(), "hw2.json.tmp");
        Files.write(temporary.toPath(), result.toString(2).getBytes(StandardCharsets.UTF_8));
        Files.move(temporary.toPath(), new File(app.getFilesDir(), "hw2.json").toPath(),
                StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
    }
}
