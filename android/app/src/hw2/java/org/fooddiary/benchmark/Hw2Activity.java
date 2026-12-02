package org.fooddiary.benchmark;

import android.app.Activity;
import android.os.Bundle;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.io.File;
import org.json.JSONObject;

public final class Hw2Activity extends Activity {
    private volatile boolean interrupted;
    private boolean running;
    private TextView status;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        int pad = Math.round(24 * getResources().getDisplayMetrics().density);
        layout.setPadding(pad, pad * 3, pad, pad);
        TextView title = new TextView(this);
        title.setText("Food-101 HW2");
        title.setTextSize(26);
        layout.addView(title);
        Button run = new Button(this);
        run.setText("Run benchmark");
        run.setOnClickListener(v -> start());
        layout.addView(run);
        status = new TextView(this);
        status.setTextSize(16);
        status.setText("Four models · CPU · four threads · batch 1");
        layout.addView(status);
        setContentView(layout);
        if (getIntent().getBooleanExtra("benchmark", false)) start();
    }

    @Override public void onPause() {
        if (running) interrupted = true;
        super.onPause();
    }

    private void start() {
        if (running) return;
        running = true;
        interrupted = false;
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        new Thread(() -> {
            String message;
            try {
                String mode = getIntent().getStringExtra("mode");
                if (mode == null) mode = "latency";
                JSONObject report = Hw2Benchmark.run(this, mode,
                        getIntent().getStringExtra("role"), getIntent().getIntExtra("run", 0),
                        text -> runOnUiThread(() -> status.setText(text)));
                report.put("foreground_entire_run", !interrupted);
                if (interrupted) throw new IllegalStateException("App left foreground during measurement");
                Hw2Benchmark.save(this, report);
                message = "Finished " + mode + ".\n" + report.getJSONObject("summary").toString(2);
            } catch (Exception | LinkageError e) {
                message = "Benchmark failed\n" + e;
                try {
                    Files.write(new File(getFilesDir(), "error.txt").toPath(), message.getBytes(StandardCharsets.UTF_8));
                } catch (Exception ignored) { }
            }
            String result = message;
            runOnUiThread(() -> {
                running = false;
                status.setText(result);
                getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            });
        }, "hw2-worker").start();
    }
}
