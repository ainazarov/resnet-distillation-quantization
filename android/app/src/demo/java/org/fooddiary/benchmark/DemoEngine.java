package org.fooddiary.benchmark;

import android.content.Context;
import android.os.Build;
import android.os.SystemClock;
import org.json.JSONArray;
import org.json.JSONObject;
import org.pytorch.executorch.EValue;
import org.pytorch.executorch.Module;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.function.Consumer;

/** Uses the same checkpoint preprocessing and stable class ordering as the measured benchmark. */
final class DemoEngine implements AutoCloseable {
    static final String[] ROLES = {"teacher", "resnet18_int8"};
    final Context context;
    final JSONObject manifest;
    final Module[] modules = new Module[2];
    List<String> labels;

    DemoEngine(Context context, JSONObject manifest) { this.context=context;this.manifest=manifest; }

    void load(Consumer<String> progress) throws Exception {
        JSONObject hashes=new JSONObject();
        labels=Files.readAllLines(Benchmark.stage(context,"classes_food101.txt",hashes).toPath(),StandardCharsets.UTF_8);
        for(int j=0;j<2;j++) {
            progress.accept(j==0?"Загружаем исходную модель…":"Загружаем компактную модель…");
            String path="models/"+ROLES[j]+".pte";
            File file=Benchmark.stage(context,path,hashes);
            if(!hashes.getString(path).equals(manifest.getJSONObject("models").getJSONObject(ROLES[j]).getString("pte_sha256"))) throw new IllegalStateException("Model checksum mismatch");
            modules[j]=Module.load(file.getPath(),Module.LOAD_MODE_MMAP,4);
            modules[j].loadMethod("forward");
            if(!Arrays.asList(modules[j].getMethodMetadata("forward").getBackends()).contains("XnnpackBackend")) throw new IllegalStateException("Missing XNNPACK");
        }
        progress.accept("Готовим модели к первому фото…");
        JSONArray photos=manifest.getJSONArray("photos");
        for(int i=0;i<20;i++) {
            File photo=photoFile(photos.getJSONObject(i));
            for(int j=0;j<2;j++) infer(j,photo);
        }
    }

    File photoFile(JSONObject photo) throws Exception {
        String path=photo.getString("asset");File target=new File(context.getCacheDir(),path);
        if(!target.isFile()) Benchmark.stage(context,path,new JSONObject());
        if(!digest(target).equals(photo.getString("sha256"))) throw new IllegalStateException("Photo checksum mismatch");
        return target;
    }

    static String digest(File file) throws Exception {
        byte[] bytes=Files.readAllBytes(file.toPath()); byte[] hash=MessageDigest.getInstance("SHA-256").digest(bytes);
        StringBuilder text=new StringBuilder();for(byte b:hash) text.append(String.format(Locale.ROOT,"%02x",b&255));return text.toString();
    }

    static final class Result {
        final int[] indices=new int[3]; final String[] names=new String[3]; final double[] probability=new double[3];
        double forwardMs,totalMs;
        JSONObject json() throws Exception {
            return new JSONObject().put("top3",new JSONArray(indices)).put("dishes",new JSONArray(names)).put("probabilities",new JSONArray(probability))
                    .put("forward_ms",forwardMs).put("jpeg_to_top3_ms",totalMs);
        }
    }

    Result infer(int model, File photo) throws Exception {
        Result result=new Result();long start=SystemClock.elapsedRealtimeNanos();
        EValue tensor=EValue.from(Preprocess.fromJpeg(photo,null));
        long forward=SystemClock.elapsedRealtimeNanos();
        EValue[] output=modules[model].forward(tensor);
        long after=SystemClock.elapsedRealtimeNanos();
        float[] logits=output[0].toTensor().getDataAsFloatArray();
        if(logits.length!=101) throw new IllegalStateException("Wrong output shape");
        Arrays.fill(result.indices,-1);double maximum=-Double.MAX_VALUE;
        for(int i=0;i<logits.length;i++) {
            if(!Float.isFinite(logits[i])) throw new IllegalStateException("Non-finite output");
            maximum=Math.max(maximum,logits[i]);
            for(int k=0;k<3;k++) if(result.indices[k]<0||logits[i]>logits[result.indices[k]]) {
                for(int n=2;n>k;n--) result.indices[n]=result.indices[n-1];result.indices[k]=i;break;
            }
        }
        double sum=0;for(float logit:logits) sum+=Math.exp(logit-maximum);
        for(int k=0;k<3;k++) { result.names[k]=labels.get(result.indices[k]);result.probability[k]=Math.exp(logits[result.indices[k]]-maximum)/sum; }
        result.forwardMs=(after-forward)/1e6;result.totalMs=(SystemClock.elapsedRealtimeNanos()-start)/1e6;
        return result;
    }

    void saveResult(File photo, String id, Result[] results) throws Exception {
        JSONObject output=new JSONObject().put("photo_id",id).put("photo_sha256",digest(photo)).put("threads",4).put("batch",1)
                .put("device",Build.MODEL).put("timestamp",System.currentTimeMillis()).put("scope","Single interactive request, not a benchmark percentile");
        for(int i=0;i<2;i++) output.put(ROLES[i],results[i].json());
        Files.write(new File(context.getFilesDir(),"demo_result.json").toPath(),output.toString(2).getBytes(StandardCharsets.UTF_8));
    }

    void verifyAll(Consumer<String> progress) throws Exception {
        JSONArray photos=manifest.getJSONArray("photos");JSONArray rows=new JSONArray();int[] matches={0,0};
        for(int i=0;i<photos.length();i++) {
            JSONObject photo=photos.getJSONObject(i);File file=photoFile(photo);JSONObject row=new JSONObject().put("id",photo.getString("id"));
            for(int m=0;m<2;m++) {
                Result value=infer(m,file);JSONArray expected=photo.getJSONArray(ROLES[m]);boolean match=true;
                for(int k=0;k<3;k++) match &= value.indices[k]==expected.getInt(k);
                if(match)matches[m]++;row.put(ROLES[m],value.json().put("ordered_match",match));
            }
            rows.put(row);if(i%10==0) progress.accept("Проверяем набор: "+(i+1)+" / 101");
        }
        JSONObject output=new JSONObject().put("photos",photos.length()).put("matches",new JSONArray(matches)).put("device",Build.MODEL)
                .put("threads",4).put("batch",1).put("models",manifest.getJSONObject("models")).put("rows",rows);
        Files.write(new File(context.getFilesDir(),"demo_verification.json").toPath(),output.toString(2).getBytes(StandardCharsets.UTF_8));
        if(matches[0]!=101||matches[1]!=101)throw new IllegalStateException("Reference mismatch");
    }

    @Override public void close() { for(Module module:modules) if(module!=null)module.close(); }
}
