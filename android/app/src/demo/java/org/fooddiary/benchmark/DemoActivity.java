package org.fooddiary.benchmark;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.Intent;
import android.content.res.ColorStateList;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.text.Editable;
import android.text.TextWatcher;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;
import org.json.JSONArray;
import org.json.JSONObject;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Offline demonstration: real input selection, two on-device models, and separate measured evidence. */
public final class DemoActivity extends Activity {
    private static final int BG=Color.rgb(248,247,242),INK=Color.rgb(22,49,47),TEAL=Color.rgb(0,123,105),MUTED=Color.rgb(103,119,115),LINE=Color.rgb(221,228,220),PALE=Color.rgb(229,242,234);
    private static final int PICK=11,CAMERA=12;
    private final ExecutorService worker=Executors.newSingleThreadExecutor();
    private FrameLayout frame;
    private LinearLayout content;
    private JSONObject manifest, selected;
    private final List<JSONObject> photos=new ArrayList<>();
    private final Map<String,Bitmap> thumbnails=new HashMap<>();
    private final Map<String,String> displayLabels=new HashMap<>();
    private DemoEngine engine;
    private DemoEngine.Result[] results;
    private File imported;
    private boolean ready,busy,destroyed;
    private String screen="home",status="Подготавливаем модели…",source="Набор Food-101";
    private TextView statusView,runButton;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        frame=new FrameLayout(this);frame.setBackgroundColor(BG);setContentView(frame);
        frame.setOnApplyWindowInsetsListener((view,insets)->{view.setPadding(insets.getSystemWindowInsetLeft(),insets.getSystemWindowInsetTop(),insets.getSystemWindowInsetRight(),insets.getSystemWindowInsetBottom());return insets;});
        frame.requestApplyInsets();
        try {
            String[] ids=new String(readAsset("classes_food101.txt"),StandardCharsets.UTF_8).trim().split("\\r?\\n");
            String[] russian=new String(readAsset("classes_food101_ru.txt"),StandardCharsets.UTF_8).trim().split("\\r?\\n");
            if(ids.length!=101 || russian.length!=ids.length)throw new IllegalStateException("Wrong display label count");
            for(int i=0;i<ids.length;i++)displayLabels.put(ids[i],russian[i]);
            manifest=new JSONObject(new String(readAsset("demo.json"),StandardCharsets.UTF_8));
            JSONArray array=manifest.getJSONArray("photos");
            for(int i=0;i<array.length();i++)photos.add(array.getJSONObject(i));
            String wanted=getIntent().getStringExtra("photo");if(wanted==null)wanted=state==null?"pizza":state.getString("class","pizza");
            selected=photos.get(0);for(JSONObject photo:photos)if(photo.getString("class_name").equals(wanted))selected=photo;
            if(state!=null && state.getString("import")!=null){File restored=new File(state.getString("import"));if(restored.isFile()){imported=restored;source="Фото с устройства";}}
            engine=new DemoEngine(getApplicationContext(),manifest);renderHome();
            worker.execute(()->{
                try {
                    engine.load(this::updateStatus);
                    runOnUiThread(()->{if(destroyed)return;ready=true;updateStatus("Модели готовы · CPU, 4 потока");if(screen.equals("home"))renderHome();
                        if(getIntent().getBooleanExtra("verify_all",false))verifyAll();else if(getIntent().getBooleanExtra("analyze",false))analyze();});
                }catch(Exception error){fail("Не удалось загрузить модели",error);}
            });
        } catch(Exception error) {fail("Не удалось открыть приложение",error);}
    }

    @Override protected void onSaveInstanceState(Bundle state) {
        if(selected!=null)state.putString("class",selected.optString("class_name"));if(imported!=null)state.putString("import",imported.getPath());super.onSaveInstanceState(state);
    }
    @Override protected void onDestroy(){destroyed=true;worker.execute(()->{if(engine!=null)engine.close();});worker.shutdown();super.onDestroy();}
    @Override public void onBackPressed(){if(busy)return;if(!screen.equals("home"))renderHome();else super.onBackPressed();}

    private byte[] readAsset(String name)throws Exception {try(InputStream input=getAssets().open(name);java.io.ByteArrayOutputStream out=new java.io.ByteArrayOutputStream()){byte[] b=new byte[16384];int n;while((n=input.read(b))!=-1)out.write(b,0,n);return out.toByteArray();}}
    private int dp(float value){return Math.round(value*getResources().getDisplayMetrics().density);}
    private LinearLayout vertical(){LinearLayout v=new LinearLayout(this);v.setOrientation(LinearLayout.VERTICAL);return v;}
    private LinearLayout row(){LinearLayout v=new LinearLayout(this);v.setOrientation(LinearLayout.HORIZONTAL);v.setGravity(Gravity.CENTER_VERTICAL);return v;}
    private GradientDrawable shape(int color,int radius){GradientDrawable g=new GradientDrawable();g.setColor(color);g.setCornerRadius(dp(radius));return g;}
    private void card(View view,int color){GradientDrawable bg=shape(color,20);bg.setStroke(dp(1),LINE);view.setBackground(bg);view.setClipToOutline(true);}
    private TextView text(String value,int size,int color,boolean bold){TextView t=new TextView(this);t.setText(value);t.setTextSize(size);t.setTextColor(color);t.setFontFeatureSettings("tnum");t.setFontFeatureSettings("kern");t.setTypeface(Typeface.create(bold?"sans-serif-medium":"sans-serif",Typeface.NORMAL));t.setLineSpacing(dp(2),1);return t;}
    private void add(LinearLayout parent,View view,int margin){LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(-1,-2);p.topMargin=dp(margin);parent.addView(view,p);}
    private void gap(LinearLayout parent,int height){View v=new View(this);parent.addView(v,new LinearLayout.LayoutParams(1,dp(height)));}
    private TextView button(String label,String id,boolean primary,Runnable action){TextView b=text(label,15,primary?Color.WHITE:INK,true);b.setGravity(Gravity.CENTER);b.setPadding(dp(14),dp(15),dp(14),dp(15));b.setMinHeight(dp(52));GradientDrawable base=shape(primary?TEAL:Color.WHITE,15);if(!primary)base.setStroke(dp(1),LINE);b.setBackground(new RippleDrawable(ColorStateList.valueOf(0x22007B69),base,null));b.setContentDescription(id);b.setFocusable(true);b.setOnClickListener(v->{if(!busy)action.run();});return b;}
    private String title(String name){String local=displayLabels.get(name);if(local!=null)return local;String[] parts=name.replace('_',' ').split(" ");StringBuilder out=new StringBuilder();for(String p:parts){if(p.length()>0){if(out.length()>0)out.append(' ');out.append(Character.toUpperCase(p.charAt(0))).append(p.substring(1));}}return out.toString();}
    private String number(double value,int decimals){return String.format(new Locale("ru"),"%."+decimals+"f",value);}
    private void begin(String key){screen=key;statusView=null;runButton=null;frame.removeAllViews();ScrollView scroll=new ScrollView(this);scroll.setFillViewport(true);scroll.setClipToPadding(false);content=vertical();content.setPadding(dp(22),dp(14),dp(22),dp(28));scroll.addView(content);frame.addView(scroll,new FrameLayout.LayoutParams(-1,-1));}
    private void brand(boolean back){LinearLayout bar=row();TextView icon=text("◉",28,TEAL,true);bar.addView(icon,new LinearLayout.LayoutParams(dp(38),dp(42)));LinearLayout names=vertical();names.addView(text("Food Lens",23,INK,true));TextView small=text("РАСПОЗНАВАНИЕ БЛЮД",9,MUTED,true);small.setLetterSpacing(.14f);names.addView(small);bar.addView(names,new LinearLayout.LayoutParams(0,-2,1));if(back){TextView b=text("Назад",14,TEAL,true);b.setPadding(dp(12),dp(12),0,dp(12));b.setOnClickListener(v->{if(!busy)renderHome();});b.setContentDescription("demo_back");bar.addView(b);}add(content,bar,0);}
    private TextView pill(String label){TextView v=text(label,11,TEAL,true);v.setPadding(dp(10),dp(6),dp(10),dp(6));v.setBackground(shape(PALE,20));return v;}
    private Bitmap preview(JSONObject photo,int requested) throws Exception {BitmapFactory.Options bounds=new BitmapFactory.Options();bounds.inJustDecodeBounds=true;try(InputStream in=getAssets().open(photo.getString("asset"))){BitmapFactory.decodeStream(in,null,bounds);}BitmapFactory.Options opts=new BitmapFactory.Options();opts.inSampleSize=1;while(Math.max(bounds.outWidth,bounds.outHeight)/opts.inSampleSize>requested*2)opts.inSampleSize*=2;try(InputStream in=getAssets().open(photo.getString("asset"))){return BitmapFactory.decodeStream(in,null,opts);}}
    private ImageView photoView(int height){ImageView image=new ImageView(this);image.setScaleType(ImageView.ScaleType.CENTER_CROP);image.setContentDescription("Выбранное фото");image.setLayoutParams(new LinearLayout.LayoutParams(-1,dp(height)));image.setBackground(shape(Color.WHITE,18));image.setClipToOutline(true);try{image.setImageBitmap(imported!=null?BitmapFactory.decodeFile(imported.getPath()):preview(selected,900));}catch(Exception ignored){}return image;}

    private void renderHome(){
        begin("home");brand(false);add(content,text("Три подсказки\nк вашему фото",30,INK,true),23);
        add(content,text("Выберите блюдо и сравните две модели прямо на телефоне.",14,MUTED,false),8);
        LinearLayout hero=vertical();card(hero,Color.WHITE);hero.addView(photoView(220));LinearLayout caption=row();caption.setPadding(dp(14),dp(12),dp(14),dp(12));TextView name=text(imported==null?title(selected.optString("class_name")):"Ваше фото",18,INK,true);caption.addView(name,new LinearLayout.LayoutParams(0,-2,1));caption.addView(pill(imported==null?"FOOD-101":"НА УСТРОЙСТВЕ"));hero.addView(caption);add(content,hero,20);
        add(content,button("Выбрать фото из набора  ·  101", "demo_gallery",false,this::renderGallery),14);
        LinearLayout choices=row();TextView files=button("Выбрать файл","demo_files",false,this::pickFile);TextView camera=button("Снять фото","demo_camera",false,this::camera);
        LinearLayout.LayoutParams half=new LinearLayout.LayoutParams(0,-2,1);half.rightMargin=dp(5);choices.addView(files,half);LinearLayout.LayoutParams other=new LinearLayout.LayoutParams(0,-2,1);other.leftMargin=dp(5);choices.addView(camera,other);add(content,choices,9);
        runButton=button(busy?"Распознаём…":"Распознать и сравнить","demo_run",true,this::analyze);runButton.setEnabled(ready&&!busy);runButton.setAlpha(ready&&!busy?1:.55f);add(content,runButton,18);
        statusView=text(status,12,MUTED,false);statusView.setGravity(Gravity.CENTER);add(content,statusView,9);
        TextView metrics=text("Сравнить характеристики моделей  →",13,TEAL,true);metrics.setGravity(Gravity.CENTER);metrics.setPadding(0,dp(14),0,dp(10));metrics.setOnClickListener(v->{if(!busy)renderMetrics();});metrics.setContentDescription("demo_metrics");add(content,metrics,3);
        TextView foot=text("Без интернета. Фото остаётся на устройстве.",11,MUTED,false);foot.setGravity(Gravity.CENTER);add(content,foot,3);
    }

    private void renderGallery(){
        begin("gallery");brand(true);add(content,text("Выберите блюдо",28,INK,true),22);add(content,text("101 фото из Food-101. Все примеры уже в приложении.",14,MUTED,false),7);
        EditText search=new EditText(this);search.setSingleLine(true);search.setTextSize(16);search.setHint("Поиск по названию блюда");search.setHintTextColor(MUTED);search.setTextColor(INK);search.setPadding(dp(15),dp(12),dp(15),dp(12));search.setBackground(shape(Color.WHITE,13));search.setContentDescription("demo_search");add(content,search,18);
        LinearLayout grid=vertical();add(content,grid,16);populateGrid(grid,"");search.addTextChangedListener(new TextWatcher(){public void beforeTextChanged(CharSequence s,int a,int c,int f){}public void onTextChanged(CharSequence s,int a,int before,int count){populateGrid(grid,s.toString());}public void afterTextChanged(Editable e){}});
    }

    private void populateGrid(LinearLayout grid,String query){
        grid.removeAllViews();String needle=query.trim().toLowerCase(Locale.ROOT).replace('ё','е');LinearLayout line=null;int count=0;
        for(JSONObject photo:photos){String raw=photo.optString("class_name"),name=title(raw);String searchable=(name+" "+raw+" "+raw.replace('_',' ')).toLowerCase(Locale.ROOT).replace('ё','е');if(!searchable.contains(needle))continue;
            if(count%2==0){line=row();line.setGravity(Gravity.TOP);add(grid,line,count==0?0:12);}
            LinearLayout tile=vertical();card(tile,Color.WHITE);ImageView thumb=new ImageView(this);thumb.setScaleType(ImageView.ScaleType.CENTER_CROP);try{String key=photo.getString("asset");Bitmap cached=thumbnails.get(key);if(cached==null){cached=preview(photo,240);thumbnails.put(key,cached);}thumb.setImageBitmap(cached);}catch(Exception ignored){}tile.addView(thumb,new LinearLayout.LayoutParams(-1,dp(124)));TextView label=text(name,14,INK,true);label.setPadding(dp(12),dp(10),dp(8),dp(12));tile.addView(label);tile.setContentDescription("photo_"+photo.optString("class_name"));tile.setOnClickListener(v->{selected=photo;imported=null;results=null;source="Набор Food-101";getWindow().getDecorView().clearFocus();((android.view.inputmethod.InputMethodManager)getSystemService(INPUT_METHOD_SERVICE)).hideSoftInputFromWindow(v.getWindowToken(),0);renderHome();});
            LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(0,-2,1);if(count%2==0)p.rightMargin=dp(6);else p.leftMargin=dp(6);line.addView(tile,p);count++;
        }
        if(count%2==1)line.addView(new View(this),new LinearLayout.LayoutParams(0,1,1));if(count==0)add(grid,text("Ничего не найдено. Попробуйте другое название на русском или английском.",15,MUTED,false),10);
    }

    private void analyze(){
        if(!ready||busy)return;busy=true;results=null;status="Обе модели обрабатывают одно фото…";renderHome();
        final JSONObject chosen=selected;final File own=imported;
        worker.execute(()->{try{File file=own==null?engine.photoFile(chosen):own;DemoEngine.Result[] value={engine.infer(0,file),engine.infer(1,file)};engine.saveResult(file,own==null?chosen.getString("id"):"imported",value);runOnUiThread(()->{if(destroyed)return;results=value;busy=false;status="Модели готовы · CPU, 4 потока";renderResults();});}catch(Exception error){fail("Не удалось распознать фото",error);}});
    }

    private void renderResults(){
        begin("results");brand(true);add(content,text("Одно фото. Две модели.",26,INK,true),21);add(content,text(imported==null?"В наборе: "+title(selected.optString("class_name")):"Фото с устройства",13,MUTED,false),6);add(content,photoView(175),16);
        LinearLayout models=row();models.setGravity(Gravity.TOP);
        for(int m=0;m<2;m++){LinearLayout panel=vertical();card(panel,m==1?PALE:Color.WHITE);panel.setPadding(dp(12),dp(14),dp(12),dp(14));TextView tag=text(m==0?"ИСХОДНАЯ":"ФИНАЛЬНАЯ",10,m==1?TEAL:MUTED,true);tag.setLetterSpacing(.10f);panel.addView(tag);add(panel,text(m==0?"ResNet-50":"ResNet-18",19,INK,true),5);add(panel,text(m==0?"FP32":"Дистилляция + INT8",11,MUTED,false),2);
            for(int k=0;k<3;k++){TextView dish=text((k+1)+"  "+title(results[m].names[k]),14,INK,k==0);dish.setLines(2);dish.setEllipsize(android.text.TextUtils.TruncateAt.END);dish.setContentDescription(title(results[m].names[k]));add(panel,dish,k==0?17:10);TextView confidence=text(number(results[m].probability[k]*100,1)+"%",11,MUTED,false);add(panel,confidence,1);}
            View divider=new View(this);divider.setBackgroundColor(LINE);LinearLayout.LayoutParams d=new LinearLayout.LayoutParams(-1,dp(1));d.topMargin=dp(14);d.bottomMargin=dp(10);panel.addView(divider,d);
            panel.addView(text(number(results[m].forwardMs,2)+" мс",23,m==1?TEAL:INK,true));add(panel,text("Прямой проход",10,MUTED,false),1);add(panel,text(number(results[m].totalMs,2)+" мс",17,INK,true),10);add(panel,text("Фото → три подсказки",10,MUTED,false),1);
            LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(0,-2,1);if(m==0)p.rightMargin=dp(5);else p.leftMargin=dp(5);models.addView(panel,p);
        }
        add(content,models,16);add(content,text("Время этого запуска, не медиана. Проценты — оценки softmax модели.",11,MUTED,false),10);
        add(content,button("Сравнить метрики моделей","demo_metrics",true,this::renderMetrics),17);add(content,button("Выбрать другое фото","demo_again",false,this::renderGallery),9);
    }

    private void renderMetrics(){
        begin("metrics");brand(true);add(content,text("Что дало ускорение",28,INK,true),22);add(content,text("Сохранённые результаты эксперимента на Galaxy S24+",14,MUTED,false),7);
        LinearLayout banner=vertical();banner.setPadding(dp(18),dp(17),dp(18),dp(17));banner.setBackground(shape(INK,19));banner.addView(text("В 5,53 раза быстрее",27,Color.WHITE,true));add(banner,text("по p95 полного запроса",13,0xFFD8E9DE,false),4);add(banner,text("Цена: −1,56 п.п. top-3 к исходной модели",13,0xFFF5BF78,true),10);add(content,banner,19);
        LinearLayout comparison=vertical();card(comparison,Color.WHITE);comparison.setPadding(dp(13),dp(12),dp(13),dp(12));LinearLayout heads=row();heads.addView(text("",12,MUTED,false),new LinearLayout.LayoutParams(0,-2,1.4f));for(String h:new String[]{"ResNet-50\nFP32","ResNet-18\nINT8"}){TextView t=text(h,13,INK,true);t.setGravity(Gravity.CENTER);heads.addView(t,new LinearLayout.LayoutParams(0,-2,1));}comparison.addView(heads);
        try{
            JSONObject teacher=manifest.getJSONObject("models").getJSONObject("teacher"),student=manifest.getJSONObject("models").getJSONObject("resnet18_int8");
            metricRow(comparison,"Top-3, %",teacher.getDouble("top3_percent"),student.getDouble("top3_percent"),3);
            metricRow(comparison,"Top-1, %",teacher.getDouble("top1_percent"),student.getDouble("top1_percent"),3);
            metricRow(comparison,"Прямой проход\nмедиана, мс",teacher.getDouble("median_forward_ms"),student.getDouble("median_forward_ms"),2);
            metricRow(comparison,"Полный запрос\np95, мс",teacher.getDouble("p95_jpeg_to_top3_ms"),student.getDouble("p95_jpeg_to_top3_ms"),2);
            metricRow(comparison,"Файл модели\nМБ",teacher.getDouble("export_mb"),student.getDouble("export_mb"),2);
            metricRow(comparison,"Память PSS¹\nМиБ",teacher.getDouble("sampled_peak_pss_mib_mean"),student.getDouble("sampled_peak_pss_mib_mean"),2);
        }catch(Exception error){throw new RuntimeException(error);}
        add(content,comparison,18);add(content,text("Качество: все 25 250 тестовых фото Food-101. Задержка: 303 запроса на модель, CPU, 4 потока, batch 1, после прогрева.",12,MUTED,false),13);
        add(content,text("¹ Среднее трёх наблюдавшихся пиков PSS. Память измерена отдельно, с одной моделью в процессе. Короткие пики между чтениями могли быть пропущены.",11,MUTED,false),9);
        add(content,button(results==null?"Вернуться к фото":"Вернуться к результату","demo_back_results",true,()->{if(results!=null)renderResults();else renderHome();}),19);
    }
    private void metricRow(LinearLayout parent,String label,double left,double right,int decimals){LinearLayout row=row();row.setPadding(0,dp(12),0,dp(12));TextView l=text(label,12,MUTED,false);row.addView(l,new LinearLayout.LayoutParams(0,-2,1.4f));TextView a=text(number(left,decimals),16,INK,true),b=text(number(right,decimals),16,TEAL,true);a.setGravity(Gravity.CENTER);b.setGravity(Gravity.CENTER);row.addView(a,new LinearLayout.LayoutParams(0,-2,1));row.addView(b,new LinearLayout.LayoutParams(0,-2,1));View line=new View(this);line.setBackgroundColor(LINE);parent.addView(line,new LinearLayout.LayoutParams(-1,dp(1)));parent.addView(row);}

    private void pickFile(){Intent intent=new Intent(Intent.ACTION_OPEN_DOCUMENT);intent.setType("image/*");intent.addCategory(Intent.CATEGORY_OPENABLE);try{startActivityForResult(intent,PICK);}catch(Exception error){fail("Не найдено приложение для выбора файлов",error);}}
    private void camera(){Intent intent=new Intent(MediaStore.ACTION_IMAGE_CAPTURE);Uri uri=Uri.parse("content://"+getPackageName()+".camera/capture.jpg");intent.putExtra(MediaStore.EXTRA_OUTPUT,uri);intent.setClipData(ClipData.newRawUri("Photo",uri));intent.addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION|Intent.FLAG_GRANT_READ_URI_PERMISSION);try{startActivityForResult(intent,CAMERA);}catch(Exception error){new AlertDialog.Builder(this).setTitle("Камера недоступна").setMessage("Выберите фото из набора или файл на устройстве.").setPositiveButton("Понятно",null).show();}}
    @Override protected void onActivityResult(int request,int result,Intent data){super.onActivityResult(request,result,data);if(result!=RESULT_OK)return;if(request==PICK && data!=null && data.getData()!=null)importPhoto(data.getData());else if(request==CAMERA)importPhoto(Uri.fromFile(new File(getCacheDir(),"camera-capture.jpg")));}
    private void importPhoto(Uri uri){busy=true;status="Подготавливаем фото…";renderHome();worker.execute(()->{try{File original=new File(getCacheDir(),"import-source");try(InputStream in=getContentResolver().openInputStream(uri);FileOutputStream out=new FileOutputStream(original)){if(in==null)throw new IllegalArgumentException("Image not available");byte[] b=new byte[65536];int n;long total=0;while((n=in.read(b))!=-1){total+=n;if(total>80L*1024*1024)throw new IllegalArgumentException("Image too large");out.write(b,0,n);}}
            BitmapFactory.Options bounds=new BitmapFactory.Options();bounds.inJustDecodeBounds=true;BitmapFactory.decodeFile(original.getPath(),bounds);if(bounds.outWidth<1||bounds.outHeight<1)throw new IllegalArgumentException("Not an image");BitmapFactory.Options opts=new BitmapFactory.Options();opts.inSampleSize=1;while(Math.max(bounds.outWidth,bounds.outHeight)/opts.inSampleSize>2048)opts.inSampleSize*=2;Bitmap image=BitmapFactory.decodeFile(original.getPath(),opts);if(image==null)throw new IllegalArgumentException("Image decoding failed");
            int orientation=ExifInterface.ORIENTATION_NORMAL;try{orientation=new ExifInterface(original.getPath()).getAttributeInt(ExifInterface.TAG_ORIENTATION,ExifInterface.ORIENTATION_NORMAL);}catch(Exception ignored){}Matrix matrix=new Matrix();switch(orientation){case 2:matrix.setScale(-1,1);break;case 3:matrix.setRotate(180);break;case 4:matrix.setScale(1,-1);break;case 5:matrix.setRotate(90);matrix.postScale(-1,1);break;case 6:matrix.setRotate(90);break;case 7:matrix.setRotate(-90);matrix.postScale(-1,1);break;case 8:matrix.setRotate(-90);break;}
            Bitmap upright=Bitmap.createBitmap(image,0,0,image.getWidth(),image.getHeight(),matrix,true);File normalized=new File(getFilesDir(),"selected-photo.jpg");try(FileOutputStream out=new FileOutputStream(normalized)){if(!upright.compress(Bitmap.CompressFormat.JPEG,98,out))throw new IllegalArgumentException("Cannot save image");}if(upright!=image)upright.recycle();image.recycle();
            runOnUiThread(()->{if(destroyed)return;imported=normalized;results=null;busy=false;source="Фото с устройства";status=ready?"Модели готовы · CPU, 4 потока":"Подготавливаем модели…";renderHome();});
        }catch(Exception error){fail("Не удалось открыть фото",error);}});}
    private void updateStatus(String value){status=value;runOnUiThread(()->{if(statusView!=null)statusView.setText(value);});}
    private void fail(String heading,Exception error){android.util.Log.e("FoodLens",heading,error);runOnUiThread(()->{if(destroyed)return;busy=false;status=heading;if(manifest!=null)renderHome();new AlertDialog.Builder(this).setTitle(heading).setMessage("Попробуйте выбрать другое фото или перезапустить приложение.").setPositiveButton("Понятно",null).show();});}
    private void verifyAll(){busy=true;updateStatus("Проверяем все 101 фото…");worker.execute(()->{try{engine.verifyAll(this::updateStatus);runOnUiThread(()->{busy=false;status="Проверка: 101/101 для обеих моделей";renderHome();Toast.makeText(this,status,Toast.LENGTH_LONG).show();});}catch(Exception error){fail("Проверка не пройдена",error);}});}
}
