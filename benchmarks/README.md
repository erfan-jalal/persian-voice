# آزمون محلی خوانش فارسی

مجموعهٔ `tts_cases.json` شامل ۱۸ متن ساختگی برای مقایسهٔ مدل‌ها و گوینده‌هاست. `tts_holdout.json` هشت متن جدا برای بررسی تنظیمات نهایی دارد. پوشهٔ ورودی یا خروجی را خارج از وزن‌های مدل انتخاب کنید. مراحل آزمون هیچ سرویس HTTP را راه‌اندازی نمی‌کنند.

## ساخت نمونه‌های صوتی

دستورها در ریشهٔ Persian Voice و PowerShell اجرا می‌شوند. مسیرها را در صورت تفاوت محل نصب تنظیم کنید.

```powershell
$voiceBenchmark = Join-Path (Get-Location) 'models\tts-evaluation'
$vocPython = 'F:\Work\VOC\VoiceOfCustomerAgent-Git\venv\Scripts\python.exe'
$omniWeights = 'F:\Work\VOC\VoiceOfCustomerAgent-Git\ai_models\TTS\omnivoice-weights'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'

& .\.venv\Scripts\python.exe -B benchmarks/tts_eval.py piper --out $voiceBenchmark
& $vocPython -B benchmarks/tts_eval.py omni --out $voiceBenchmark --omni-dir $omniWeights --omni-steps 32 16
& .\.venv\Scripts\python.exe -B benchmarks/tts_eval.py tiny --out $voiceBenchmark --tiny-dir models/bench-tiny-ava
```

مرحلهٔ tiny-ava به `tiny-ava-v2.onnx` و `tiny-ava-v2.json` از [مدل tiny-ava](https://huggingface.co/mehdi-hf/tiny-ava/tree/main/onnx) و `g2p_encoder.onnx` و `g2p_decoder.onnx` از [دموی مرجع سازنده](https://github.com/mallahyari/tiny-ava/tree/main/demo/assets/g2p) نیاز دارد. اسکریپت بخش فارسی تبدیل متن به واج همان دمو را با ONNX Runtime روی CPU اجرا می‌کند.

```powershell
$extraCases = Join-Path $voiceBenchmark 'holdout'
& $vocPython -B benchmarks/tts_eval.py omni --out $extraCases --omni-dir $omniWeights --voice female --omni-steps 32 16 --seed 4207 --cases benchmarks/tts_holdout.json
& $vocPython -B benchmarks/tts_eval.py omni --out $extraCases --omni-dir $omniWeights --voice female --omni-steps 32 --seed 4207 --cases benchmarks/tts_holdout.json --native-normalization
```

## امتیازدهی

برای بازشناسی همهٔ خروجی‌ها از یک مدل givia v3 و تنظیم ثابت استفاده می‌کنیم. مرحلهٔ امتیازدهی را پس از اتمام ساخت نمونه‌ها اجرا کنید تا مدل‌ها برای GPU با هم رقابت نکنند.

```powershell
$env:VOICE_STT_DIR = 'F:\Work\MeetAI\var\models\whisper-large-v3-turbo-persian-v3-ct2'
$voiceCuda = 'F:\Work\MeetAI\.venv\Lib\site-packages\torch\lib'
$env:Path = "$voiceCuda;$env:Path"
& .\.venv\Scripts\python.exe -B benchmarks/tts_eval.py score --out $voiceBenchmark
& .\.venv\Scripts\python.exe -B benchmarks/tts_eval.py score --out $extraCases
```

`summary.csv` امتیاز هر گوینده و `results.json` متن بازشناسی‌شده و عبارت‌های هدف پیدا‌نشده را نگه می‌دارند. CER فاصله و اعراب را کنار می‌گذارد. برای سنجش واژه‌ها، فاصله و نیم‌فاصله به مرز واژه تبدیل می‌شوند. زمان ساخت صدا پس از یک اجرای گرم‌کن اندازه‌گیری می‌شود و شامل تولید WAV است. زمان بارگذاری و بازشناسی در این زمان حساب نمی‌شود.

خطای بازشناسی می‌تواند از موتور خوانش، مدل رونویسی یا هر دو بیاید. این امتیاز طبیعی‌بودن، آهنگ جمله یا درستی مصوت‌های کوتاه را اندازه نمی‌گیرد. برای این موارد به فایل WAV خود جمله گوش دهید. اگر یک عبارت در فایل درست شنیده می‌شود ولی در `misses` آمده، خروجی رونویسی را هم بررسی کنید.
