# آزمون محلی خوانش فارسی

مجموعهٔ `tts_cases.json` شامل ۱۸ متن ساختگی برای مقایسهٔ مدل‌ها و گوینده‌هاست. `tts_holdout.json` هشت متن جدا برای بررسی تنظیمات نهایی دارد. پوشهٔ ورودی یا خروجی را خارج از وزن‌های مدل انتخاب کنید. مراحل آزمون هیچ سرویس HTTP را راه‌اندازی نمی‌کنند.

## ساخت نمونه‌های صوتی

دستورها در ریشهٔ مخزن و در PowerShell اجرا می‌شوند. ابتدا مدل‌هایی را که می‌خواهید ارزیابی کنید طبق راهنمای نصب پروژه آماده کنید. [راهنمای نصب](../README.md)

برای آزمودن alifthi یا استفاده از مسیر سازگار با API اولیه، یک بار پیش از فعال کردن حالت آفلاین وزن عمومی آن را دانلود کنید. [مدل عمومی alifthi](https://huggingface.co/alifthi/persian-TTS)

```powershell
& .\.venv\Scripts\hf.exe download alifthi/persian-TTS onnx/model.onnx onnx/model.onnx.json --revision 6187d7638c4f22ec8b1ab79a07f7f369ffd94661 --local-dir .\models\alifthi
```

```powershell
$voiceBenchmark = '.\models\tts-evaluation'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'

& .\.venv\Scripts\python.exe -B benchmarks/tts_eval.py tiny --out $voiceBenchmark --tiny-dir .\models\bench-tiny-ava
```

اگر OmniVoice را نصب کرده‌اید، آزمون اصلی و مجموعهٔ تکمیلی را با دستورهای زیر اجرا کنید.

```powershell
$omniPython = '.\models\omnivoice-venv\Scripts\python.exe'
$omniWeights = '.\models\omnivoice'
$extraCases = Join-Path $voiceBenchmark 'holdout'

& $omniPython -B benchmarks/tts_eval.py omni --out $voiceBenchmark --omni-dir $omniWeights --omni-steps 32 16
& .\.venv\Scripts\python.exe -B benchmarks/tts_eval.py tiny --out $extraCases --tiny-dir .\models\bench-tiny-ava --cases benchmarks/tts_holdout.json
& $omniPython -B benchmarks/tts_eval.py omni --out $extraCases --omni-dir $omniWeights --voice female --omni-steps 32 16 --seed 4207 --cases benchmarks/tts_holdout.json
& $omniPython -B benchmarks/tts_eval.py omni --out $extraCases --omni-dir $omniWeights --voice female --omni-steps 32 --seed 4207 --cases benchmarks/tts_holdout.json --native-normalization
```

اگر وزن alifthi را دانلود کرده‌اید، نمونه‌های آن را هم به آزمون اضافه کنید.

```powershell
& .\.venv\Scripts\python.exe -B benchmarks/tts_eval.py piper --out $voiceBenchmark
```

## امتیازدهی

برای بازشناسی همهٔ خروجی‌ها از یک مدل givia v3 و تنظیم ثابت استفاده می‌کنیم. مرحلهٔ امتیازدهی را پس از اتمام ساخت نمونه‌ها اجرا کنید تا مدل‌ها برای GPU با هم رقابت نکنند. اگر رونویسی را برای CPU آماده کرده‌اید، در همین PowerShell متغیر `VOICE_STT_DEVICE` را روی `cpu` تنظیم کنید.

```powershell
& .\.venv\Scripts\python.exe -B benchmarks/tts_eval.py score --out $voiceBenchmark
if ($extraCases -and (Test-Path -LiteralPath $extraCases)) {
    & .\.venv\Scripts\python.exe -B benchmarks/tts_eval.py score --out $extraCases
}
```

`summary.csv` امتیاز هر گوینده و `results.json` متن بازشناسی‌شده و عبارت‌های هدف پیدا‌نشده را نگه می‌دارند. CER فاصله و اعراب را کنار می‌گذارد. برای سنجش واژه‌ها، فاصله و نیم‌فاصله به مرز واژه تبدیل می‌شوند. زمان ساخت صدا پس از یک اجرای گرم‌کن اندازه‌گیری می‌شود و شامل تولید WAV است. زمان بارگذاری و بازشناسی در این زمان حساب نمی‌شود.

خطای بازشناسی می‌تواند از موتور خوانش، مدل رونویسی یا هر دو بیاید. این امتیاز طبیعی‌بودن، آهنگ جمله یا درستی مصوت‌های کوتاه را اندازه نمی‌گیرد. برای این موارد به فایل WAV خود جمله گوش دهید. اگر یک عبارت در فایل درست شنیده می‌شود ولی در `misses` آمده، خروجی رونویسی را هم بررسی کنید.
