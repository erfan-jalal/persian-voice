# صدای فارسی

برنامهٔ محلی ویندوز برای ضبط میکروفن، تبدیل گفتار فارسی به متن و خواندن همان متن. پس از پایان ضبط، متن در ویرایشگر ظاهر می‌شود و صدا برای پخش یا دریافت WAV ساخته می‌شود. دکمهٔ «ساخت صدا» متن ویرایش‌شده یا متن واردشده را هم می‌خواند.

## آماده‌سازی در PowerShell

از ریشهٔ پروژه، با Python 3.12 نسخهٔ ۶۴ بیتی:

```powershell
Set-Location -LiteralPath 'F:\Work\Persian Voice'
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### استفاده از مدل گفتار موجود در PerMeet

این روش همان مدل givia v3 را از پوشهٔ موجود می‌خواند. وزن‌ها جابه‌جا یا دوباره دانلود نمی‌شوند. برای CUDA، DLLهای موجود در محیط PerMeet را به مسیر **همان جلسهٔ PowerShell** اضافه کنید.

```powershell
$permeetRoot = 'F:\Work\MeetAI'
$env:VOICE_STT_DIR = Join-Path $permeetRoot 'var\models\whisper-large-v3-turbo-persian-v3-ct2'
$voiceCudaDir = Join-Path $permeetRoot '.venv\Lib\site-packages\torch\lib'
$env:Path = "$voiceCudaDir;$env:Path"
```

اگر این DLLها در دسترس نیستند و CUDA 12 و cuDNN 9 از قبل روی `PATH` قرار ندارند، می‌توانید کتابخانه‌های CUDA را از wheel زیر تهیه کنید. برنامه در ویندوز مسیر `torch/lib` همین محیط را پیدا می‌کند.

```powershell
& .\.venv\Scripts\python.exe -m pip install 'torch==2.7.1+cu128' --index-url https://download.pytorch.org/whl/cu128
```

### مدل‌های خواندن متن

گزینهٔ پیش‌فرض رابط **tiny-ava / پریسا** است. از بخش «مدل خواندن» می‌توانید **OmniVoice** را هم انتخاب کنید. در tiny-ava صداهای پریسا و مانا، و در OmniVoice دو تنظیم صدای زن و مرد در دسترس‌اند.

tiny-ava روی CPU از فایل‌های `tiny-ava-v2.onnx`، `tiny-ava-v2.json` و دو فایل ONNX واج‌ساز در `models/bench-tiny-ava` استفاده می‌کند. OmniVoice با وزن‌های VOC و Python همان پروژه در یک فرایند محلی اجرا می‌شود. بارگذاری اولیهٔ OmniVoice ممکن است چند ده ثانیه طول بکشد و درخواست‌های بعدی از همان فرایند استفاده می‌کنند. در چیدمان فعلی دستگاه همهٔ این فایل‌ها موجودند. اگر محل مدل‌ها فرق دارد، مسیرها را با متغیرهای جدول پایین تنظیم کنید. [منابع فایل‌های مدل](benchmarks/README.md)

در API، همراه `text` می‌توان `engine` و `speaker` را فرستاد. مدل `tiny-ava` شناسه‌های `parisa` و `mana` و مدل `omnivoice` شناسه‌های `female` و `male` را می‌پذیرد. درخواست‌های قبلی که فقط `text` می‌فرستند همچنان از alifthi استفاده می‌کنند.

### دانلود گفتار در دستگاه بدون PerMeet

این بخش جایگزین استفاده از وزن موجود PerMeet است. ابتدا فایل‌های نسخهٔ v3 را بگیرید و یک بار به CTranslate2 تبدیل کنید. تبدیل به `transformers` و `torch` نیاز دارد. اگر `torch` را برای CUDA نصب کرده‌اید، دستور زیر از همان نصب استفاده می‌کند.

```powershell
& .\.venv\Scripts\python.exe -m pip install 'transformers[torch]==5.22.2'
& .\.venv\Scripts\hf.exe download givia/whisper-large-v3-turbo-persian config.json model.safetensors tokenizer.json preprocessor_config.json --revision 9626d38558f04c02f480b702c9db740eea567911 --local-dir .\models\givia-v3-source
& .\.venv\Scripts\ct2-transformers-converter.exe --model .\models\givia-v3-source --output_dir .\models\givia-v3-ct2 --copy_files tokenizer.json preprocessor_config.json --quantization float16
```

در حالت دانلود مستقل، `VOICE_STT_DIR` را روی `models/givia-v3-ct2` بگذارید یا از مقدار پیش‌فرض استفاده کنید.

## اجرای محلی

```powershell
& .\.venv\Scripts\python.exe -m uvicorn persian_voice.app:app --host 127.0.0.1 --port 8000
```

رابط را در [مرورگر محلی](http://127.0.0.1:8000/) باز کنید. بارگذاری مدل‌ها در اولین درخواست هر موتور انجام می‌شود. وجود فایل‌ها در `/api/status` قابل مشاهده است. این مسیر فقط وجود فایل‌ها را بررسی می‌کند. Uvicorn را با یک worker اجرا کنید تا وزن‌های STT یک بار در حافظهٔ GPU بار شوند. فایل ضبط و خروجی صوتی در حافظه پردازش می‌شوند. دریافت WAV با دکمهٔ رابط انجام می‌شود.

| متغیر محیطی | مقدار پیش‌فرض |
| --- | --- |
| `VOICE_STT_DIR` | `models/givia-v3-ct2` |
| `VOICE_STT_DEVICE` | `cuda` |
| `VOICE_STT_COMPUTE_TYPE` | `float16` برای CUDA و `int8` برای CPU |
| `VOICE_TINY_AVA_DIR` | `models/bench-tiny-ava` |
| `VOICE_OMNIVOICE_PYTHON` | `../VOC/VoiceOfCustomerAgent-Git/venv/Scripts/python.exe` |
| `VOICE_OMNIVOICE_DIR` | `../VOC/VoiceOfCustomerAgent-Git/ai_models/TTS/omnivoice-weights` |
| `VOICE_TTS_MODEL` | `models/alifthi/onnx/model.onnx` |
| `VOICE_TTS_SPEAKER` | `2`، مربوط به صدای `mana` |

## ساختار کد

- `app.py` رابط HTTP، بررسی ورودی، ارائهٔ فایل‌های رابط و پاسخ خطا را اداره می‌کند.
- `audio.py` صدای مرورگر را با PyAV به mono 16 kHz تبدیل می‌کند.
- `transcription.py` مدل محلی Faster-Whisper، تشخیص گفتار Silero و رونویسی فارسی را اداره می‌کند.
- `tiny_ava.py` واج‌سازی و ساخت WAV با tiny-ava را روی CPU انجام می‌دهد.
- `omni_voice.py` و `omni_worker.py` فرایند محلی OmniVoice و ساخت WAV با محیط GPU پروژهٔ VOC را اداره می‌کنند.
- `speech.py` اعتبارسنجی متن خواندنی و مسیر اولیهٔ خواندن با Piper را نگه می‌دارد.
- `persian_text.py` اصلاح نوشتاری محدود و تبدیل مواردی مانند عدد، تاریخ شمسی و ساعت برای خواندن را نگه می‌دارد. متن در ویرایشگر با تبدیل‌های مخصوص خواندن بازنویسی نمی‌شود.
- `web/assets/recorder.js` ضبط و نشانگر سطح صدا را مدیریت می‌کند. `web/assets/app.js` جریان رابط و ارتباط با سرویس را نگه می‌دارد.

مدل‌های پروژه [givia Persian Turbo](https://huggingface.co/givia/whisper-large-v3-turbo-persian)، [tiny-ava از مهدی الله‌یاری](https://huggingface.co/mehdi-hf/tiny-ava)، [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) و [Persian VITS از علی فتحی](https://huggingface.co/alifthi/persian-TTS) هستند. متن مجوز قلم وزیرمتن در [`OFL.txt`](persian_voice/web/assets/fonts/OFL.txt) همراه پروژه است. موتور [Piper](https://github.com/OHF-Voice/piper1-gpl) در مسیر اولیهٔ خواندن با مجوز GPL-3.0-or-later به کار می‌رود.
