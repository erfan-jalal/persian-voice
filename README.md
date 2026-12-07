# صدای فارسی

با «صدای فارسی» می‌توانید صدایتان را در مرورگر ضبط کنید، رونویسی فارسی را ویرایش کنید و همان متن را بشنوید یا به‌صورت WAV دریافت کنید. رونویسی با **givia Persian Turbo v3** و خوانش پیش‌فرض با **tiny-ava v2** انجام می‌شود. tiny-ava روی CPU اجرا می‌شود و دو صدای پریسا و مانا را دارد. **OmniVoice** یک گزینهٔ اختیاری برای سیستم‌های دارای GPU انویدیا است.

مدل‌ها از منابع عمومی دریافت می‌شوند و پس از نصب، ضبط، رونویسی و ساخت صدا روی دستگاه خودتان انجام می‌شود.

## نصب در ویندوز

این راهنما برای **Windows 10 یا 11 نسخهٔ x64** است. دستورها را در **PowerShell** اجرا کنید.

- **Python 3.12 x64** و **Git** را نصب کنید و در یک PowerShell تازه `py -3.12 --version` و `git --version` را بررسی کنید. اگر نصب Python شما فقط دستور `python` دارد، بعد از تأیید نسخهٔ ۳٫۱۲ با `python --version`، برای ساخت محیط از `python -m venv .venv` استفاده کنید. [نصب Python](https://www.python.org/downloads/release/python-31210/) · [نصب Git](https://git-scm.com/install/windows)
- بسته‌های باینری ویندوز به **Microsoft Visual C++ Redistributable x64** نیاز دارند. اگر از قبل روی سیستم نصب است، به مرحلهٔ بعد بروید. [دریافت از Microsoft](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
- برای نصب اولیه به اینترنت، `curl.exe` و حدود **۱۰ گیگابایت فضای آزاد** برای مسیر CPU نیاز دارید. وزن اولیهٔ givia حدود ۳٫۲ گیگابایت است و خروجی تبدیل، فضای جداگانه می‌گیرد. بسته‌های GPU و OmniVoice فضای بیشتری می‌خواهند. برای ضبط، یک مرورگر به‌روز و دسترسی میکروفن لازم است.

### ۱. دریافت کد و نصب وابستگی‌ها

```powershell
git clone https://github.com/erfan-jalal/persian-voice.git
if ($LASTEXITCODE -ne 0) { throw 'Git clone failed.' }
Set-Location -LiteralPath .\persian-voice

py -3.12 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt 'huggingface_hub==2.6.0'
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
```

### ۲. آماده‌کردن مدل گفتار به متن

برای آماده‌کردن مدل، **یکی از دو بستهٔ PyTorch زیر** را نصب کنید. اگر از سازگاری GPU مطمئن نیستید، با CPU شروع کنید. tiny-ava در هر دو حالت روی CPU کار می‌کند.

**CPU**

```powershell
& .\.venv\Scripts\python.exe -m pip install 'torch==2.7.1+cpu' --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw 'CPU PyTorch installation failed.' }
```

**GPU انویدیا** با درایور سازگار با CUDA 12.8. بستهٔ زیر DLLهای مورد نیاز cuBLAS و cuDNN را در محیط همین پروژه قرار می‌دهد.

```powershell
& .\.venv\Scripts\python.exe -m pip install 'torch==2.7.1+cu128' --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed.' }
& .\.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'CUDA check failed. Check the NVIDIA driver or use the CPU option.' }
```

پس از نصب موفق PyTorch، این بخش مشترک را اجرا کنید. دانلود و تبدیل فقط یک بار انجام می‌شود. در هر دو حالت، برنامه مدل تبدیل‌شده را از `models/givia-v3-ct2` می‌خواند.

```powershell
& .\.venv\Scripts\python.exe -m pip install 'transformers==5.22.2'
if ($LASTEXITCODE -ne 0) { throw 'Transformers installation failed.' }
& .\.venv\Scripts\hf.exe download givia/whisper-large-v3-turbo-persian config.json model.safetensors tokenizer.json preprocessor_config.json --revision 9626d38558f04c02f480b702c9db740eea567911 --local-dir .\models\givia-v3-source
if ($LASTEXITCODE -ne 0) { throw 'givia download failed.' }
& .\.venv\Scripts\ct2-transformers-converter.exe --model .\models\givia-v3-source --output_dir .\models\givia-v3-ct2 --copy_files tokenizer.json preprocessor_config.json --quantization float16
if ($LASTEXITCODE -ne 0) { throw 'givia conversion failed.' }
```

منابع [مدل givia](https://huggingface.co/givia/whisper-large-v3-turbo-persian/tree/v3) · [بسته‌های PyTorch برای ویندوز](https://pytorch.org/get-started/previous-versions/) · [روش تبدیل به CTranslate2](https://github.com/SYSTRAN/faster-whisper#model-conversion)

### ۳. دریافت مدل خواندن tiny-ava

چهار فایل مدل و واج‌ساز را در یک پوشه قرار دهید. مسیر پیش‌فرض برنامه `models/bench-tiny-ava` است.

```powershell
$tinyDir = '.\models\bench-tiny-ava'
& .\.venv\Scripts\hf.exe download mehdi-hf/tiny-ava onnx/tiny-ava-v2.onnx onnx/tiny-ava-v2.json --revision d1064f5a0b57a04b6d540588e0824e6ce259a7ab --local-dir $tinyDir
if ($LASTEXITCODE -ne 0) { throw 'tiny-ava download failed.' }
Copy-Item -LiteralPath "$tinyDir\onnx\tiny-ava-v2.onnx","$tinyDir\onnx\tiny-ava-v2.json" -Destination $tinyDir -Force

$g2pBase = 'https://raw.githubusercontent.com/mallahyari/tiny-ava/cfc21c2fda8c5808096db5e5fbb6d10ff36adbbf/demo/assets/g2p'
foreach ($file in @('g2p_encoder.onnx', 'g2p_decoder.onnx')) {
    curl.exe --fail --location --retry 2 --output (Join-Path $tinyDir $file) "$g2pBase/$file"
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $file" }
}
```

منابع [نسخهٔ v2 مدل tiny-ava](https://huggingface.co/mehdi-hf/tiny-ava/tree/d1064f5a0b57a04b6d540588e0824e6ce259a7ab/onnx) · [نسخهٔ ثابت فایل‌های واج‌ساز](https://github.com/mallahyari/tiny-ava/tree/cfc21c2fda8c5808096db5e5fbb6d10ff36adbbf/demo/assets/g2p)

### ۴. اجرای محلی

هر بار از ریشهٔ مخزن، بلوک مربوط به دستگاه خود را اجرا کنید. متغیرهای محیطی برای همان پنجرهٔ PowerShell تنظیم می‌شوند.

**اجرا با CPU**

```powershell
$env:VOICE_STT_DEVICE = 'cpu'
$env:VOICE_STT_COMPUTE_TYPE = 'int8'
& .\.venv\Scripts\python.exe -m uvicorn persian_voice.app:app --host 127.0.0.1 --port 8000
```

**اجرا با GPU انویدیا**

```powershell
$cudaDir = '.\.venv\Lib\site-packages\torch\lib'
foreach ($dll in @('cublas64_12.dll', 'cudnn64_9.dll')) {
    if (-not (Test-Path -LiteralPath (Join-Path $cudaDir $dll) -PathType Leaf)) {
        throw "Missing $dll. Install the CUDA PyTorch wheel from step 2."
    }
}
$cudaDir = (Resolve-Path -LiteralPath $cudaDir).Path
$env:Path = "$cudaDir;$env:Path"
$env:VOICE_STT_DEVICE = 'cuda'
$env:VOICE_STT_COMPUTE_TYPE = 'float16'
& .\.venv\Scripts\python.exe -m uvicorn persian_voice.app:app --host 127.0.0.1 --port 8000
```

بعد از شروع سرور، رابط را باز کنید و اجازهٔ دسترسی به میکروفن بدهید. یک جملهٔ کوتاه فارسی ضبط کنید. بعد از نمایش متن، گوینده را انتخاب کنید و «ساخت صدا» را بزنید تا هر دو مسیر را امتحان کنید. اولین درخواست هر مدل شامل زمان بارگذاری آن است. برای توقف سرور در همان پنجره `Ctrl+C` بزنید. [رابط محلی](http://127.0.0.1:8000/)

### اگر اجرا به مشکل خورد

| نشانه | بررسی |
| --- | --- |
| `stt_files_available` برابر `false` است. | دانلود givia و تبدیل به `models/givia-v3-ct2` را بررسی کنید. |
| `tiny-ava` در فهرست `voice_models` آماده نیست. | هر چهار فایل مرحلهٔ ۳ باید مستقیم داخل `models/bench-tiny-ava` باشند. |
| خطای `cublas64_12.dll` یا `cudnn64_9.dll` دیده می‌شود. | بستهٔ PyTorch بخش GPU را در `.venv` همین مخزن نصب و از بلوک «اجرا با GPU انویدیا» استفاده کنید. اگر بررسی CUDA موفق نشد، اجرای CPU هم با همین مدل تبدیل‌شده کار می‌کند. |
| دریافت بسته یا مدل با `ReadTimeout` قطع می‌شود. | برای دستور `pip install` مقدار `--timeout 90` را اضافه کنید. برای Hugging Face، در همان PowerShell دستور `$env:HF_HUB_DOWNLOAD_TIMEOUT = '90'` را اجرا کنید و دستور دانلود را دوباره بزنید. |
| پورت `8000` در حال استفاده است. | در دستور اجرا، `--port 8001` بگذارید و همین شماره را در نشانی مرورگر وارد کنید. |
| مرورگر ضبط را شروع نمی‌کند. | مجوز میکروفن را در تنظیمات مرورگر و Windows بررسی کنید و رابط را از نشانی محلی باز کنید. |

صفحهٔ وضعیت، وجود فایل‌ها و محیط اجرای هر موتور را گزارش می‌کند. برای سنجش کارکرد مدل، ضبط و خوانش آزمایشی را انجام دهید. فیلد `tts_files_available` مربوط به مدل اختیاری alifthi است. [صفحهٔ وضعیت](http://127.0.0.1:8000/api/status)

## نصب اختیاری OmniVoice

پس از نصب پایه، می‌توانید این موتور را برای خواندن روی **GPU انویدیا** اضافه کنید. یک محیط Python جداگانه در `models` ساخته می‌شود و حدود ۳٫۳ گیگابایت وزن و توکن‌ساز صوتی از مخزن عمومی OmniVoice دریافت می‌شود. رونویسی همچنان طبق گزینهٔ CPU یا GPU انتخابی شما اجرا می‌شود.

```powershell
& .\.venv\Scripts\python.exe -m venv .\models\omnivoice-venv
if ($LASTEXITCODE -ne 0) { throw 'OmniVoice environment creation failed.' }
$omniPython = '.\models\omnivoice-venv\Scripts\python.exe'
& $omniPython -m pip install 'torch==2.8.0+cu128' 'torchaudio==2.8.0+cu128' --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw 'OmniVoice CUDA dependencies failed.' }
& $omniPython -m pip install 'omnivoice==0.2.1' 'transformers==5.22.2' 'huggingface_hub==2.6.0'
if ($LASTEXITCODE -ne 0) { throw 'OmniVoice installation failed.' }
& $omniPython -c "import torch, torchaudio, omnivoice; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'OmniVoice CUDA check failed.' }

& .\.venv\Scripts\hf.exe download k2-fsa/OmniVoice --revision 3fc979d1cd72492cd679c5ac2611e0d7ac047ba1 --local-dir .\models\omnivoice
if ($LASTEXITCODE -ne 0) { throw 'OmniVoice download failed.' }
```

پس از نصب، سرور را دوباره راه‌اندازی کنید و در منوی «مدل خواندن»، OmniVoice و گویندهٔ دلخواه را انتخاب کنید. اگر با کمبود حافظهٔ GPU روبه‌رو شدید، ابتدا رونویسی CPU را امتحان کنید تا حافظهٔ GPU برای OmniVoice آزاد بماند. [راهنمای نصب OmniVoice](https://github.com/k2-fsa/OmniVoice#installation) · [وزن و توکن‌ساز عمومی مدل](https://huggingface.co/k2-fsa/OmniVoice/tree/3fc979d1cd72492cd679c5ac2611e0d7ac047ba1)

## تنظیمات و API

مسیرهای نسبی از ریشهٔ مخزن خوانده می‌شوند. متغیرهای محیطی را پیش از اجرای سرور تنظیم کنید.

| متغیر محیطی | مقدار پیش‌فرض |
| --- | --- |
| `VOICE_STT_DIR` | `models/givia-v3-ct2` |
| `VOICE_STT_DEVICE` | `cuda` |
| `VOICE_STT_COMPUTE_TYPE` | `float16` برای CUDA و `int8` برای CPU |
| `VOICE_TINY_AVA_DIR` | `models/bench-tiny-ava` |
| `VOICE_OMNIVOICE_PYTHON` | `models/omnivoice-venv/Scripts/python.exe` |
| `VOICE_OMNIVOICE_DIR` | `models/omnivoice` |
| `VOICE_TTS_MODEL` | `models/alifthi/onnx/model.onnx` |
| `VOICE_TTS_SPEAKER` | `2`، مربوط به صدای `mana` |

برای `POST /api/speech` بدنهٔ JSON شامل `text`، `engine` و `speaker` را بفرستید. `tiny-ava` گوینده‌های `parisa` و `mana` و `omnivoice` گزینه‌های `female` و `male` را می‌پذیرد. درخواست سازگار با نسخهٔ اولیه که فقط `text` دارد از مدل اختیاری alifthi استفاده می‌کند. دستور دریافت آن در راهنمای بنچمارک آمده است. [راهنمای بنچمارک](benchmarks/README.md)

## ساختار کد

- `app.py` رابط HTTP، بررسی ورودی، ارائهٔ فایل‌های رابط و پاسخ خطا را اداره می‌کند.
- `audio.py` صدای مرورگر را با PyAV به mono 16 kHz تبدیل می‌کند.
- `transcription.py` مدل محلی Faster-Whisper، تشخیص گفتار Silero و رونویسی فارسی را اداره می‌کند.
- `tiny_ava.py` واج‌سازی و ساخت WAV با tiny-ava را روی CPU انجام می‌دهد.
- `omni_voice.py` و `omni_worker.py` فرایند محلی OmniVoice و ساخت WAV با محیط GPU جداگانه را اداره می‌کنند.
- `speech.py` اعتبارسنجی متن خواندنی و مسیر اولیهٔ خواندن با Piper را نگه می‌دارد.
- `persian_text.py` اصلاح نوشتاری محدود و تبدیل مواردی مانند عدد، تاریخ شمسی و ساعت برای خواندن را نگه می‌دارد. متن در ویرایشگر با تبدیل‌های مخصوص خواندن بازنویسی نمی‌شود.
- `web/assets/recorder.js` ضبط و نشانگر سطح صدا را مدیریت می‌کند. `web/assets/app.js` جریان رابط و ارتباط با سرویس را نگه می‌دارد.

مدل‌های پروژه [givia Persian Turbo](https://huggingface.co/givia/whisper-large-v3-turbo-persian)، [tiny-ava از مهدی الله‌یاری](https://huggingface.co/mehdi-hf/tiny-ava)، [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) و [Persian VITS از علی فتحی](https://huggingface.co/alifthi/persian-TTS) هستند. متن مجوز قلم وزیرمتن در [`OFL.txt`](persian_voice/web/assets/fonts/OFL.txt) همراه پروژه است. موتور [Piper](https://github.com/OHF-Voice/piper1-gpl) در مسیر اولیهٔ خواندن با مجوز GPL-3.0-or-later به کار می‌رود.
