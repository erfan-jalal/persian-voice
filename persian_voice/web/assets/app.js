import { canRecord, startCapture } from "./recorder.js";

const ui = {
  recorder: document.querySelector(".recorder"),
  record: document.querySelector("#record-button"),
  recordLabel: document.querySelector("#record-label"),
  recordStatus: document.querySelector("#record-status"),
  recordLimit: document.querySelector("#record-limit"),
  retry: document.querySelector("#retry-button"),
  time: document.querySelector("#record-time"),
  meter: document.querySelector("#meter"),
  transcript: document.querySelector("#transcript"),
  copy: document.querySelector("#copy-button"),
  voiceModel: document.querySelector("#voice-model"),
  voiceSpeaker: document.querySelector("#voice-speaker"),
  speak: document.querySelector("#speak-button"),
  speechStatus: document.querySelector("#speech-status"),
  playback: document.querySelector("#playback"),
  player: document.querySelector("#player"),
  save: document.querySelector("#save-audio"),
  error: document.querySelector("#error-message"),
};

const number = new Intl.NumberFormat("fa-IR");
const twoDigits = new Intl.NumberFormat("fa-IR", { minimumIntegerDigits: 2 });
const bars = Array.from({ length: 25 }, () => document.createElement("i"));
const levels = bars.map(() => 0);
ui.meter.append(...bars);

let config;
let mode = "idle";
let capture;
let recordTimer;
let stopTimer;
let recording;
let retryAudio = false;
let audioUrl;

function showError(message = "") {
  ui.error.textContent = message;
  ui.error.hidden = !message;
}

function selectedModel() {
  return config?.voice_models?.find((model) => model.id === ui.voiceModel.value);
}

function updateSpeakers() {
  const model = selectedModel();
  const speakers = model?.speakers.map((speaker) => new Option(speaker.label, speaker.id)) ?? [];
  ui.voiceSpeaker.replaceChildren(...(speakers.length ? speakers : [new Option("گوینده‌ای در دسترس نیست", "")]));
}

function setVoiceModels() {
  const models = config.voice_models ?? [];
  const options = models.map((model) => {
    const option = new Option(model.available ? model.label : `${model.label} (آماده نیست)`, model.id);
    option.disabled = !model.available;
    return option;
  });
  const firstAvailable = models.find((model) => model.available);
  if (!firstAvailable) options.unshift(new Option("مدلی در دسترس نیست", ""));
  ui.voiceModel.replaceChildren(...options);
  ui.voiceModel.value = firstAvailable?.id ?? "";
  updateSpeakers();
}

function renderControls() {
  const idle = mode === "idle";
  const recordingNow = mode === "recording";
  const textLength = ui.transcript.value.trim().length;
  const modelReady = selectedModel()?.available;
  ui.recorder.dataset.mode = mode;
  ui.record.disabled = !recordingNow && !(idle && config?.stt_files_available && canRecord());
  ui.recordLabel.textContent = recordingNow ? "پایان ضبط" : "شروع ضبط";
  ui.transcript.readOnly = !idle;
  ui.copy.disabled = !textLength;
  ui.voiceModel.disabled = !idle || !config?.voice_models?.some((model) => model.available);
  ui.voiceSpeaker.disabled = !idle || !modelReady;
  ui.speak.disabled = !idle || !modelReady || !textLength || textLength > config.max_text_length;
  ui.retry.hidden = !retryAudio;
  ui.retry.disabled = !idle;
  ui.playback.hidden = !audioUrl || !idle;
}

function setMode(nextMode) {
  mode = nextMode;
  renderControls();
}

function setTime(seconds) {
  ui.time.textContent = `${twoDigits.format(Math.floor(seconds / 60))}:${twoDigits.format(seconds % 60)}`;
}

function updateMeter(level) {
  levels.shift();
  levels.push(level);
  bars.forEach((bar, index) => {
    bar.style.transform = `scaleY(${Math.max(.10, levels[index])})`;
  });
}

function resetCapture() {
  clearInterval(recordTimer);
  clearTimeout(stopTimer);
  capture = undefined;
  levels.fill(0);
  updateMeter(0);
}

function clearSpeech() {
  if (!audioUrl) return;
  ui.player.pause();
  ui.player.removeAttribute("src");
  ui.player.load();
  ui.save.removeAttribute("href");
  ui.playback.hidden = true;
  URL.revokeObjectURL(audioUrl);
  audioUrl = undefined;
}

async function request(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : "درخواست انجام نشد.");
  }
  return response;
}

function requestError(error) {
  return error instanceof TypeError ? "ارتباط با برنامهٔ محلی برقرار نشد." : error.message;
}

function promptForSpeech() {
  if (config && !selectedModel()?.available) {
    ui.speechStatus.textContent = "مدل خواندن متن هنوز آماده نیست.";
  } else if (config && ui.transcript.value.trim().length > config.max_text_length) {
    ui.speechStatus.textContent = `حد ساخت صدا ${number.format(config.max_text_length)} نویسه است.`;
  } else {
    ui.speechStatus.textContent = ui.transcript.value.trim() ? "آمادهٔ خواندن متن" : "";
  }
}

async function synthesize() {
  const text = ui.transcript.value.trim();
  const model = selectedModel();
  if (!model?.available || !text || text.length > config.max_text_length) {
    promptForSpeech();
    return;
  }
  showError();
  clearSpeech();
  setMode("speaking");
  ui.speechStatus.textContent = "در حال ساخت صدا…";
  const slowStart = model.id === "omnivoice" ? setTimeout(() => {
    ui.speechStatus.textContent = "در حال ساخت صدا… بارگذاری اولیهٔ OmniVoice ممکن است کمی طول بکشد.";
  }, 4000) : undefined;

  try {
    const response = await request("/api/speech", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, engine: model.id, speaker: ui.voiceSpeaker.value }),
    });
    const audio = await response.blob();
    audioUrl = URL.createObjectURL(audio);
    ui.player.src = audioUrl;
    ui.save.href = audioUrl;
    ui.playback.hidden = false;
    ui.speechStatus.textContent = "صدا آمادهٔ پخش است.";
  } catch (error) {
    ui.speechStatus.textContent = "ساخت صدا انجام نشد.";
    showError(requestError(error));
  } finally {
    clearTimeout(slowStart);
    setMode("idle");
  }
}

async function transcribe() {
  retryAudio = false;
  showError();
  if (!recording?.size) {
    ui.recordStatus.textContent = "صدایی ضبط نشد. دوباره ضبط کنید.";
    setMode("idle");
    return;
  }
  setMode("transcribing");
  ui.recordStatus.textContent = "در حال تبدیل ضبط به متن…";

  let text;
  try {
    const response = await request("/api/transcriptions", { method: "POST", body: recording });
    ({ text } = await response.json());
  } catch (error) {
    retryAudio = true;
    ui.recordStatus.textContent = "تبدیل ضبط انجام نشد.";
    showError(requestError(error));
    setMode("idle");
    return;
  }

  recording = undefined;
  if (!text) {
    ui.recordStatus.textContent = "گفتاری تشخیص داده نشد. دوباره ضبط کنید.";
    setMode("idle");
    return;
  }

  clearSpeech();
  ui.transcript.value = text;
  ui.recordStatus.textContent = "متن ضبط آماده است.";
  setMode("idle");
  await synthesize();
}

function finishRecording() {
  if (mode !== "recording") return;
  setMode("stopping");
  ui.recordStatus.textContent = "در حال آماده‌سازی ضبط…";
  capture.stop();
}

async function beginRecording() {
  showError();
  ui.player.pause();
  setMode("requesting");
  ui.recordStatus.textContent = "در انتظار دسترسی به میکروفن…";

  try {
    capture = await startCapture({
      onLevel: updateMeter,
      onStop(audio) {
        resetCapture();
        recording = audio;
        void transcribe();
      },
      onError(message) {
        resetCapture();
        ui.recordStatus.textContent = "ضبط متوقف شد.";
        setMode("idle");
        showError(message);
      },
    });
  } catch (error) {
    const messages = {
      NotAllowedError: "دسترسی به میکروفن را در تنظیمات مرورگر فعال کنید.",
      NotFoundError: "میکروفنی پیدا نشد.",
      NotReadableError: "میکروفن در دسترس نیست. اتصال آن را بررسی کنید.",
    };
    ui.recordStatus.textContent = "ضبط شروع نشد.";
    showError(messages[error.name] ?? "مرورگر نتوانست ضبط را شروع کند.");
    setMode("idle");
    return;
  }

  recording = undefined;
  retryAudio = false;
  setTime(0);
  const startTime = performance.now();
  const limit = config.max_recording_seconds;
  recordTimer = setInterval(() => {
    setTime(Math.min(limit, Math.floor((performance.now() - startTime) / 1000)));
  }, 250);
  stopTimer = setTimeout(finishRecording, limit * 1000);
  ui.recordStatus.textContent = "در حال ضبط…";
  setMode("recording");
}

ui.record.addEventListener("click", () => {
  if (mode === "recording") finishRecording();
  else if (mode === "idle") void beginRecording();
});
ui.retry.addEventListener("click", transcribe);
ui.speak.addEventListener("click", synthesize);

function invalidateSpeech() {
  clearSpeech();
  showError();
  promptForSpeech();
  renderControls();
}

ui.transcript.addEventListener("input", invalidateSpeech);
ui.voiceSpeaker.addEventListener("change", invalidateSpeech);
ui.voiceModel.addEventListener("change", () => {
  updateSpeakers();
  invalidateSpeech();
});

ui.copy.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(ui.transcript.value);
    ui.copy.textContent = "کپی شد";
    setTimeout(() => { ui.copy.textContent = "کپی متن"; }, 1300);
  } catch {
    showError("کپی در مرورگر ممکن نشد. متن را انتخاب و کپی کنید.");
  }
});

window.addEventListener("pagehide", () => {
  capture?.discard();
  resetCapture();
});

window.addEventListener("pageshow", (event) => {
  if (event.persisted && (mode === "recording" || mode === "stopping")) {
    ui.recordStatus.textContent = "ضبط متوقف شد.";
    setMode("idle");
  }
});

async function initialize() {
  try {
    const response = await request("/api/status", { cache: "no-store" });
    config = await response.json();
    setVoiceModels();
    ui.transcript.maxLength = config.max_text_length;
    ui.recordLimit.textContent = `حداکثر ${number.format(config.max_recording_seconds)} ثانیه برای هر ضبط`;
    ui.recordStatus.textContent = "برای شروع، اجازهٔ دسترسی به میکروفن را بدهید.";
    if (!canRecord()) ui.recordStatus.textContent = "ضبط میکروفن در این مرورگر در دسترس نیست.";
    else if (!config.stt_files_available) ui.recordStatus.textContent = "مدل تبدیل صدا به متن هنوز آماده نیست.";
    promptForSpeech();
  } catch (error) {
    ui.recordStatus.textContent = "وضعیت مدل‌ها مشخص نیست.";
    ui.speechStatus.textContent = "آماده بودن مدل صدا تأیید نشد.";
    showError(requestError(error));
  } finally {
    renderControls();
  }
}

void initialize();
