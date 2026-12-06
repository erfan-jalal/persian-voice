const MIME_TYPES = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4"];

export function canRecord() {
  return Boolean(navigator.mediaDevices?.getUserMedia && window.MediaRecorder);
}

function monitorLevel(stream, onLevel) {
  const AudioContext = window.AudioContext || window.webkitAudioContext;
  if (!AudioContext) return () => {};

  let context;
  let frame;
  try {
    context = new AudioContext();
    const analyser = context.createAnalyser();
    analyser.fftSize = 512;
    context.createMediaStreamSource(stream).connect(analyser);
    const samples = new Float32Array(analyser.fftSize);
    let lastSample = 0;

    function tick(now) {
      if (now - lastSample >= 65) {
        analyser.getFloatTimeDomainData(samples);
        const rms = Math.sqrt(samples.reduce((sum, sample) => sum + sample ** 2, 0) / samples.length);
        onLevel(Math.min(1, rms * 6));
        lastSample = now;
      }
      frame = requestAnimationFrame(tick);
    }

    context.resume().catch(() => {});
    frame = requestAnimationFrame(tick);
  } catch {
    // The meter is optional. Recording is independent of the Web Audio graph.
  }

  return () => {
    cancelAnimationFrame(frame);
    if (context && context.state !== "closed") context.close().catch(() => {});
  };
}

export async function startCapture({ onLevel, onStop, onError }) {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const tracks = stream.getTracks();
  let recorder;
  let stopMeter = () => {};
  const chunks = [];
  let finished = false;

  function cleanup() {
    stopMeter();
    tracks.forEach((track) => track.stop());
  }

  function stop() {
    if (recorder.state !== "inactive") recorder.stop();
  }

  try {
    const mimeType = MIME_TYPES.find((type) => MediaRecorder.isTypeSupported(type));
    recorder = new MediaRecorder(stream, mimeType ? { mimeType, audioBitsPerSecond: 96000 } : undefined);
    recorder.addEventListener("dataavailable", (event) => {
      if (!finished && event.data.size) chunks.push(event.data);
    });
    recorder.addEventListener("stop", () => {
      if (finished) return;
      finished = true;
      cleanup();
      const type = recorder.mimeType || chunks[0]?.type || "audio/webm";
      onStop(new Blob(chunks, { type }));
    });
    recorder.addEventListener("error", () => {
      if (finished) return;
      finished = true;
      cleanup();
      onError("ضبط صدا قطع شد. اتصال میکروفن را بررسی کنید.");
    });
    recorder.start(250);
    stopMeter = monitorLevel(stream, onLevel);
  } catch (error) {
    cleanup();
    throw error;
  }

  return {
    stop,
    discard() {
      if (finished) return;
      finished = true;
      stop();
      cleanup();
    },
  };
}
