import { createWorld } from "/static/scene.js?v=morocco10";

const statusEl = document.getElementById("status");
const logEl = document.getElementById("log");
const form = document.getElementById("composer");
const input = document.getElementById("text");
const micBtn = document.getElementById("mic");

let worldApi = { setMode: () => {}, setMouthOpen: () => {}, attachAudio: () => {} };
let busy = false;
let recorder = null;
let chunks = [];
let playback = null;

try {
  createWorld(document.getElementById("world"), (api) => {
    worldApi = api;
  });
} catch (error) {
  console.error(error);
  statusEl.textContent = "ما قدرتش نحمّل الشخصية. عاود تحديث الصفحة.";
}

const STATUS = {
  idle: "أنا سامعاك. ضغط على الميكرو وهدّر، ولا كتب سؤالك.",
  listening: "كانسمع فيك... هدر بالدارجة.",
  thinking: "كانقلب على المعلومة الرسمية...",
  speaking: "ها الجواب. سمع مزيان.",
  error: "وقع عطل صغير. جرب مرة أخرى.",
};

function setStatus(mode, custom) {
  statusEl.textContent = custom || STATUS[mode] || STATUS.idle;
  statusEl.className = `status ${mode}`;
  worldApi.setMode(mode === "error" ? "idle" : mode);
  if (mode !== "speaking") {
    worldApi.setMouthOpen(0);
  }
}

function addBubble(role, text, label) {
  const el = document.createElement("article");
  el.className = `bubble ${role}`;
  el.innerHTML = `<small>${label}</small>${escapeHtml(text)}`;
  logEl.appendChild(el);
  logEl.scrollTop = logEl.scrollHeight;
}

function escapeHtml(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

async function sendPayload(payload) {
  if (busy) return;
  busy = true;
  setStatus("thinking");
  try {
    const response = await fetch("/api/ask", { method: "POST", body: payload });
    const data = await response.json();
    if (data.error) {
      setStatus("error", data.error);
      return;
    }
    addBubble("user", data.query, "نتا");
    addBubble("assistant", data.reply, "نقرأ ليك");
    await playAudio(data.audio_base64);
    setStatus("idle");
  } catch (error) {
    setStatus("error");
  } finally {
    busy = false;
    micBtn.classList.remove("active");
  }
}

function playAudio(b64) {
  return new Promise((resolve) => {
    if (!b64) {
      resolve();
      return;
    }
    if (playback) {
      playback.pause();
    }
    playback = new Audio(`data:audio/mpeg;base64,${b64}`);
    playback.crossOrigin = "anonymous";
    worldApi.attachAudio(playback);
    setStatus("speaking");
    playback.onended = () => {
      worldApi.setMouthOpen(0);
      resolve();
    };
    playback.onerror = () => resolve();
    playback.play().catch(() => resolve());
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  const payload = new FormData();
  payload.set("text", text);
  await sendPayload(payload);
});

micBtn.addEventListener("click", async () => {
  if (busy) return;
  if (recorder && recorder.state === "recording") {
    recorder.stop();
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    chunks = [];
    recorder = new MediaRecorder(stream);
    recorder.ondataavailable = (event) => {
      if (event.data.size) chunks.push(event.data);
    };
    recorder.onstop = async () => {
      stream.getTracks().forEach((track) => track.stop());
      const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
      const payload = new FormData();
      payload.set("audio", blob, "voice.webm");
      await sendPayload(payload);
    };
    recorder.start();
    micBtn.classList.add("active");
    setStatus("listening");
    setTimeout(() => {
      if (recorder && recorder.state === "recording") recorder.stop();
    }, 8000);
  } catch (error) {
    setStatus("error", "خص الإذن للميكرو، ولا كتب سؤالك تحت.");
  }
});
