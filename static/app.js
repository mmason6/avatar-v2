/**
 * AI Avatar V2 — browser UI.
 *
 * Integrated mode: TTS plays in the tab; lip-sync uses the same HTMLAudioElement as v1
 * (createMediaElementSource → Analyser → destination). Server may skip sounddevice when
 * AVATAR_AUDIO_SINK defaults to browser.
 *
 * GET /api/events (SSE) notifies as soon as a turn is finalized so playback starts
 * within ~100–300ms of the WAV being ready; slow poll remains a fallback.
 */

const face = document.getElementById("face");
const mouth = document.getElementById("mouth");
const statusEl = document.getElementById("status");
const avatarStage = document.getElementById("avatarStage");
const audioHint = document.getElementById("audioHint");
const audioHintNote = document.getElementById("audioHintNote");
const cameraPreview = document.getElementById("cameraPreview");

let smoothedFrame = 0;
let blinkHandle = null;
let blinkEnabled = true;

let lipSyncHandle = null;
/** @type {HTMLAudioElement | null} */
let currentAudio = null;
/** @type {AudioContext | null} */
let lipSyncPlaybackContext = null;
/** @type {MediaElementAudioSourceNode | null} */
let playbackMediaElementSource = null;
let playbackAnalyser = null;
/** @type {Uint8Array | null} */
let playbackByteArray = null;

let lipSyncDriveActive = false;

let avatarFramesReady = false;

let playbackUnlocked = false;
let pendingLipSyncUrl = null;
let unlockInstalled = false;

let lastTurnSeen = -1;
/** @type {EventSource | null} */
let turnEventSource = null;

const CAMERA_PREVIEW_INTERVAL_MS = 350;

const idleFaceFrame = "/static/frames/talk.png";

const talkFrames = [
  "/static/frames/talk01.png",
  "/static/frames/talk02.png",
  "/static/frames/talk03.png",
  "/static/frames/talk04.png",
  "/static/frames/talk05.png",
  "/static/frames/talk06.png",
  "/static/frames/talk07.png",
  "/static/frames/talk08.png",
  "/static/frames/talk09.png",
  "/static/frames/talk10.png",
];

function preloadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(src);
    img.onerror = () => reject(src);
    img.src = src;
  });
}

async function preloadAvatarFrames() {
  const allFrames = [idleFaceFrame, ...talkFrames, "/static/frames/talk_blink.png"];
  try {
    await Promise.all(allFrames.map(preloadImage));
    avatarFramesReady = true;
  } catch (src) {
    console.error("Failed to load avatar frame:", src);
  }
}

function setFaceFrame(src) {
  face.style.backgroundImage = `url(${src})`;
}

function scheduleBlink() {
  if (blinkHandle) return;

  const nextBlink = 2000 + Math.random() * 5000;

  blinkHandle = setTimeout(() => {
    if (!lipSyncDriveActive && blinkEnabled) {
      setFaceFrame("/static/frames/talk_blink.png");
      const closeTime = 80 + Math.random() * 40;
      const openTime = 100 + Math.random() * 80;

      setTimeout(() => {
        if (!lipSyncDriveActive) {
          setFaceFrame(idleFaceFrame);
        }
        setTimeout(() => {
          blinkHandle = null;
          scheduleBlink();
        }, openTime);
      }, closeTime);
    } else {
      blinkHandle = null;
      scheduleBlink();
    }
  }, nextBlink);
}

function stopLipSyncAnimation() {
  if (lipSyncHandle) {
    cancelAnimationFrame(lipSyncHandle);
    lipSyncHandle = null;
  }

  if (playbackMediaElementSource) {
    try {
      playbackMediaElementSource.disconnect();
    } catch (e) {}
    playbackMediaElementSource = null;
  }

  if (playbackAnalyser) {
    try {
      playbackAnalyser.disconnect();
    } catch (e) {}
    playbackAnalyser = null;
  }

  if (lipSyncPlaybackContext) {
    try {
      lipSyncPlaybackContext.close();
    } catch (e) {}
    lipSyncPlaybackContext = null;
  }

  playbackByteArray = null;

  if (currentAudio) {
    try {
      currentAudio.pause();
      currentAudio.src = "";
      currentAudio.removeAttribute("src");
    } catch (e) {}
    currentAudio = null;
  }

  lipSyncDriveActive = false;
  setFaceFrame(idleFaceFrame);
}

function resumeAudioContextFromGesture() {
  if (lipSyncPlaybackContext && lipSyncPlaybackContext.state === "suspended") {
    void lipSyncPlaybackContext.resume();
  }
}

/**
 * Play TTS in-tab and lip-sync from the same element (v1-style graph).
 * @param {string} url — absolute or same-origin path to WAV
 */
function playTtsWithLipSync(url) {
  return new Promise((resolve, reject) => {
    stopLipSyncAnimation();

    const absUrl = url.startsWith("/") ? new URL(url, window.location.origin).href : url;
    const audio = new Audio(absUrl);
    audio.preload = "auto";
    audio.volume = 1;
    currentAudio = audio;

    lipSyncDriveActive = true;
    setState("speaking");
    blinkEnabled = false;

    const finishPlayback = () => {
      currentAudio = null;
      stopLipSyncAnimation();
      blinkEnabled = true;
      setState("idle");
      resolve();
    };

    audio.onended = finishPlayback;

    audio.onerror = () => {
      console.error("Audio element error");
      currentAudio = null;
      stopLipSyncAnimation();
      blinkEnabled = true;
      setState("error");
      reject(new Error("Audio load/decode failed"));
    };

    audio.onplay = async () => {
      try {
        lipSyncPlaybackContext = new (window.AudioContext || window.webkitAudioContext)();
        if (lipSyncPlaybackContext.state === "suspended") {
          await lipSyncPlaybackContext.resume();
        }

        playbackAnalyser = lipSyncPlaybackContext.createAnalyser();
        playbackAnalyser.fftSize = 1024;
        playbackAnalyser.smoothingTimeConstant = 0.88;

        playbackMediaElementSource = lipSyncPlaybackContext.createMediaElementSource(audio);
        playbackMediaElementSource.connect(playbackAnalyser);
        playbackAnalyser.connect(lipSyncPlaybackContext.destination);

        playbackByteArray = new Uint8Array(playbackAnalyser.fftSize);
        smoothedFrame = 0;
        setFaceFrame(talkFrames[0]);

        function loop() {
          if (!currentAudio || !playbackAnalyser || !playbackByteArray) {
            lipSyncHandle = null;
            return;
          }

          playbackAnalyser.getByteTimeDomainData(playbackByteArray);

          let sum = 0;
          for (let i = 0; i < playbackByteArray.length; i++) {
            const v = (playbackByteArray[i] - 128) / 128;
            sum += v * v;
          }

          const rms = Math.sqrt(sum / playbackByteArray.length);

          const targetFrame = Math.min(
            talkFrames.length - 1,
            Math.floor(Math.pow(rms * 12, 1.6))
          );

          const diff = targetFrame - smoothedFrame;

          if (diff > 0.8) smoothedFrame += 1.2;
          else if (diff < -1.2) smoothedFrame -= 1.2;
          else smoothedFrame = targetFrame;

          const frameIndex = Math.max(
            0,
            Math.min(talkFrames.length - 1, Math.floor(smoothedFrame))
          );

          setFaceFrame(talkFrames[frameIndex]);
          lipSyncHandle = requestAnimationFrame(loop);
        }

        lipSyncHandle = requestAnimationFrame(loop);
      } catch (e) {
        console.error("Lip sync graph failed:", e);
      }
    };

    audio.play().catch((err) => {
      currentAudio = null;
      stopLipSyncAnimation();
      blinkEnabled = true;
      setState("idle");
      if (err && (err.name === "NotAllowedError" || err.name === "AbortError")) {
        pendingLipSyncUrl = absUrl;
        setHint(
          "Click anywhere to play this response (browser blocked autoplay until you interact).",
          true
        );
      }
      reject(err);
    });
  });
}

function setState(state, text = "") {
  face.classList.remove("listening", "speaking");
  mouth.className = "mouth";

  if (state === "idle") {
    statusEl.textContent = "IDLE";
    mouth.classList.add("idle-mouth");
  } else if (state === "speaking") {
    statusEl.textContent = "SPEAKING";
    face.classList.add("speaking");
    avatarStage.classList.add("speaking");
    mouth.classList.add("speaking-mouth");
  } else if (state === "error") {
    statusEl.textContent = "ERROR";
    mouth.classList.add("idle-mouth");
  } else {
    statusEl.textContent = String(state).toUpperCase();
    mouth.classList.add("idle-mouth");
  }

  if (state !== "speaking") {
    avatarStage.classList.remove("speaking");
  }
}

function setHint(text, visible) {
  if (!audioHint) return;
  if (visible) {
    if (text) {
      audioHint.textContent = text;
    }
    audioHint.classList.remove("hidden");
    if (audioHintNote) {
      audioHintNote.classList.toggle("hidden", Boolean(text));
    }
  } else {
    audioHint.classList.add("hidden");
    if (audioHintNote) {
      audioHintNote.classList.add("hidden");
    }
  }
}

function runUnlockFromGesture() {
  resumeAudioContextFromGesture();
  playbackUnlocked = true;
  setHint("", false);

  const pending = pendingLipSyncUrl;
  pendingLipSyncUrl = null;
  if (pending) {
    playTtsWithLipSync(pending).catch((err) => {
      console.warn("Playback after unlock:", err);
      pendingLipSyncUrl = pending;
    });
  }
}

function installPlaybackUnlock() {
  if (unlockInstalled) return;
  unlockInstalled = true;

  const onFirstInteraction = () => {
    document.removeEventListener("pointerdown", onFirstInteraction, true);
    document.removeEventListener("keydown", onFirstInteraction, true);
    runUnlockFromGesture();
  };

  document.addEventListener("pointerdown", onFirstInteraction, true);
  document.addEventListener("keydown", onFirstInteraction, true);
}

function installPendingRetry() {
  document.addEventListener(
    "click",
    () => {
      if (!pendingLipSyncUrl) return;
      resumeAudioContextFromGesture();
      const u = pendingLipSyncUrl;
      pendingLipSyncUrl = null;
      setHint("", false);
      playTtsWithLipSync(u).catch((err) => {
        console.warn("Retry failed:", err);
        pendingLipSyncUrl = u;
        setHint("Click again to play (autoplay was blocked).", true);
      });
    },
    true
  );
}

function setInterp(id, text) {
  const el = document.getElementById(id);
  if (el) {
    const v = text != null && String(text).trim() !== "" ? text : "—";
    el.textContent = v;
  }
}

function applyInterpreterPayload(ui) {
  setInterp("interpPerception", ui.perception);
  setInterp("interpUserState", ui.focus);
  setInterp("interpTask", ui.interpreter);
  setInterp("interpAction", ui.memory_update);
  setInterp("interpTool", "—");
  setInterp("interpResponse", ui.response);
  setInterp("interpConfidence", ui.turn != null ? `Turn ${ui.turn}` : "—");
}

async function processTurnFromServer(t, ui) {
  if (t <= lastTurnSeen) return;

  lastTurnSeen = t;
  applyInterpreterPayload(ui);

  if (!ui.has_audio || !ui.audio_url) return;

  const url = `${ui.audio_url}?t=${t}`;

  if (!playbackUnlocked) {
    pendingLipSyncUrl = url;
    setHint(
      "Click “Enable audio & lip-sync” once so this tab can play speech and animate the mouth.",
      true
    );
    return;
  }

  try {
    await playTtsWithLipSync(url);
  } catch (err) {
    console.warn("TTS/lip-sync failed:", err);
    pendingLipSyncUrl = url;
    setHint("Click anywhere to retry playback.", true);
  }
}

async function pollIntegratedState() {
  try {
    const r = await fetch("/api/state", { cache: "no-store" });
    if (!r.ok) return;
    const ui = await r.json();
    const t = ui.turn ?? 0;
    await processTurnFromServer(t, ui);
  } catch {
    /* static-only */
  }
}

function refreshCameraPreview() {
  if (!cameraPreview) return;
  cameraPreview.src = `/api/preview/camera.jpg?t=${Date.now()}`;
}

function startCameraPreviewLoop() {
  if (!cameraPreview) return;
  refreshCameraPreview();
  setInterval(refreshCameraPreview, CAMERA_PREVIEW_INTERVAL_MS);
}

function connectTurnEventSource() {
  if (typeof EventSource === "undefined") return;

  try {
    turnEventSource = new EventSource("/api/events");
    turnEventSource.onmessage = (ev) => {
      let data;
      try {
        data = JSON.parse(ev.data);
      } catch {
        return;
      }

      fetch("/api/state", { cache: "no-store" })
        .then((r) => r.json())
        .then((ui) => processTurnFromServer(ui.turn ?? data.turn ?? 0, ui))
        .catch((e) => console.warn("state fetch after SSE:", e));
    };
    turnEventSource.onerror = () => {
      /* browser reconnects automatically */
    };
  } catch (e) {
    console.warn("EventSource failed:", e);
  }
}

async function tryStartIntegratedPoll() {
  try {
    const r = await fetch("/api/state", { cache: "no-store" });
    if (!r.ok) return;
    const ui = await r.json();
    lastTurnSeen = ui.turn ?? 0;
    applyInterpreterPayload(ui);

    document.body.classList.add("integrated-ui");
    installPlaybackUnlock();
    installPendingRetry();
    connectTurnEventSource();
    startCameraPreviewLoop();
    /* SSE pushes new turns; slow poll is only a fallback so we do not hammer /api/state. */
    const pollMs = typeof EventSource !== "undefined" ? 12000 : 400;
    setInterval(pollIntegratedState, pollMs);
  } catch {
    installPlaybackUnlock();
  }
}

window.playTtsWithLipSync = playTtsWithLipSync;

preloadAvatarFrames().then(() => {
  setFaceFrame(idleFaceFrame);
  scheduleBlink();
  setState("idle");
  tryStartIntegratedPoll();
});
