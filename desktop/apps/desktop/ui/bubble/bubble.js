const tauri = window.__TAURI__;
const invoke = tauri?.core?.invoke;
const listen = tauri?.event?.listen;

const bubbleMessages = document.getElementById("bubble-messages");
const bubbleForm = document.getElementById("bubble-form");
const bubbleInput = document.getElementById("bubble-input");
const connDot = document.getElementById("conn-dot");
const stealthBadge = document.getElementById("stealth-badge");
const btnLiveWatch = document.getElementById("btn-live-watch");

const state = {
  settings: null,
  wsUrl: "ws://127.0.0.1:12393/client-ws",
  ws: null,
  reconnectTimer: null,
  streamingEl: null,
  audioQueue: [],
  playingAudio: false,
  liveWatch: false,
  liveStream: null,
  liveVideo: null,
};

function applySettings(settings) {
  if (!settings) return;
  state.settings = settings;
  document.body.dataset.theme = settings.bubble?.theme || "glass";
  bubbleMessages.style.fontSize = `${settings.bubble?.fontSize || 13}px`;
}

function updateStealthBadge(st) {
  if (!stealthBadge || !st) return;
  if (st.active) {
    const mins = st.remainingSecs != null ? Math.max(1, Math.ceil(st.remainingSecs / 60)) : null;
    stealthBadge.textContent = mins ? `Stealth ${mins}m` : "Stealth ON";
    stealthBadge.classList.remove("hidden");
  } else {
    stealthBadge.classList.add("hidden");
  }
}

function appendMessage(role, text) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;
  bubbleMessages.appendChild(div);
  bubbleMessages.scrollTop = bubbleMessages.scrollHeight;
  return div;
}

function playNextAudio() {
  if (state.playingAudio) return;
  if (state.audioQueue.length === 0) {
    invoke?.("pet_set_speaking", { speaking: false }).catch(() => {});
    return;
  }
  const b64 = state.audioQueue.shift();
  state.playingAudio = true;
  const audio = new Audio(`data:audio/wav;base64,${b64}`);
  const done = () => {
    state.playingAudio = false;
    if (state.audioQueue.length === 0) {
      invoke?.("pet_set_speaking", { speaking: false }).catch(() => {});
    }
    playNextAudio();
  };
  audio.onplaying = () => {
    invoke?.("pet_set_speaking", { speaking: true }).catch(() => {});
  };
  audio.onended = done;
  audio.onerror = done;
  audio.play().catch(done);
}

function connectWs() {
  if (state.ws) {
    const old = state.ws;
    state.ws = null;
    old.onopen = null;
    old.onclose = null;
    old.onerror = null;
    old.onmessage = null;
    try {
      old.close();
    } catch (_) {}
  }
  clearTimeout(state.reconnectTimer);
  state.reconnectTimer = null;
  try {
    const ws = new WebSocket(state.wsUrl);
    state.ws = ws;
    ws.onopen = () => {
      if (state.ws !== ws) return;
      connDot.className = "dot online";
      connDot.title = "Connected";
    };
    ws.onclose = () => {
      if (state.ws !== ws) return;
      connDot.className = "dot offline";
      connDot.title = "Disconnected — retrying…";
      clearTimeout(state.reconnectTimer);
      state.reconnectTimer = setTimeout(connectWs, 3500);
    };
    ws.onerror = () => {
      if (state.ws !== ws) return;
      connDot.className = "dot offline";
    };
    ws.onmessage = (ev) => {
      if (state.ws !== ws) return;
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch (_) {
        return;
      }
      if (msg.type === "audio") {
        const text = msg.display_text?.text || "";
        if (text) {
          if (!state.streamingEl) {
            state.streamingEl = appendMessage("assistant", text);
          } else {
            state.streamingEl.textContent += (state.streamingEl.textContent ? " " : "") + text;
            bubbleMessages.scrollTop = bubbleMessages.scrollHeight;
          }
          if (state.settings?.bubble?.autoOpenOnReminder !== false && document.hidden) {
            invoke?.("bubble_open");
          }
        }
        if (msg.audio) {
          state.audioQueue.push(msg.audio);
          playNextAudio();
        }
      } else if (msg.type === "full-text" && msg.text && msg.text !== "Connection established") {
        if (!state.streamingEl) appendMessage("assistant", msg.text);
      } else if (msg.type === "control" && msg.text === "conversation-chain-end") {
        state.streamingEl = null;
      } else if (msg.type === "error" && msg.message) {
        appendMessage("system", `⚠ ${msg.message}`);
      }
    };
  } catch (_) {
    state.reconnectTimer = setTimeout(connectWs, 4000);
  }
}

function sendScreenPayloadToWs(payload) {
  if (!payload) return;
  invoke?.("bubble_open");
  if (!payload.scheduled) appendMessage("user", `📷 ${payload.prompt}`);
  state.streamingEl = null;
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    const msg = { type: "text-input", text: payload.prompt };
    if (payload.image?.dataUrl) {
      msg.images = [
        {
          source: "screen",
          data: payload.image.dataUrl,
          mime_type: payload.image.mimeType || "image/png",
        },
      ];
    }
    state.ws.send(JSON.stringify(msg));
  } else {
    appendMessage("system", "Not connected to server. Open ⚙ Settings → Connection to set your API key.");
  }
}

async function triggerScreenCapture(customPrompt) {
  try {
    const payload = await invoke("screen_capture_now", { prompt: customPrompt || null });
    sendScreenPayloadToWs(payload);
  } catch (err) {
    appendMessage("system", `⚠ Screen capture failed: ${err}`);
  }
}

async function startLiveWatch() {
  state.liveWatch = true;
  btnLiveWatch?.classList.add("live-active");
  // Prefer true video stream (getDisplayMedia) when supported; otherwise fall back to silent native capture on each turn.
  if (navigator.mediaDevices?.getDisplayMedia) {
    try {
      const stream = await navigator.mediaDevices.getDisplayMedia({
        video: { frameRate: { ideal: 2, max: 5 } },
        audio: false,
      });
      const video = document.createElement("video");
      video.srcObject = stream;
      video.muted = true;
      await video.play();
      stream.getVideoTracks()[0]?.addEventListener("ended", () => stopLiveWatch());
      state.liveStream = stream;
      state.liveVideo = video;
      appendMessage("system", "👁 Live Screen Watch ON (live video stream). Hana will see your screen automatically on every message.");
      return;
    } catch (_) {
      // Fall back cleanly to native Rust frame grab on each message (Linux WebKitGTK compatible)
    }
  }
  appendMessage("system", "👁 Live Screen Watch ON (auto-frame mode). Hana will automatically see your current screen on every message.");
}

function stopLiveWatch() {
  state.liveWatch = false;
  btnLiveWatch?.classList.remove("live-active");
  if (state.liveStream) {
    state.liveStream.getTracks().forEach((t) => t.stop());
    state.liveStream = null;
  }
  state.liveVideo = null;
  appendMessage("system", "👁 Live Screen Watch OFF.");
}

async function grabLiveFrameForTurn() {
  if (state.liveVideo && state.liveVideo.readyState >= 2) {
    const vw = state.liveVideo.videoWidth || 1280;
    const vh = state.liveVideo.videoHeight || 720;
    const maxEdge = state.settings?.screenRead?.maxResolution || 1280;
    const scale = Math.min(1, maxEdge / Math.max(vw, vh));
    const cw = Math.max(1, Math.round(vw * scale));
    const ch = Math.max(1, Math.round(vh * scale));
    const c = document.createElement("canvas");
    c.width = cw;
    c.height = ch;
    c.getContext("2d").drawImage(state.liveVideo, 0, 0, cw, ch);
    return {
      source: "screen",
      data: c.toDataURL("image/jpeg", 0.82),
      mime_type: "image/jpeg",
    };
  }
  if (invoke) {
    try {
      const payload = await invoke("screen_capture_now", { prompt: "" });
      if (payload?.image?.dataUrl) {
        return {
          source: "screen",
          data: payload.image.dataUrl,
          mime_type: payload.image.mimeType || "image/png",
        };
      }
    } catch (_) {}
  }
  return null;
}

function handleSlashCommand(raw) {
  const parts = raw.trim().split(/\s+/);
  const cmd = parts[0].toLowerCase();
  if (cmd === "/watch") {
    const arg = (parts[1] || "").toLowerCase();
    if (arg === "off" || arg === "stop") stopLiveWatch();
    else if (arg === "on" || arg === "start") startLiveWatch();
    else if (state.liveWatch) stopLiveWatch();
    else startLiveWatch();
    return true;
  }
  if (cmd === "/screen") {
    triggerScreenCapture(parts.slice(1).join(" ").trim() || null);
    return true;
  }
  if (cmd === "/stealth") {
    const arg = (parts[1] || "").toLowerCase();
    if (arg === "off" || arg === "stop" || arg === "0") {
      invoke?.("stealth_disarm").then((st) => {
        updateStealthBadge(st);
        appendMessage("system", "Stealth mode disarmed.");
      });
    } else {
      const mins = parseInt(arg, 10) || state.settings?.stealth?.durationMinutes || 30;
      invoke?.("stealth_arm", { durationMinutes: mins }).then((st) => {
        updateStealthBadge(st);
        appendMessage("system", `Stealth mode armed for ${mins} min.`);
      });
    }
    return true;
  }
  if (cmd === "/avatar") {
    const target = (parts[1] || "").toLowerCase();
    const nextMode =
      target === "live2d" || target === "compact"
        ? "compact_live2d"
        : target === "full" || target === "vrm"
        ? "full_live2d"
        : "chibi_sprite";
    if (state.settings && invoke) {
      const updated = structuredClone(state.settings);
      updated.companion.avatarMode = nextMode;
      invoke("settings_save", { settings: updated }).then((saved) => {
        applySettings(saved);
        appendMessage("system", `Avatar mode switched to ${nextMode}.`);
      });
    }
    return true;
  }
  if (cmd === "/studio") {
    invoke?.("studio_open");
    return true;
  }
  if (cmd === "/settings") {
    invoke?.("settings_open");
    return true;
  }
  if (cmd === "/walk") {
    invoke?.("pet_toggle_walk").then((on) => {
      appendMessage("system", `Walk mode: ${on ? "ON" : "OFF"}`);
    });
    return true;
  }
  if (cmd === "/clear") {
    bubbleMessages.innerHTML = "";
    state.streamingEl = null;
    appendMessage("system", "Bubble chat cleared.");
    return true;
  }
  if (cmd === "/help") {
    appendMessage(
      "system",
      "Commands: /screen [question], /stealth [mins|off], /avatar [chibi|live2d|full], /studio, /settings, /walk, /clear"
    );
    return true;
  }
  return false;
}

bubbleForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = bubbleInput.value.trim();
  if (!text) return;
  bubbleInput.value = "";
  if (text.startsWith("/") && handleSlashCommand(text)) return;

  appendMessage("user", text);
  state.streamingEl = null;
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    const msg = { type: "text-input", text };
    if (state.liveWatch) {
      const frame = await grabLiveFrameForTurn();
      if (frame) msg.images = [frame];
    }
    state.ws.send(JSON.stringify(msg));
  } else {
    appendMessage("system", "Not connected. Open ⚙ Settings → Connection and paste your API key.");
  }
});

btnLiveWatch?.addEventListener("click", () => {
  if (state.liveWatch) stopLiveWatch();
  else startLiveWatch();
});
document.getElementById("btn-screen").addEventListener("click", () => triggerScreenCapture(null));
document.getElementById("btn-studio").addEventListener("click", () => invoke?.("studio_open"));
document.getElementById("btn-settings").addEventListener("click", () => invoke?.("settings_open"));
document.getElementById("btn-attach").addEventListener("click", () => invoke?.("studio_open"));
document.getElementById("btn-voice").addEventListener("click", () => invoke?.("studio_open"));
document.getElementById("btn-close").addEventListener("click", () => invoke?.("bubble_close"));
document.getElementById("btn-reset").addEventListener("click", () => {
  bubbleMessages.innerHTML = "";
  state.streamingEl = null;
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify({ type: "create-new-history" }));
  }
  appendMessage("system", "Started a fresh chat session.");
});

async function init() {
  if (invoke) {
    try {
      const boot = await invoke("desktop_bootstrap");
      applySettings(boot.settings);
      updateStealthBadge(boot.stealth);
      if (boot.wsUrl) state.wsUrl = boot.wsUrl;
    } catch (_) {}
  }
  if (listen) {
    listen("desktop:settings-updated", (ev) => applySettings(ev.payload));
    listen("desktop:stealth-updated", (ev) => updateStealthBadge(ev.payload));
    listen("desktop:trigger-screen-capture", () => triggerScreenCapture(null));
    listen("desktop:screen-captured", (ev) => sendScreenPayloadToWs(ev.payload));
    listen("desktop:ws-url-updated", (ev) => {
      if (typeof ev.payload === "string" && ev.payload) {
        state.wsUrl = ev.payload;
        connectWs();
      }
    });
  }
  connectWs();
  setTimeout(() => bubbleInput.focus(), 50);
}

init();

