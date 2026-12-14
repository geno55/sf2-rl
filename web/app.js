// Interactive SF2:WW Visual Replay Verifier Controller
// Connects sf2-viewer HTTP/1.1 API -> 100% real-asset SNES Canvas renderer + Inspector.

(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    assets: new window.SF2Assets.AssetStore(),
    renderer: null,
    replayId: null,
    meta: null,
    events: [],
    totalFrames: 0,
    currentTick: 0,
    playing: false,
    speed: 1.0,
    frameCache: new Map(), // tick -> frame object (bounded LRU)
    pendingTick: null,
    lastRafMs: 0,
    frameAccum: 0,
    webHash: null,
  };

  const MAX_CACHE = 4096;

  function cacheFrame(tick, frameObj) {
    if (state.frameCache.size >= MAX_CACHE) {
      const oldest = state.frameCache.keys().next().value;
      state.frameCache.delete(oldest);
    }
    state.frameCache.set(tick, frameObj);
  }

  async function fetchFrame(tick) {
    const clamped = Math.max(0, Math.min(Math.max(0, state.totalFrames - 1), tick));
    if (state.frameCache.has(clamped)) {
      return state.frameCache.get(clamped);
    }
    const resp = await fetch(`/api/frame?tick=${clamped}`, { cache: "no-cache" });
    if (!resp.ok) {
      throw new Error(`GET /api/frame?tick=${clamped} -> ${resp.status}`);
    }
    const data = await resp.json();
    cacheFrame(clamped, data);
    return data;
  }

  function formatTime(tick) {
    const secs = tick / 60.0;
    const mins = Math.floor(secs / 60);
    const rem = (secs % 60).toFixed(2).padStart(5, "0");
    return `${String(mins).padStart(2, "0")}:${rem}`;
  }

  function updateInspector(frame) {
    const total = Math.max(0, state.totalFrames - 1);
    $("tick-label").textContent = `F ${state.currentTick} / ${total}`;
    $("time-label").textContent = formatTime(state.currentTick);
    $("scrubber").value = String(state.currentTick);

    if (!frame) return;

    const p1 = frame.p1 || {};
    const p2 = frame.p2 || {};
    const hp1 = Math.max(0, Math.min(176, Number(p1.hp ?? 0)));
    const hp2 = Math.max(0, Math.min(176, Number(p2.hp ?? 0)));
    const st1 = Math.max(0, Math.min(30, Number(p1.stun ?? 0)));
    const st2 = Math.max(0, Math.min(30, Number(p2.stun ?? 0)));

    $("p1-hp-bar").style.width = `${(100 * hp1) / 176}%`;
    $("p1-hp-val").textContent = String(hp1);
    $("p1-stun-bar").style.width = `${(100 * st1) / 30}%`;
    $("p1-stun-val").textContent = p1.dizzy > 0 ? `DIZZY` : `${st1}/30`;
    $("p1-rounds").textContent = `R:${p1.rounds ?? 0}`;
    $("p1-state-line").textContent = `${window.SF2Assets.formatState(p1.state)} · (${Math.round(p1.x ?? 0)}, ${Math.round(p1.y ?? 0)}) · F:${p1.facing > 0 ? "→" : "←"}`;

    $("p2-hp-bar").style.width = `${(100 * hp2) / 176}%`;
    $("p2-hp-val").textContent = String(hp2);
    $("p2-stun-bar").style.width = `${(100 * st2) / 30}%`;
    $("p2-stun-val").textContent = p2.dizzy > 0 ? `DIZZY` : `${st2}/30`;
    $("p2-rounds").textContent = `R:${p2.rounds ?? 0}`;
    $("p2-state-line").textContent = `${window.SF2Assets.formatState(p2.state)} · (${Math.round(p2.x ?? 0)}, ${Math.round(p2.y ?? 0)}) · F:${p2.facing > 0 ? "→" : "←"}`;

    const rl = frame.rl || {};
    $("rl-action").textContent = window.SF2Assets.formatAction(rl.action);
    const rewEl = $("rl-reward");
    const rew = Number(rl.reward ?? 0);
    rewEl.textContent = `${rew > 0 ? "+" : ""}${rew.toFixed(4)}`;
    rewEl.className = `rl-v mono ${rew > 0 ? "pos" : rew < 0 ? "neg" : ""}`;
    $("rl-cam").textContent = `${Math.round(frame.cam_x ?? 128)} / ${frame.hitstop ?? 0}f`;

    // Highlight nearest active event in event list
    const items = $("events-list").children;
    for (let i = 0; i < items.length; i++) {
      const evFrame = Number(items[i].dataset.frame);
      const isNear = Math.abs(evFrame - state.currentTick) <= 4;
      items[i].classList.toggle("active", isNear);
    }
  }

  async function seekTo(tick) {
    if (state.totalFrames <= 0) {
      state.renderer.render(null, null);
      return;
    }
    const clamped = Math.max(0, Math.min(state.totalFrames - 1, Math.round(tick)));
    state.currentTick = clamped;
    try {
      const frame = await fetchFrame(clamped);
      // Only render if user didn't already seek elsewhere during await
      if (state.currentTick === clamped) {
        state.renderer.render(frame, state.meta);
        updateInspector(frame);
      }
    } catch (err) {
      console.error("[SF2Viewer] seek error:", err);
    }
  }

  function classifyEvent(ev) {
    const kind = String(ev.kind || "").toLowerCase();
    if (kind.includes("ko") || kind.includes("win") || kind.includes("round")) return "ko";
    if (kind.includes("hit") || kind.includes("throw") || kind.includes("chip")) {
      return Number(ev.actor ?? 0) === 0 ? "hit-p1" : "hit-p2";
    }
    return "other";
  }

  function populateReplayMetaAndEvents(payload) {
    state.replayId = payload.id || "replay";
    state.meta = payload.meta || {};
    state.events = Array.isArray(payload.events) ? payload.events : [];
    state.totalFrames = Number(payload.total_frames ?? 0);
    state.currentTick = 0;
    state.frameCache.clear();
    if (payload.frame) {
      cacheFrame(0, payload.frame);
    }

    const scrubber = $("scrubber");
    scrubber.min = "0";
    scrubber.max = String(Math.max(0, state.totalFrames - 1));
    scrubber.value = "0";

    // Portraits & VS badge
    const p1Cid = payload.frame?.p1?.cid ?? 0;
    const p2Cid = payload.frame?.p2?.cid ?? state.meta.opponent_id ?? 2;
    const p2Name =
      (state.meta.opponent_name ? String(state.meta.opponent_name).toUpperCase() : null) ||
      window.SF2Assets.charName(p2Cid);

    $("p1-portrait").src = state.assets.getPortraitUrl(p1Cid);
    $("p2-portrait").src = state.assets.getPortraitUrl(p2Cid);
    $("vs-emblem").src = state.assets.getHudUrl("vs");
    $("p1-name").textContent = window.SF2Assets.charName(p1Cid);
    $("p2-name").textContent = p2Name;
    $("p2-card-title").textContent = `P2 · ${p2Name}`;

    // Meta chips
    const strip = $("meta-strip");
    strip.innerHTML = "";
    const chips = [
      ["SEED", state.meta.seed],
      ["DIFF", state.meta.difficulty],
      ["OUTCOME", state.meta.outcome],
      ["POLICY", state.meta.policy_label],
    ];
    for (const [k, v] of chips) {
      if (v !== undefined && v !== null && v !== "") {
        const span = document.createElement("span");
        span.className = "meta-chip mono";
        span.textContent = `${k}: ${v}`;
        strip.appendChild(span);
      }
    }

    // Event markers on scrubber + clickable inspector list
    const markers = $("event-markers");
    const list = $("events-list");
    markers.innerHTML = "";
    list.innerHTML = "";
    $("events-count").textContent = String(state.events.length);

    const denom = Math.max(1, state.totalFrames - 1);
    for (const ev of state.events) {
      const f = Number(ev.frame ?? 0);
      const cls = classifyEvent(ev);
      const actor = Number(ev.actor ?? 0) === 0 ? "P1" : "P2";
      const label = `${String(ev.kind || "event").toUpperCase()} ${actor} ${ev.move || ""}`.trim();
      const dmg = ev.dmg !== undefined && ev.dmg !== null ? `-${ev.dmg}` : "";

      // Scrubber marker dot
      const dot = document.createElement("div");
      dot.className = `ev-dot ${cls}`;
      dot.style.left = `${(100 * Math.min(denom, Math.max(0, f))) / denom}%`;
      dot.title = `f=${f}: ${label} ${dmg}`;
      dot.addEventListener("click", () => {
        setPlaying(false);
        seekTo(f);
      });
      markers.appendChild(dot);

      // List entry
      const li = document.createElement("li");
      li.className = `ev-item ${cls}`;
      li.dataset.frame = String(f);
      li.innerHTML = `
        <span class="ev-frame">f=${f}</span>
        <span class="ev-desc">${label}</span>
        <span class="ev-dmg">${dmg}</span>
      `;
      li.addEventListener("click", () => {
        setPlaying(false);
        seekTo(f);
      });
      list.appendChild(li);
    }

    // Render frame 0 immediately
    if (payload.frame) {
      state.renderer.render(payload.frame, state.meta);
      updateInspector(payload.frame);
    } else {
      seekTo(0);
    }
  }

  async function refreshReplayList(autoLoadFirst = false) {
    const resp = await fetch("/api/replays", { cache: "no-cache" });
    if (!resp.ok) return;
    const replays = await resp.json();
    const sel = $("replay-select");
    const prev = sel.value;
    sel.innerHTML = "";

    if (!replays.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "(no .sf2replay files in replays/)";
      sel.appendChild(opt);
      state.renderer.render(null, null);
      return;
    }

    for (const r of replays) {
      const opt = document.createElement("option");
      opt.value = r.id;
      const opp = r.meta?.opponent_name ? ` vs ${r.meta.opponent_name}` : "";
      const out = r.meta?.outcome ? ` [${r.meta.outcome}]` : "";
      opt.textContent = `${r.filename}${opp}${out}`;
      sel.appendChild(opt);
    }

    if (prev && replays.some((r) => r.id === prev)) {
      sel.value = prev;
    } else if (autoLoadFirst) {
      sel.value = replays[0].id;
      await loadReplayById(replays[0].id);
    }
  }

  async function loadReplayById(id) {
    if (!id) return;
    setPlaying(false);
    const resp = await fetch("/api/replays/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id }),
    });
    if (!resp.ok) {
      console.error("[SF2Viewer] load replay failed:", await resp.text());
      return;
    }
    const payload = await resp.json();
    populateReplayMetaAndEvents(payload);
  }

  async function uploadReplayFile(file) {
    if (!file) return;
    setPlaying(false);
    const text = await file.text();
    const resp = await fetch(`/api/replays/upload?name=${encodeURIComponent(file.name)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: text,
    });
    if (!resp.ok) {
      console.error("[SF2Viewer] upload failed:", await resp.text());
      return;
    }
    const payload = await resp.json();
    populateReplayMetaAndEvents(payload);
  }

  function setPlaying(flag) {
    state.playing = Boolean(flag);
    $("btn-play").textContent = state.playing ? "⏸ PAUSE" : "▶ PLAY";
    if (state.playing) {
      if (state.currentTick >= state.totalFrames - 1) {
        state.currentTick = 0;
      }
      state.lastRafMs = performance.now();
      state.frameAccum = 0;
    }
  }

  function tickLoop(nowMs) {
    if (state.playing && state.totalFrames > 0) {
      const dtSec = Math.min(0.1, (nowMs - state.lastRafMs) / 1000.0);
      state.lastRafMs = nowMs;
      state.frameAccum += dtSec * 60.0 * state.speed;
      const step = Math.floor(state.frameAccum);
      if (step >= 1) {
        state.frameAccum -= step;
        const nextTick = state.currentTick + step;
        if (nextTick >= state.totalFrames - 1) {
          seekTo(state.totalFrames - 1);
          setPlaying(false);
        } else {
          seekTo(nextTick);
          // Prefetch next 2 frames silently so playback stays <1ms
          if (nextTick + 1 < state.totalFrames && !state.frameCache.has(nextTick + 1)) {
            fetchFrame(nextTick + 1).catch(() => {});
          }
        }
      }
    }
    requestAnimationFrame(tickLoop);
  }

  async function pollVersion() {
    try {
      const resp = await fetch("/api/version", { cache: "no-cache" });
      if (!resp.ok) return;
      const v = await resp.json();
      if (state.webHash && v.web_hash && v.web_hash !== state.webHash) {
        window.location.reload();
      }
      state.webHash = v.web_hash;
    } catch (_) {
      // ignore transient disconnects
    }
  }

  function wireControls() {
    $("replay-select").addEventListener("change", (e) => loadReplayById(e.target.value));
    $("btn-refresh").addEventListener("click", () => refreshReplayList(false));
    $("replay-upload").addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) uploadReplayFile(e.target.files[0]);
    });

    $("btn-play").addEventListener("click", () => setPlaying(!state.playing));
    $("btn-start").addEventListener("click", () => {
      setPlaying(false);
      seekTo(0);
    });
    $("btn-end").addEventListener("click", () => {
      setPlaying(false);
      seekTo(Math.max(0, state.totalFrames - 1));
    });
    $("btn-prev").addEventListener("click", () => {
      setPlaying(false);
      seekTo(state.currentTick - 1);
    });
    $("btn-next").addEventListener("click", () => {
      setPlaying(false);
      seekTo(state.currentTick + 1);
    });

    $("scrubber").addEventListener("input", (e) => {
      setPlaying(false);
      seekTo(Number(e.target.value));
    });

    document.querySelectorAll(".btn-speed").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".btn-speed").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.speed = Number(btn.dataset.speed || 1);
      });
    });

    const bindToggle = (id, key, onExtra) => {
      $(id).addEventListener("click", () => {
        const next = !$(id).classList.contains("active");
        $(id).classList.toggle("active", next);
        if (key) state.renderer.overlays[key] = next;
        if (onExtra) onExtra(next);
        seekTo(state.currentTick);
      });
    };
    bindToggle("tog-boxes", "boxes");
    bindToggle("tog-stun", "stun");
    bindToggle("tog-rl", "rl");
    bindToggle("tog-crt", null, (on) => $("crt-overlay").classList.toggle("hidden", !on));

    // Drag & drop .sf2replay files onto viewport
    const wrap = $("canvas-wrap");
    wrap.addEventListener("dragover", (e) => {
      e.preventDefault();
      $("drop-hint").classList.remove("hidden");
    });
    wrap.addEventListener("dragleave", () => $("drop-hint").classList.add("hidden"));
    wrap.addEventListener("drop", (e) => {
      e.preventDefault();
      $("drop-hint").classList.add("hidden");
      if (e.dataTransfer?.files?.[0]) {
        uploadReplayFile(e.dataTransfer.files[0]);
      }
    });

    // Keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
      const step = e.shiftKey ? 10 : 1;
      if (e.code === "Space") {
        e.preventDefault();
        setPlaying(!state.playing);
      } else if (e.code === "ArrowLeft" || e.key === ",") {
        e.preventDefault();
        setPlaying(false);
        seekTo(state.currentTick - step);
      } else if (e.code === "ArrowRight" || e.key === ".") {
        e.preventDefault();
        setPlaying(false);
        seekTo(state.currentTick + step);
      } else if (e.code === "Home") {
        e.preventDefault();
        setPlaying(false);
        seekTo(0);
      } else if (e.code === "End") {
        e.preventDefault();
        setPlaying(false);
        seekTo(Math.max(0, state.totalFrames - 1));
      } else if (e.key.toLowerCase() === "h") {
        $("tog-boxes").click();
      } else if (e.key.toLowerCase() === "s") {
        $("tog-stun").click();
      } else if (e.key.toLowerCase() === "r") {
        $("tog-rl").click();
      } else if (e.key.toLowerCase() === "c") {
        $("tog-crt").click();
      }
    });
  }

  async function init() {
    state.renderer = new window.SF2Renderer($("viewport"), state.assets);
    wireControls();

    const badge = $("asset-badge");
    try {
      await state.assets.load();
      $("title-banner").src = state.assets.getHudUrl("title_banner");
      const ok = state.assets.failed.length === 0 && state.assets.loadedCount > 0;
      badge.textContent = ok
        ? `${state.assets.loadedCount}/${state.assets.totalCount} SNES ASSETS`
        : `${state.assets.loadedCount}/${state.assets.totalCount} (${state.assets.failed.length} MISSING)`;
      badge.className = `badge ${ok ? "badge-ok" : "badge-warn"}`;
    } catch (err) {
      badge.textContent = "ASSETS MISSING";
      badge.className = "badge badge-warn";
      console.error("[SF2Viewer] Asset init failed:", err);
    }

    await refreshReplayList(true);
    pollVersion();
    setInterval(pollVersion, 3000);
    requestAnimationFrame(tickLoop);
  }

  window.addEventListener("DOMContentLoaded", init);
})();
