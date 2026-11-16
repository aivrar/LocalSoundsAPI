// static/js/modules/job-progress.js
//
// Shared job UI for every Generate panel (XTTS, Fish, Kokoro, Stable Audio, ACE-Step):
//   • locks the panel's controls (except Stop) while its engine is busy
//   • shows a Bootstrap progress bar + stage / ETA line fed by GET /job_status
//   • picks up jobs started elsewhere (remote API caller, other tab, page refresh)
//   • server mode "per_engine" (default): engines run side by side; each panel
//     only follows its own engine
//   • server mode "single": one job per instance; other panels' Generate buttons
//     are held while any engine is busy
//
// The server is the real guard (busy → HTTP 503); this module only makes the
// UI reflect what the server is doing.

const POLL_BUSY_MS = 500;
const POLL_IDLE_MS = 3000;

const engines = {};          // engine name → panel UI
let pollTimer = null;
let mode = null;             // "per_engine" | "single" (from the server)
let jobsByEngine = {};       // last /job_status: engine → running job

const ENGINE_LABELS = {
  xtts: "XTTS", fish: "Fish Speech", kokoro: "Kokoro",
  stable_audio: "Stable Audio", ace_step: "ACE-Step", whisper: "Whisper",
};

export const engineLabel = (e) => ENGINE_LABELS[e] || e || "another engine";

export function fmtDuration(sec) {
  if (sec == null || !isFinite(sec)) return "";
  sec = Math.max(0, Math.round(sec));
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`
           : `${m}:${String(s).padStart(2, "0")}`;
}

/** Turn a non-audio response from an /…infer endpoint into a status line. */
export function describeResponse(resp, fallback = "Failed") {
  if (!resp) return fallback;
  if (resp.error === "busy") {
    const kind = resp.job?.kind;
    const what = kind === "load" ? "is loading its model"
               : kind === "unload" ? "is unloading its model"
               : resp.busy_with === "whisper" ? "is in use by a running job"
               : "is already generating";
    const where = (resp.mode || mode) === "single" ? " on this endpoint" : "";
    return `Busy: ${engineLabel(resp.busy_with)} ${what}${where}. Try again when it finishes.`;
  }
  if (resp.error === "Cancelled") return "Cancelled";
  if (resp.error === "generation_failed") {
    let s = `Failed: ${resp.reason || "unknown error"}`;
    if (resp.recover_command) s += ` (resume with ${resp.recover_command})`;
    return s;
  }
  if (resp.status === "incomplete") {
    return `${resp.message || "Incomplete"}${resp.recover_command ? ` (resume with ${resp.recover_command})` : ""}`;
  }
  return resp.error || resp.message || fallback;
}

/**
 * Register a Generate panel.
 * @param {string} engine  server engine name (xtts | fish | kokoro | stable_audio | ace_step)
 * @param {{genBtn: HTMLElement, stopBtn?: HTMLElement|null, status: HTMLElement, cancelUrl?: string|null}} els
 */
export function registerEngine(engine, { genBtn, stopBtn = null, status, cancelUrl = null }) {
  // Some panels initialise twice (e.g. generate-ace-step.js self-inits and
  // app.js calls it again) — reuse the existing UI instead of adding a 2nd bar.
  if (engines[engine]) return engines[engine];

  const panel = genBtn.closest(".row-content") || genBtn.closest(".card") || genBtn.parentElement;

  // ── progress bar (inserted just above the status line) ──
  const wrap = document.createElement("div");
  wrap.className = "job-progress mb-2 d-none";
  wrap.innerHTML = `
    <div class="progress" role="progressbar" aria-label="Generation progress"
         aria-valuemin="0" aria-valuemax="100" style="height: 1.1rem;">
      <div class="progress-bar progress-bar-striped progress-bar-animated" style="width: 100%"></div>
    </div>
    <div class="d-flex justify-content-between gap-2 small text-white-50 mt-1">
      <span class="job-progress-msg text-truncate"></span>
      <span class="job-progress-time text-nowrap"></span>
    </div>`;
  status.parentNode.insertBefore(wrap, status);
  const outer = wrap.querySelector(".progress");
  const bar = wrap.querySelector(".progress-bar");
  const msgEl = wrap.querySelector(".job-progress-msg");
  const timeEl = wrap.querySelector(".job-progress-time");

  let locked = false;
  let starting = false;      // begin() in flight (guards fast double-clicks)
  let localActive = false;   // this tab started the job and is awaiting the response
  let remote = false;        // panel locked because of a job this tab didn't start
  let clientId = null;       // request id sent with our requests (X-Job-Client-Id)
  let ownJobSeen = false;    // server has shown our generate job in /job_status
  let resendPending = false; // Stop pressed before our job reached the server

  // While locked, each control's `disabled` property is intercepted: the
  // element stays disabled, and every write from other code (e.g. the
  // model-status pollers in model-*.js toggling Load/Unload) is recorded as
  // the state to restore on unlock, in both directions.
  const desired = new Map();   // element -> disabled state to restore

  function lock() {
    if (locked) return;
    releaseBusyHold();   // restore Generate's real state first so unlock() returns to it
    locked = true;
    panel.querySelectorAll("input, select, textarea, button").forEach(el => {
      if (el === stopBtn) return;
      desired.set(el, el.disabled);
      el.disabled = true;
      Object.defineProperty(el, "disabled", {
        configurable: true,
        get: () => true,
        set: v => { desired.set(el, !!v); },
      });
    });
    if (stopBtn) stopBtn.disabled = false;
  }

  function unlock() {
    if (!locked) return;
    locked = false;
    desired.forEach((want, el) => {
      delete el.disabled;   // drop the interceptor -> native property again
      el.disabled = want;
    });
    desired.clear();
    if (stopBtn) stopBtn.disabled = true;
  }

  // "single" mode: another engine holds the endpoint → hold this panel's Generate.
  function busyHold(owner) {
    if (locked) return;
    if (genBtn.dataset.jobBusyHold !== "1") {
      genBtn.dataset.jobBusyHold = "1";
      genBtn.dataset.jobBusyPrevTitle = genBtn.title || "";
      genBtn.dataset.jobBusyPrevDisabled = genBtn.disabled ? "1" : "0";
      genBtn.disabled = true;
    }
    genBtn.title = `Endpoint busy with a ${engineLabel(owner)} job`;
  }

  function releaseBusyHold() {
    if (genBtn.dataset.jobBusyHold !== "1") return;
    if (!locked) genBtn.disabled = genBtn.dataset.jobBusyPrevDisabled === "1";
    genBtn.title = genBtn.dataset.jobBusyPrevTitle || "";
    delete genBtn.dataset.jobBusyHold;
    delete genBtn.dataset.jobBusyPrevTitle;
    delete genBtn.dataset.jobBusyPrevDisabled;
  }

  function showIndeterminate(message) {
    wrap.classList.remove("d-none");
    bar.style.width = "100%";
    bar.textContent = "";
    bar.classList.add("progress-bar-animated");
    outer.removeAttribute("aria-valuenow");
    msgEl.textContent = message || "";
    timeEl.textContent = "";
  }

  function render(job) {
    wrap.classList.remove("d-none");
    const pct = job.percent;
    if (pct != null && pct > 0) {
      bar.style.width = `${Math.min(100, pct)}%`;
      bar.textContent = `${Math.round(pct)}%`;
      outer.setAttribute("aria-valuenow", String(Math.round(pct)));
    } else {
      bar.style.width = "100%";
      bar.textContent = "";
      outer.removeAttribute("aria-valuenow");
    }
    const stage = job.kind === "load" ? "Loading"
                : job.kind === "unload" ? "Unloading"
                : job.stage === "preparing" ? "Preparing"
                : job.stage === "finalizing" ? "Cleaning up"
                : "Generating";
    const msg = job.message && job.message !== stage ? `${stage}: ${job.message}` : stage;
    msgEl.textContent = remote ? `${msg} (started elsewhere)` : msg;

    let t = `elapsed ${fmtDuration(job.elapsed_sec)}`;
    if (job.stage === "generating" && job.eta_sec != null) t += ` · ~${fmtDuration(job.eta_sec)} left`;
    timeEl.textContent = t;
  }

  function sendCancel() {
    if (!cancelUrl || !clientId) return Promise.resolve();
    return fetch(cancelUrl, { method: "POST", headers: { "X-Job-Client-Id": clientId } }).catch(() => {});
  }

  function hideBar() {
    wrap.classList.add("d-none");
  }

  function busyText(job) {
    return describeResponse({ error: "busy", busy_with: job.engine, job, mode });
  }

  const ui = {
    engine,
    get active() { return localActive || starting; },
    // set by Stop handlers; checked before the /…infer request is sent, since a
    // Stop pressed during a client-side model load would otherwise be lost
    cancelRequested: false,

    setStatus(text) { status.textContent = text; },

    /** Headers for this panel's /…load and /…infer requests: tags them as ours. */
    headers() {
      return { "Content-Type": "application/json", "X-Job-Client-Id": clientId || "" };
    },

    /** Stop button: cancel this panel's job. */
    async stop() {
      ui.cancelRequested = true;
      // If our job isn't on the server yet, the server ignores this (it's scoped
      // to our id) — send it again once our job shows up.
      if (localActive && !ownJobSeen) resendPending = true;
      // Scoped by our client id: the server only cancels if the running job is
      // ours, so this can never stop someone else's job on the same engine.
      await sendCancel();
    },

    /**
     * Call before starting a generation. Resolves false (and shows why) if the
     * engine (or, in "single" mode, the endpoint) is busy, so no model gets
     * loaded behind a running job.
     */
    async begin(message = "Starting…") {
      if (localActive || starting) return false;
      if (mode === "single") {
        // another panel in this tab may still be loading its model client-side
        const other = Object.values(engines).find(u => u !== ui && u.active);
        if (other) {
          status.textContent = busyText({ engine: other.engine });
          return false;
        }
      }
      starting = true;
      try {
        const snap = await fetch("/job_status", { cache: "no-store" }).then(r => r.json());
        mode = snap.mode || mode || "single";
        const jobs = snap.jobs || (snap.job ? [snap.job] : []);
        const blocking = mode === "single" ? jobs[0] : jobs.find(j => j.engine === engine);
        if (blocking) {
          status.textContent = busyText(blocking);
          return false;
        }
      } catch {
        /* server unreachable → let the real request report it */
      } finally {
        starting = false;
      }

      localActive = true;
      remote = false;
      ui.cancelRequested = false;
      clientId = newClientId();
      ownJobSeen = false;
      resendPending = false;
      status.textContent = "";
      lock();
      showIndeterminate(message);
      if (mode === "single") {
        // hold the other panels now, before the server has registered our job
        Object.values(engines).forEach(u => { if (u !== ui) u._sync(null, [{ engine }]); });
      }
      kickPoll();
      return true;
    },

    /** Update the bar's text while doing client-side steps (e.g. model load). */
    message(text) {
      const j = jobsByEngine[engine];
      if (!(j && j.kind === "generate" && j.client_id === clientId)) showIndeterminate(text);
    },

    /** Call when the /…infer request has returned (or failed). */
    end(statusText = "") {
      localActive = false;
      remote = false;
      hideBar();
      unlock();
      status.textContent = statusText;
      kickPoll();
    },

    // ── driven by the shared poller ──
    // job: this engine's running job (or null); others: other engines' running jobs
    _sync(job, others = []) {
      if (job) {
        const mine = localActive && clientId && job.client_id === clientId;
        // Same engine, but someone else's job while we're starting: our request
        // will get 503 — leave our bar alone.
        if (localActive && !mine) return;
        // Our own model-load step: keep the client-side "Loading … model" text.
        if (mine && job.kind !== "generate") return;
        if (!locked) { remote = !localActive; lock(); }
        // Stop only cancels jobs this tab started (cancel is scoped to our id)
        if (remote && stopBtn) stopBtn.disabled = true;
        render(job);
        if (mine && !ownJobSeen) {
          ownJobSeen = true;
          if (resendPending) {
            resendPending = false;
            sendCancel();
          }
        }
        return;
      }

      // nothing running on this engine
      if (remote) {
        remote = false;
        hideBar();
        unlock();
        status.textContent = "Job started elsewhere has finished";
      }
      if (mode === "single" && !localActive) {
        const owner = others[0]?.engine || Object.values(engines).find(u => u !== ui && u.active)?.engine;
        if (owner) busyHold(owner); else releaseBusyHold();
      } else {
        releaseBusyHold();
      }
      // if localActive, our response is about to arrive; leave the bar as is
    },
  };

  engines[engine] = ui;
  kickPoll();
  return ui;
}

function newClientId() {
  // crypto.randomUUID needs a secure context (not plain http on a LAN IP)
  try { if (crypto?.randomUUID) return crypto.randomUUID(); } catch { /* fall through */ }
  return Date.now().toString(36) + Math.random().toString(36).slice(2, 12);
}

// ── single shared poller ──
async function poll() {
  pollTimer = null;
  let jobs;
  try {
    const snap = await fetch("/job_status", { cache: "no-store" }).then(r => r.json());
    mode = snap.mode || "single";
    jobs = snap.jobs || (snap.busy && snap.job ? [snap.job] : []);
  } catch {
    schedule(POLL_IDLE_MS);   // server down / restarting; keep the UI as is
    return;
  }
  jobsByEngine = Object.fromEntries(jobs.map(j => [j.engine, j]));
  Object.values(engines).forEach(ui =>
    ui._sync(jobsByEngine[ui.engine] || null, jobs.filter(j => j.engine !== ui.engine)));
  const anyLocal = Object.values(engines).some(ui => ui.active);
  schedule(jobs.length || anyLocal ? POLL_BUSY_MS : POLL_IDLE_MS);
}

function schedule(ms) {
  if (pollTimer) clearTimeout(pollTimer);
  pollTimer = setTimeout(poll, ms);
}

function kickPoll() {
  schedule(0);
}
