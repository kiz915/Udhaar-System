const state = {
  lang: "ta",
  settings: null,
  asrEngine: "browser",
  mediaRecorder: null,
  audioChunks: [],
  ttsEnabled: true,
  ledgerFilter: "all",
  ledgerSearch: "",
  customers: [],
  pendingAction: null,
  lastTransactionId: null,
  recognition: null,
  listening: false,
  interactionStartMs: null,
  sessionId: (crypto?.randomUUID ? crypto.randomUUID() : `sess-${Date.now()}-${Math.random().toString(36).slice(2)}`),
};

const els = {
  shopTitle: document.getElementById("shopTitle"),
  ttsToggleBtn: document.getElementById("ttsToggleBtn"),
  langTaBtn: document.getElementById("langTaBtn"),
  langEnBtn: document.getElementById("langEnBtn"),
  settingsBtn: document.getElementById("settingsBtn"),
  micBtn: document.getElementById("micBtn"),
  micLabel: document.getElementById("micLabel"),
  micSub: document.getElementById("micSub"),
  commandForm: document.getElementById("commandForm"),
  commandInput: document.getElementById("commandInput"),
  speechNote: document.getElementById("speechNote"),
  resultCard: document.getElementById("resultCard"),
  ledgerHeading: document.getElementById("ledgerHeading"),
  retryQueueBadge: document.getElementById("retryQueueBadge"),
  ledgerList: document.getElementById("ledgerList"),
  addCustBtn: document.getElementById("addCustBtn"),
  detailSheet: document.getElementById("detailSheet"),
  detailContent: document.getElementById("detailContent"),
  settingsSheet: document.getElementById("settingsSheet"),
  closeSettingsBtn: document.getElementById("closeSettingsBtn"),
  settingsForm: document.getElementById("settingsForm"),
  resetShopBtn: document.getElementById("resetShopBtn"),
  resetDemoNote: document.getElementById("resetDemoNote"),
  addCustomerSheet: document.getElementById("addCustomerSheet"),
  closeAddCustBtn: document.getElementById("closeAddCustBtn"),
  addCustomerForm: document.getElementById("addCustomerForm"),
  contactPickerWrap: document.getElementById("contactPickerWrap"),
  pickContactBtn: document.getElementById("pickContactBtn"),
};

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    const message = typeof err.detail === "string" ? err.detail : res.statusText;
    if (res.status === 401) document.getElementById("pinLockOverlay").classList.remove("hidden");
    throw Object.assign(new Error(message || "Request failed"), { status: res.status });
  }
  return res.json();
}

const i18nDicts = { ta: {}, en: {} };

async function loadI18n() {
  try {
    const [taRes, enRes] = await Promise.all([
      fetch("/static/i18n/ta.json").then((r) => (r.ok ? r.json() : {})),
      fetch("/static/i18n/en.json").then((r) => (r.ok ? r.json() : {})),
    ]);
    i18nDicts.ta = taRes;
    i18nDicts.en = enRes;
  } catch {
    // Fallback to HTML defaults
  }
}

function t(key, fallback = "") {
  const dict = i18nDicts[state.lang] || i18nDicts.en || {};
  return dict[key] || (i18nDicts.en && i18nDicts.en[key]) || fallback || key;
}

function setOrbState(mode, heardText = "", errMsg = "") {
  const orb = document.getElementById("voiceOrb");
  const greet = document.getElementById("orbGreeting");
  const hint = document.getElementById("orbHint");
  const heard = document.getElementById("orbHeard");
  if (orb) orb.dataset.state = mode;
  const shopName = state.settings?.shop_name || t("app_title", "உதார் வாய்ஸ்");
  if (mode === "listening") {
    if (greet) greet.textContent = t("mic_listening", "Listening...");
    if (hint) hint.textContent = "";
    if (heard) heard.classList.add("hidden");
  } else if (mode === "processing") {
    if (greet) greet.textContent = t("orb_processing", "Thinking...");
    if (hint) hint.textContent = "";
  } else if (mode === "confirm") {
    if (greet) greet.textContent = t("orb_heard", "Heard");
    if (hint) hint.textContent = "";
    if (heard) {
      heard.textContent = heardText ? `“${heardText}”` : "";
      heard.classList.toggle("hidden", !heardText);
    }
  } else if (mode === "error") {
    if (greet) greet.textContent = errMsg || t("mic_unavailable", "Mic not available, please type");
    if (hint) hint.textContent = t("hint_record", "What should I record?");
    if (heard) heard.classList.add("hidden");
  } else {
    if (greet) greet.textContent = `${t("greeting_prefix", "Hello")}, ${shopName}`;
    if (hint) hint.textContent = t("hint_record", "What should I record?");
    if (heard) heard.classList.add("hidden");
  }
  if (els.speechNote) {
    if (errMsg && mode === "error") {
      els.speechNote.textContent = errMsg;
      els.speechNote.classList.remove("hidden");
    } else if (!errMsg) {
      els.speechNote.classList.add("hidden");
    }
  }
}

function updateLangUI() {
  const isTa = state.lang === "ta";
  document.documentElement.lang = isTa ? "ta" : "en";
  updateClock();
  if (els.langTaBtn) els.langTaBtn.classList.toggle("active", isTa);
  if (els.langEnBtn) els.langEnBtn.classList.toggle("active", !isTa);
  els.micLabel.textContent = state.listening ? t("mic_listening", "Listening...") : t("mic_tap", "Tap to speak");
  if (els.commandInput) els.commandInput.placeholder = t("type_placeholder", "Type here...");
  const searchIn = document.getElementById("ledgerSearchInput");
  if (searchIn) searchIn.placeholder = t("search_placeholder", "Search customer name or phone...");
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n;
    if (key) el.textContent = t(key, el.textContent);
  });
  if (!state.listening) setOrbState("idle");
}

const RETRY_DB_NAME = "udhaar_retry_queue";
const RETRY_STORE = "pending_commits";

function openRetryDb() {
  return new Promise((resolve, reject) => {
    if (!("indexedDB" in window)) return reject(new Error("IndexedDB unavailable"));
    const req = indexedDB.open(RETRY_DB_NAME, 1);
    req.onupgradeneeded = () => {
      if (!req.result.objectStoreNames.contains(RETRY_STORE)) {
        req.result.createObjectStore(RETRY_STORE, { keyPath: "id", autoIncrement: true });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function permanentCommitError(error) {
  return error.status >= 400 && error.status < 500 && ![401, 408, 425, 429].includes(error.status);
}

async function enqueueCommitRetry(payload, problem = "") {
  const db = await openRetryDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(RETRY_STORE, "readwrite");
    tx.objectStore(RETRY_STORE).add({ payload, problem, queued_at: Date.now() });
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

async function getPendingRetries() {
  try {
    const db = await openRetryDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(RETRY_STORE, "readonly");
      const req = tx.objectStore(RETRY_STORE).getAll();
      req.onsuccess = () => resolve(req.result || []);
      req.onerror = () => reject(req.error);
    });
  } catch {
    return [];
  }
}

async function deleteRetryItem(id) {
  const db = await openRetryDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(RETRY_STORE, "readwrite");
    tx.objectStore(RETRY_STORE).delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

async function updateRetryBadge() {
  const items = await getPendingRetries();
  if (!els.retryQueueBadge) return;
  if (items.length > 0) {
    const problems = items.filter(item => item.problem);
    els.retryQueueBadge.textContent = [items.length > problems.length && `${items.length - problems.length} pending`,
      problems.length && `${problems.length} need review`].filter(Boolean).join(" · ");
    const panel = document.getElementById("retryProblems");
    panel.replaceChildren();
    for (const item of problems) {
      const line = document.createElement("div");
      const entry = item.payload;
      line.textContent = `Customer #${entry.customer_id} · ${entry.type} ₹${entry.amount} · ${entry.raw_text || ""} · ${item.problem} `;
      const dismiss = document.createElement("button");
      dismiss.textContent = "Dismiss failed entry";
      dismiss.onclick = async () => { await deleteRetryItem(item.id); await updateRetryBadge(); };
      line.append(dismiss);
      panel.append(line);
    }
    els.retryQueueBadge.classList.remove("hidden");
  } else {
    els.retryQueueBadge.classList.add("hidden");
    document.getElementById("retryProblems").replaceChildren();
  }
}

async function drainRetryQueue() {
  const items = await getPendingRetries();
  if (!items.length) {
    await updateRetryBadge();
    return;
  }
  let synced = 0;
  for (const item of items) {
    if (item.problem) continue;
    try {
      await api("/api/commit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(item.payload),
      });
      await deleteRetryItem(item.id);
      synced += 1;
    } catch (error) {
      if (!permanentCommitError(error)) break;
      const db = await openRetryDb();
      await new Promise((resolve, reject) => {
        const tx = db.transaction(RETRY_STORE, "readwrite");
        tx.objectStore(RETRY_STORE).put({ ...item, problem: error.message });
        tx.oncomplete = resolve;
        tx.onerror = () => reject(tx.error);
      });
    }
  }
  await updateRetryBadge();
  if (synced > 0) {
    await refreshLedger();
  }
}

async function loadInitial() {
  await loadI18n();
  try {
    state.settings = await api("/api/settings");
    state.lang = state.settings.default_lang || "ta";
    state.asrEngine = state.settings.asr_engine || "browser";
    els.shopTitle.textContent = state.settings.shop_name || t("app_title", "உதார் வாய்ஸ்");
    const pEl = document.getElementById("pipelineStatus");
    if (pEl) {
      const nlpLabel = state.settings.nlp_status?.loaded === "yes" ? "IndicBERT v2" : "CPU N-Gram ML";
      const asrLabel = state.asrEngine === "local" ? "Custom ASR (faster-whisper)" : "Browser Speech + Custom Audio";
      pEl.textContent = `ASR: ${asrLabel} • Primary NLP: ${nlpLabel}`;
    }
    initOnboardingUI();

  } catch (e) {
    if (e.status === 401) return;
    console.warn(e);
  }
  updateLangUI();
  await drainRetryQueue();
  await refreshLedger();
}

async function refreshLedger() {
  const data = await api("/api/ledger");
  state.customers = data.customers || [];
  const showDemo = Boolean(state.settings?.show_demo_data);
  const visibleForTotals = showDemo ? state.customers : state.customers.filter((c) => !c.is_demo);
  document.getElementById("demoTotalsNote").classList.toggle("hidden", !showDemo || !visibleForTotals.some((c) => c.is_demo));
  if (data.summary) {
    const sc = document.getElementById("sumCredit");
    const sp = document.getElementById("sumPaid");
    const st = document.getElementById("sumPending");
    const pendingTotal = showDemo
      ? (data.summary.total_pending || 0)
      : visibleForTotals.reduce((acc, c) => acc + Math.max(0, Number(c.balance || 0)), 0);
    if (sc) sc.textContent = `₹${formatAmt(data.summary.today_credit || 0)}`;
    if (sp) sp.textContent = `₹${formatAmt(data.summary.today_payment || 0)}`;
    if (st) st.textContent = `₹${formatAmt(pendingTotal)}`;
  }
  const todayBtn = document.getElementById("todaySummaryBtn");
  if (todayBtn) {
    todayBtn.onclick = async () => {
      const s = await api(`/api/daily-summary?lang=${state.lang}`);
      speakText(s.text);
      els.resultCard.classList.remove("hidden");
      els.resultCard.innerHTML = `
        <div class="result-ta">${escapeHtml(s.text_ta)}</div>
        <div class="result-en">${escapeHtml(s.text_en)}</div>
        <button type="button" id="closeTodayBtn">Close</button>
      `;
      document.getElementById("closeTodayBtn").onclick = () => els.resultCard.classList.add("hidden");
    };
  }

  renderLedger();
  renderCollectFirst();
}

async function renderCollectFirst() {
  const el = document.getElementById("collectFirstCard");
  if (!el || !state.settings?.feature_collect_priority) {
    if (el) el.classList.add("hidden");
    return;
  }
  const hideDemo = state.settings?.feature_onboarding && !state.settings?.show_demo_data;
  if (hideDemo) {
    el.classList.add("hidden");
    return;
  }
  try {
    const data = await api("/api/collect-priority?limit=5");
    const items = data.items || [];
    if (!items.length) {
      el.classList.add("hidden");
      return;
    }
    el.classList.remove("hidden");
    el.innerHTML = `
      <details><summary>${escapeHtml(t("collect_first_heading"))}</summary>
      ${items.map((it) => `
        <div class="cust-meta" style="display:flex;justify-content:space-between;padding:2px 0">
          <span><strong>${escapeHtml(it.name)}</strong> — ${escapeHtml(state.lang === "ta" ? it.explanation_ta : it.explanation_en)}</span>

        </div>
      `).join("")}</details>
    `;
  } catch {
    el.classList.add("hidden");
  }
}

function speakText(text) {
  if (!state.ttsEnabled || !("speechSynthesis" in window) || !text) return;
  try {
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = state.lang === "ta" ? "ta-IN" : "en-IN";
    u.rate = 1.05;
    window.speechSynthesis.speak(u);
  } catch {
    // Ignore TTS errors on unsupported browsers
  }
}

function initPinLockUI() {
  const overlay = document.getElementById("pinLockOverlay");
  const setupBtn = document.getElementById("pinSetupBtn");
  const setupBox = document.getElementById("pinSetupBox");
  if (setupBtn && setupBox) {
    setupBtn.onclick = () => {
      setupBox.classList.toggle("hidden");
      setupBox.innerHTML = `
        <div class="note">Casual lock against family/staff (not database encryption). Idle lock: ${state.settings?.pin_idle_minutes || 5} min.</div>
        <div class="command-form" style="margin:6px 0">
          <input id="newPinInput" type="password" maxlength="4" inputmode="numeric" placeholder="New 4-digit PIN" />
          <button type="button" id="savePinBtn" class="btn-primary">Save PIN</button>
        </div>
        <div id="pinSetupMsg" class="note"></div>
      `;
      document.getElementById("savePinBtn").onclick = async () => {
        const pin = document.getElementById("newPinInput").value.trim();
        try {
          await api("/api/pin/set", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pin }) });
          await api("/api/pin/verify", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pin }) });
          state.settings.feature_pin_lock = true;
          state.settings.has_pin = true;
          document.getElementById("pinSetupMsg").textContent = "PIN saved & enabled.";
        } catch (err) {
          document.getElementById("pinSetupMsg").textContent = err.message || "Invalid PIN";
        }
      };
    };
  }
  if (!overlay) return;
  const lockNow = () => {
    if (state.settings?.feature_pin_lock && state.settings?.has_pin) {
      overlay.classList.remove("hidden");
    }
  };
  let idleTimer = null;
  const resetIdle = () => {
    if (idleTimer) clearTimeout(idleTimer);
    const mins = state.settings?.pin_idle_minutes || 5;
    idleTimer = setTimeout(lockNow, mins * 60 * 1000);
  };
  ["pointerdown", "keydown"].forEach((ev) => document.addEventListener(ev, resetIdle));
  resetIdle();


  document.getElementById("pinUnlockBtn").onclick = async () => {
    const pin = document.getElementById("pinUnlockInput").value.trim();
    const res = await api("/api/pin/verify", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pin }) });
    if (res.verified) {
      overlay.classList.add("hidden");
      document.getElementById("pinUnlockInput").value = "";
      document.getElementById("pinUnlockErr").textContent = "";
      location.reload();
    } else {
      document.getElementById("pinUnlockErr").textContent = `Wrong PIN. Wait ${res.retry_after_sec}s.`;
    }
  };
  document.getElementById("forgotPinBtn").onclick = async () => {
    const pin = document.getElementById("pinUnlockInput").value.trim();
    if (!confirm("Erase the ledger and remove its PIN?")) return;
    try {
      const send = (url, body) => api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const checked = await send("/api/pin/verify", { pin });
      if (!checked.verified) throw new Error("Current PIN required");
      await send("/api/pin/reset-app", { pin, confirm: true });
      location.reload();
    } catch (err) {
      document.getElementById("pinUnlockErr").textContent = err.message;
    }
  };
}

function initOnboardingUI() {
  const card = document.getElementById("onboardingCard");
  if (!card || !state.settings) return;
  if (!state.settings.feature_onboarding || state.settings.onboarding_completed) {
    card.classList.add("hidden");
    return;
  }
  card.classList.remove("hidden");
  let step = 1;
  const stepLabel = document.getElementById("onbStepLabel");
  const promptEl = document.getElementById("onbPrompt");
  const inputEl = document.getElementById("onbInput");
  const errEl = document.getElementById("onbError");
  const nextBtn = document.getElementById("onbNextBtn");

  const renderStep = () => {
    errEl.textContent = "";
    inputEl.value = "";
    stepLabel.textContent = state.lang === "ta" ? `படி ${step} / 3` : `Step ${step} of 3`;
    if (step === 1) {
      promptEl.textContent = state.lang === "ta" ? "1. உங்கள் கடை பெயரைச் சொல்லுங்கள் அல்லது தட்டச்சு செய்யவும்:" : "1. Speak or type your shop name:";
      inputEl.placeholder = "e.g. Sri Murugan Stores";
      nextBtn.textContent = state.lang === "ta" ? "அடுத்து" : "Next";
    } else if (step === 2) {
      promptEl.textContent = state.lang === "ta" ? "2. UPI ID (name@handle):" : "2. Enter your UPI ID (name@handle):";
      inputEl.placeholder = "e.g. muruganstores@okicici";
      nextBtn.textContent = state.lang === "ta" ? "அடுத்து" : "Next";
    } else {
      promptEl.textContent = state.lang === "ta" ? "3. முதல் வாடிக்கையாளர் பெயர் மற்றும் 10 இலக்க எண்:" : "3. Add first customer (Name, 10-digit phone optional):";
      inputEl.placeholder = "e.g. Selvi 9876543210";
      nextBtn.textContent = state.lang === "ta" ? "முடி" : "Finish";
    }
  };
  renderStep();

  state.onbCapture = (text) => {
    if (card.classList.contains("hidden")) return false;
    if (document.activeElement !== inputEl) return false;
    inputEl.value = text;
    nextBtn.click();
    return true;
  };

  document.getElementById("skipOnbBtn").onclick = async () => {
    await api("/api/onboarding/skip", { method: "POST" });
    state.settings.onboarding_completed = true;
    card.classList.add("hidden");
    await refreshLedger();
  };
  document.getElementById("tryDemoBtn").onclick = async () => {
    await api("/api/onboarding/try-demo", { method: "POST" });
    state.settings.onboarding_completed = true;
    state.settings.show_demo_data = true;
    card.classList.add("hidden");
    await refreshLedger();
  };
  nextBtn.onclick = async () => {
    const val = inputEl.value.trim();
    errEl.textContent = "";
    try {
      if (step === 1) {
        if (!val) { errEl.textContent = "Enter shop name"; return; }
        state.settings = await api("/api/settings", { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ shop_name: val }) });
        els.shopTitle.textContent = state.settings.shop_name;
        step = 2;
        renderStep();
      } else if (step === 2) {
        state.settings = await api("/api/settings", { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ upi_id: val }) });
        step = 3;
        renderStep();
      } else {
        if (val) {
          const m = val.match(/^(.*?)\s*(\+?\d[\d\s-]{8,})$/);
          const cname = m ? m[1].trim() : val;
          const cphone = m ? m[2].trim() : null;
          await api("/api/customers", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: cname, phone: cphone }) });
        }
        await api("/api/onboarding/skip", { method: "POST" });
        state.settings.onboarding_completed = true;
        card.classList.add("hidden");
        await refreshLedger();
      }
    } catch (e) {
      errEl.textContent = e.message || "Invalid input";
    }
  };
}

function renderDynamicSamples() {
  const outer = document.getElementById("samplesWrap");
  const wrap = document.getElementById("dynamicSamples");
  if (!wrap || !outer) return;
  const hideDemo = state.settings?.feature_onboarding && !state.settings?.show_demo_data;
  const visible = state.customers.filter((c) => !(hideDemo && c.is_demo));
  if (visible.length >= 3 && !state.settings?.show_demo_data) {
    outer.classList.add("hidden");
    return;
  }
  outer.classList.remove("hidden");
  const firstCust = visible[0]?.name || (state.lang === "ta" ? "செல்வி" : "Selvi");
  const chips = state.lang === "ta"
    ? [
        { label: `${firstCust} 150 கடன்`, text: `${firstCust} 150 kadan` },
        { label: `${firstCust} 100 வரவு`, text: `${firstCust} 100 வரவு` },
        { label: "யார் யார் பாக்கி?", text: "yaar yaar baaki?" },
      ]
    : [
        { label: `${firstCust} 150 credit`, text: `${firstCust} 150 kadan` },
        { label: `${firstCust} 100 paid`, text: `${firstCust} 100 paid` },
        { label: "Who owes?", text: "yaar yaar baaki?" },
      ];
  wrap.innerHTML = chips
    .map((ch) => `<button type="button" class="sample-chip quick-sample" data-text="${escapeHtml(ch.text)}">${escapeHtml(ch.label)}</button>`)
    .join("");
  wrap.querySelectorAll(".quick-sample").forEach((chip) => {
    chip.addEventListener("click", () => {
      state.interactionStartMs = performance.now();
      els.commandInput.value = chip.dataset.text;
      submitText(chip.dataset.text);
    });
  });
}

function customerInitials(name) {
  const segmenter = typeof Intl.Segmenter === "function" ? new Intl.Segmenter(state.lang) : null;
  return name.trim().split(/\s+/).slice(0, 2).map(part =>
    segmenter ? segmenter.segment(part)[Symbol.iterator]().next().value?.segment : Array.from(part)[0]
  ).join("");
}

function renderLedger() {
  renderDynamicSamples();
  const q = state.ledgerSearch.trim().toLowerCase();
  const hideDemo = state.settings?.feature_onboarding && !state.settings?.show_demo_data;
  const visible = state.customers.filter((c) => !(hideDemo && c.is_demo));
  const filtered = visible.filter((c) => {
    if (state.ledgerFilter === "overdue" && !c.overdue) return false;
    if (state.ledgerFilter === "due_today" && !c.promise_due_today) return false;
    if (state.ledgerFilter === "settled" && c.balance > 0) return false;
    if (q && !c.name.toLowerCase().includes(q) && !(c.phone || "").includes(q)) return false;
    return true;
  });
  if (!filtered.length) {
    const emptyMsg = visible.length === 0 ? t("empty_ledger", "No customers yet.") : t("empty_search", "No matching customers.");
    els.ledgerList.innerHTML = `<div class="empty-ledger">${escapeHtml(emptyMsg)}</div>`;
    return;
  }
  const nowMs = Date.now();
  els.ledgerList.innerHTML = filtered
    .map((c) => {
      let subLine = "";
      if (c.overdue && c.last_activity) {
        const d = Math.max(1, Math.floor((nowMs - new Date(c.last_activity).getTime()) / 86400000));
        subLine = `<div class="overdue-days">${d} ${escapeHtml(t("days_suffix", "days"))}</div>`;
      } else if (c.balance <= 0) {
        subLine = `<div class="settled-tag">${escapeHtml(t("settled_tag", "Settled"))}</div>`;
      } else {
        const metaParts = [c.phone || t("no_phone", "No phone")];
        if (c.last_activity) metaParts.push(formatDateTime(c.last_activity));
        if (c.promised_date) metaParts.push(c.promised_date);
        subLine = `<div class="cust-meta">${escapeHtml(metaParts.join(" • "))}</div>`;
      }
      return `
        <button type="button" class="ledger-row" data-cid="${c.id}">
          <span class="account-mark" aria-hidden="true">${escapeHtml(customerInitials(c.name))}</span>
          <div class="account-name">
            <div class="cust-name">${escapeHtml(c.name)}</div>
            ${subLine}
          </div>
          <div class="cust-balance ${c.overdue ? "overdue-amt" : ""}">₹${formatAmt(c.balance)}</div>
        </button>
      `;
    })
    .join("");

  els.ledgerList.querySelectorAll(".ledger-row").forEach((btn) => {
    btn.addEventListener("click", () => openCustomerDetail(Number(btn.dataset.cid)));
  });
}

function formatAmt(n) {
  const num = Number(n || 0);
  return num.toLocaleString("en-IN", {
    minimumFractionDigits: Number.isInteger(num) ? 0 : 2,
    maximumFractionDigits: 2,
  });
}

function formatDateTime(isoStr) {
  if (!isoStr) return "";
  try {
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return "";
    return d.toLocaleString("en-IN", {
      timeZone: "Asia/Kolkata",
      day: "2-digit",
      month: "short",
      hour: "2-digit",
      minute: "2-digit",
      hour12: true,
    });
  } catch {
    return "";
  }
}

function updateClock() {
  const el = document.getElementById("liveDateTime");
  if (!el) return;
  el.textContent = new Date().toLocaleString(state.lang === "ta" ? "ta-IN" : "en-IN", {
      timeZone: "Asia/Kolkata",
      weekday: "short",
      day: "2-digit",
      month: "short",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      hour12: true,
  });
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}



async function submitText(text, alternatives = null) {
  if (state.onbCapture && state.onbCapture(text)) return;
  const isMultiBoundary = /\b(?:kadan|baaki|baki|credit|kuduthaar|koduthaar|kuduthanga|koduthanga|varavu|paid|payment|received|gave|settled|கடன்|பாக்கி|வரவு|கொடுத்தார்|கொடுத்தாங்க)\s+[A-Za-z\u0B80-\u0BFF]/i.test(text);
  const segments = text.split(/[\r\n;]+|,(?!\d)/).map((s) => s.trim()).filter(Boolean);
  if ((!alternatives || alternatives.length < 2) && (segments.length >= 2 || isMultiBoundary)) {
    const batch = await api("/api/ingest/batch", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Session-Id": state.sessionId,
      },
      body: JSON.stringify({ text, lang: state.lang }),
    });
    renderBatchCard(batch.items || []);
    return;
  }
  const bodyObj = { text, lang: state.lang };
  if (alternatives && alternatives.length > 1) {
    bodyObj.alternatives = alternatives;
  }
  const payload = await api("/api/ingest", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Session-Id": state.sessionId,
    },
    body: JSON.stringify(bodyObj),
  });
  handleIngestResult(payload, payload.transcript || text);
}

function renderBatchCard(items) {
  els.resultCard.classList.remove("hidden");
  els.resultCard.innerHTML = `
    <div class="result-ta">தொகுப்பு பதிவு (${items.length} items)</div>
    <div class="result-en">Confirm each entry separately (batch auto-save is disabled)</div>
    <div style="margin:10px 0">
      ${items.map((it, idx) => {
        const canConfirm = !it.needs_question && (it.intent === "credit" || it.intent === "payment") && it.customer_id && it.amount;
        return `
        <div class="tx-item" data-batch-idx="${idx}">
          <div>
            <strong>${escapeHtml(it.name || it.raw_text)}</strong> — ₹${formatAmt(it.amount || 0)} (${escapeHtml(it.intent || "?")})
            <div class="cust-meta">${it.needs_question ? escapeHtml(it.question || "Needs review") : "Ready — tap Confirm"}</div>
          </div>
          <div class="action-row">
            ${canConfirm ? `<button type="button" class="btn-accent batch-confirm-btn" data-idx="${idx}">Confirm</button>` : ""}
            <button type="button" class="btn-ghost batch-skip-btn" data-idx="${idx}">Skip</button>
          </div>
        </div>
      `;
      }).join("")}
    </div>
    <div class="action-row">
      <button type="button" class="btn-ghost" id="dismissBatchBtn">Close</button>
    </div>
  `;
  document.getElementById("dismissBatchBtn").onclick = () => els.resultCard.classList.add("hidden");
  els.resultCard.querySelectorAll(".batch-skip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const row = els.resultCard.querySelector(`.tx-item[data-batch-idx="${btn.dataset.idx}"]`);
      if (row) row.remove();
    });
  });
  els.resultCard.querySelectorAll(".batch-confirm-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const it = items[Number(btn.dataset.idx)];
      if (!it) return;
      btn.disabled = true;
      await api("/api/commit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          customer_id: it.customer_id,
          type: it.intent,
          amount: it.amount,
          raw_text: it.raw_text || "",
          heard_name: it.spoken_name || null,
          idempotency_key: (crypto?.randomUUID ? crypto.randomUUID() : `batch-${Date.now()}-${Math.random()}`),
        }),
      });
      await refreshLedger();
      btn.textContent = "Saved ✓";
      speakText(state.lang === "ta" ? `${it.name || ""} பதிவு சேமிக்கப்பட்டது` : `Saved ${it.name || ""}`);
    });
  });
}

function handleIngestResult(res, rawText) {
  els.resultCard.classList.remove("hidden");

  if (res.intent === "history_readback") {
    const cap = state.lang === "ta" ? res.caption_ta : res.caption_en;
    speakText(cap);
    const rowsHtml = (res.entries || []).map((e) => `
      <div class="tx-item"><span>${escapeHtml(e.type)} — ₹${formatAmt(e.amount)}${e.note ? " (" + escapeHtml(e.note) + ")" : ""}</span></div>
    `).join("");
    els.resultCard.innerHTML = `
      <div class="result-ta">${escapeHtml(res.caption_ta)}</div>
      <div class="result-en">${escapeHtml(res.caption_en)}</div>
      <div style="margin:8px 0">${rowsHtml}</div>
      <button type="button" id="doneHistBtn">Close</button>
    `;
    document.getElementById("doneHistBtn").onclick = () => els.resultCard.classList.add("hidden");
    return;
  }

  if (res.intent === "cancel") {
    (async () => {
      try {
        const undone = await api("/api/undo-latest", { method: "POST" });
        await refreshLedger();
        els.resultCard.innerHTML = `
          <div class="result-ta">கடைசி பதிவு ரத்து செய்யப்பட்டது</div>
          <div class="result-en">Undid ${escapeHtml(undone.name)} ₹${formatAmt(undone.amount)}</div>
          <div class="action-row"><button type="button" class="btn-primary" id="redoBtn">Undo-of-undo (10s)</button></div>
        `;
        const timer = setTimeout(() => {
          const btn = document.getElementById("redoBtn");
          if (btn) btn.disabled = true;
        }, 10000);
        document.getElementById("redoBtn").onclick = async () => {
          clearTimeout(timer);
          await api("/api/redo", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ transaction_id: undone.transaction_id }),
          });
          await refreshLedger();
          els.resultCard.innerHTML = `<div class="result-en">Restored entry.</div>`;
        };
      } catch {
        els.resultCard.innerHTML = `<div class="result-en">No recent entry within 10 minutes to undo.</div>`;
      }
    })();
    return;
  }

  if (res.intent === "promise" && !res.needs_question && res.customer_id && res.promised_date) {
    (async () => {
      await api(`/api/customers/${res.customer_id}/promise`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ promised_date: res.promised_date }),
      });
      await refreshLedger();
      els.resultCard.innerHTML = `
        <div class="result-ta">${escapeHtml(res.caption_ta)}</div>
        <div class="result-en">${escapeHtml(res.caption_en)}</div>
      `;
    })();
    return;
  }

  if (res.needs_question) {
    renderQuestionCard(res, rawText);
    return;
  }

  if (res.intent === "credit" || res.intent === "payment") {
    showEntryConfirmation(res, rawText);
    return;
  }

  if (res.intent === "query") {
    if (res.customer_id) {
      openCustomerDetail(res.customer_id);
    }
    const totalPending = state.customers.reduce((acc, c) => acc + Math.max(0, c.balance), 0);
    els.resultCard.innerHTML = `
      <div class="result-ta">${escapeHtml(res.caption_ta)}</div>
      <div class="result-en">${escapeHtml(res.caption_en)} — Total pending: ₹${formatAmt(totalPending)}</div>
      <button type="button" id="dismissCardBtn">OK</button>
    `;
    document.getElementById("dismissCardBtn").onclick = () => els.resultCard.classList.add("hidden");
    return;
  }

  if (res.intent === "remind" && res.customer_id) {
    els.resultCard.innerHTML = `
      <div class="result-ta">${escapeHtml(res.caption_ta)}</div>
      <div class="result-en">${escapeHtml(res.caption_en)}</div>
    `;
    openCustomerDetail(res.customer_id, true);
  }
}

function showEntryConfirmation(res, rawText) {
  setOrbState("confirm", rawText);
  if (state.autoSaveTimer) {
    clearTimeout(state.autoSaveTimer);
    state.autoSaveTimer = null;
  }
  const altIntent = res.intent === "credit" ? "payment" : "credit";
  const altLabel = altIntent === "payment" ? t("payment_label", "Payment") : t("credit_label", "Credit");
  els.resultCard.innerHTML = `
    <div class="result-ta">${escapeHtml(res.caption_ta)}</div>
    <div class="result-en">${escapeHtml(res.caption_en)}</div>
    <div id="autoSaveBarWrap" style="margin:8px 0">
      <div id="autoSaveLabel" class="note" style="margin-bottom:4px">${escapeHtml(t("saves_in_3s", "Saving in 3 s..."))}</div>
      <div style="height:4px;background:var(--rule);border-radius:4px;overflow:hidden">
        <div id="autoSaveFill" style="height:100%;width:100%;background:var(--primary);transition:width 3s linear"></div>
      </div>
    </div>
    ${state.settings?.feature_item_notes_history ? `<div class="field" style="margin:8px 0"><input id="txNoteInput" type="text" placeholder="Item note (optional)" value="${escapeHtml(res.note || "")}" /></div>` : ""}
    <div class="action-row">
      <button type="button" class="btn-accent" id="saveNowBtn">${escapeHtml(t("save_now", "Save Now"))}</button>
      <button type="button" class="btn-primary" id="switchIntentBtn">${escapeHtml(altLabel)}</button>
      <button type="button" class="btn-danger" id="cancelSaveBtn">${escapeHtml(t("cancel_btn", "Cancel"))}</button>
    </div>
    <div id="learnStatusRow" class="note" style="margin-top:8px"></div>
  `;

  let saving = false;
  const clearAutoSave = () => {
    if (state.autoSaveTimer) {
      clearTimeout(state.autoSaveTimer);
      state.autoSaveTimer = null;
    }
    const lbl = document.getElementById("autoSaveLabel");
    if (lbl && !saving) lbl.textContent = "Paused — tap Save when ready";
    const fill = document.getElementById("autoSaveFill");
    if (fill && !saving) fill.style.transition = "none";
  };

  requestAnimationFrame(() => {
    const fill = document.getElementById("autoSaveFill");
    if (fill) fill.style.width = "0%";
  });

  const commitNow = async () => {
    if (saving) return;
    saving = true;
    if (state.autoSaveTimer) {
      clearTimeout(state.autoSaveTimer);
      state.autoSaveTimer = null;
    }
    els.resultCard.querySelectorAll("button").forEach(button => { button.disabled = true; });
    const commitPayload = {
      customer_id: res.customer_id,
      type: res.intent,
      amount: res.amount,
      raw_text: rawText,
      note: (document.getElementById("txNoteInput")?.value || res.note || "").trim(),
      heard_name: res.spoken_name || null,
      idempotency_key: (crypto?.randomUUID ? crypto.randomUUID() : `tx-${Date.now()}-${Math.random().toString(36).slice(2)}`),
    };
    let saved;
    try {
      saved = await api("/api/commit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(commitPayload),
      });
    } catch (err) {
      const problem = permanentCommitError(err) ? err.message : "";
      await enqueueCommitRetry(commitPayload, problem);
      await updateRetryBadge();
      els.resultCard.innerHTML = `
        <div class="result-ta">${problem ? "பதிவைச் சரிபார்க்கவும்" : "பதிவு காத்திருக்கிறது"}</div>
        <div class="result-en">${problem ? "Needs review: " + escapeHtml(problem) : "Entry pending. Will retry on reconnect."}</div>
        <button type="button" id="doneRetryBtn">OK</button>
      `;
      document.getElementById("doneRetryBtn").onclick = () => els.resultCard.classList.add("hidden");
      return;
    }
    state.lastTransactionId = saved.transaction_id;
    const elapsedSec = state.interactionStartMs
      ? ((performance.now() - state.interactionStartMs) / 1000).toFixed(1)
      : "0.0";
    await refreshLedger();
    speakText(state.lang === "ta" ? `${saved.name} புதிய பாக்கி ${formatAmt(saved.new_balance)} ரூபாய்` : `Saved. ${saved.name} balance ${formatAmt(saved.new_balance)} rupees`);
    els.resultCard.innerHTML = `
      <div class="result-ta">சேமிக்கப்பட்டது — புதிய பாக்கி ₹${formatAmt(saved.new_balance)}</div>
      <div class="result-en">Saved in ${elapsedSec} s (${formatDateTime(new Date().toISOString())}) — ${escapeHtml(saved.name)} new balance: ₹${formatAmt(saved.new_balance)}</div>
      <div class="action-row">
        ${res.intent === "payment" && state.settings?.feature_payment_receipt ? `<button type="button" class="btn-accent" id="sendThanksBtn">🙏 Send thanks</button>` : ""}
        <button type="button" class="btn-danger" id="undoTxBtn">Undo</button>
        <button type="button" id="doneTxBtn">Done</button>
      </div>
      <div id="receiptBox" class="hidden" style="margin-top:8px"></div>
    `;
    const thanksBtn = document.getElementById("sendThanksBtn");
    if (thanksBtn) {
      thanksBtn.onclick = async () => {
        const rec = await api(`/api/receipt/${saved.customer_id}?amount=${saved.amount}&lang=${state.lang}`);
        const box = document.getElementById("receiptBox");
        box.classList.remove("hidden");
        if (rec.has_phone && rec.wa_me_url) {
          box.innerHTML = `<div class="note">${escapeHtml(rec.message)}</div><a href="${rec.wa_me_url}" target="_blank" rel="noopener"><button type="button" class="btn-accent">📲 Open WhatsApp</button></a>`;
        } else {
          box.innerHTML = `<div class="note">${escapeHtml(rec.message)}</div><button type="button" class="btn-primary" id="copyRecBtn">📋 Copy receipt</button>`;
          document.getElementById("copyRecBtn").onclick = () => navigator.clipboard?.writeText(rec.message);
        }
      };
    }
    document.getElementById("undoTxBtn").onclick = async () => {
      const undone = await api("/api/undo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ transaction_id: saved.transaction_id }),
      });
      await refreshLedger();
      els.resultCard.innerHTML = `
        <div class="result-ta">திரும்பப் பெறப்பட்டது (Undo)</div>
        <div class="result-en">Transaction reversed. Balance: ₹${formatAmt(undone.new_balance)}</div>
      `;
    };
    document.getElementById("doneTxBtn").onclick = () => els.resultCard.classList.add("hidden");
  };

  state.autoSaveTimer = setTimeout(commitNow, 3000);
  const noteInput = document.getElementById("txNoteInput");
  if (noteInput) noteInput.addEventListener("focus", clearAutoSave, { once: true });

  document.getElementById("saveNowBtn").onclick = commitNow;
  document.getElementById("switchIntentBtn").onclick = async () => {
    clearAutoSave();
    const corr = await api("/api/intent-correction", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ utterance: rawText, corrected_intent: altIntent }),
    });
    const updatedRes = {
      ...res,
      intent: altIntent,
      caption_ta: `${res.name} — ₹${formatAmt(res.amount)} ${altIntent === "payment" ? "வரவு" : "கடன்"}`,
      caption_en: `${res.name}, Rs ${formatAmt(res.amount)}, ${altIntent}`,
    };
    showEntryConfirmation(updatedRes, rawText);
    const learnRow = document.getElementById("learnStatusRow");
    if (learnRow) {
      learnRow.innerHTML = `Learned "${escapeHtml(rawText)}" → ${altIntent} <button type="button" class="btn-ghost" id="forgetCorrBtn" style="padding:2px 8px;font-size:12px">Forget this</button>`;
      document.getElementById("forgetCorrBtn").onclick = async () => {
        await api(`/api/intent-corrections/${corr.id}`, { method: "DELETE" });
        learnRow.textContent = "Forgotten.";
      };
    }
  };
  document.getElementById("cancelSaveBtn").onclick = () => {
    clearAutoSave();
    els.resultCard.innerHTML = `
      <div class="result-ta">ரத்து செய்யப்பட்டது</div>
      <div class="result-en">Cancelled — nothing was saved.</div>
    `;
  };
}

function renderQuestionCard(res, rawText) {
  let buttonsHtml = "";

  if (res.question_type === "entry_choice") {
    buttonsHtml = res.choices.map((choice, i) =>
      `<button type="button" data-choice="${i}" class="btn-primary">${escapeHtml(choice.label)}</button>`
    ).join("");
  } else if (res.question_type === "ambiguous_name" && res.candidates.length) {
    buttonsHtml = res.candidates
      .map(
        (c) =>
          `<button type="button" class="btn-primary cand-btn" data-cid="${c.id}" data-cname="${escapeHtml(c.name)}">${escapeHtml(c.name)}</button>`
      )
      .join("");
  } else if (res.question_type === "new_customer") {
    buttonsHtml = `
      <button type="button" class="btn-accent" id="addNewCustFromGate">Add "${escapeHtml(res.spoken_name)}"</button>
      ${res.candidates
        .map(
          (c) =>
            `<button type="button" class="btn-primary cand-btn" data-cid="${c.id}" data-cname="${escapeHtml(c.name)}">Use ${escapeHtml(c.name)} (learn alias)</button>`
        )
        .join("")}
    `;
  } else if (res.question_type === "amount_sanity") {
    buttonsHtml = `
      <button type="button" class="btn-accent" id="confirmAmtBtn">Confirm</button>
      <button type="button" class="btn-primary" id="editSanityAmtBtn">Edit</button>
    `;
  } else if (res.question_type === "duplicate_entry") {
    buttonsHtml = `
      <button type="button" class="btn-accent" id="confirmAmtBtn">Save again</button>
    `;
  } else if (res.question_type === "credit_limit") {
    buttonsHtml = `
      <button type="button" class="btn-accent" id="confirmAmtBtn">Allow</button>
    `;
  } else if (res.question_type === "high_amount" || res.question_type === "confirm_amount") {
    buttonsHtml = `
      <button type="button" class="btn-accent" id="confirmAmtBtn">Yes, ₹${formatAmt(res.amount)}</button>
    `;
  } else if (res.question_type === "intent") {
    const opts = res.intent_options || ["credit", "payment", "query", "remind"];
    const labels = {
      credit: "Credit (கடன்)",
      payment: "Payment (வரவு)",
      query: "Balance (பாக்கி)",
      remind: "Remind (நினைவூட்டு)",
    };
    buttonsHtml = opts
      .map((opt, idx) => `<button type="button" class="${idx === 0 ? "btn-primary" : "btn-ghost"} intent-pick-btn" data-intent="${opt}">${labels[opt] || opt}</button>`)
      .join("");
  } else if (res.question_type === "promise_date") {
    buttonsHtml = `
      <button type="button" class="btn-primary promise-pick-btn" data-phrase="today">Today</button>
      <button type="button" class="btn-primary promise-pick-btn" data-phrase="tomorrow">Tomorrow</button>
      <button type="button" class="btn-primary promise-pick-btn" data-phrase="next week">Next Week</button>
      <button type="button" class="btn-primary promise-pick-btn" data-phrase="month end">Month End</button>
    `;
  } else if (res.question_type === "missing_amount") {
    buttonsHtml = `
      <div class="command-form" style="width:100%">
        <input id="manualAmtInput" type="number" min="1" placeholder="Enter amount (Rs)" />
        <button type="button" class="btn-accent" id="applyAmtBtn">Confirm</button>
      </div>
    `;
  }

  els.resultCard.innerHTML = `
    <div class="result-ta">${escapeHtml(res.caption_ta)}</div>
    <div class="result-en">${escapeHtml(res.caption_en)}</div>
      <div class="action-row">
      ${buttonsHtml}
      <button type="button" class="btn-ghost" id="dismissQBtn">${res.question_type === "credit_limit" || res.question_type === "duplicate_entry" ? "Cancel" : "Dismiss"}</button>
    </div>
  `;

  document.getElementById("dismissQBtn").onclick = () => els.resultCard.classList.add("hidden");

  els.resultCard.querySelectorAll("[data-choice]").forEach(button => {
    button.onclick = () => submitText(res.choices[Number(button.dataset.choice)].text);
  });
  els.resultCard.querySelectorAll(".intent-pick-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      submitText(`${rawText} ${btn.dataset.intent}`);
    });
  });
  els.resultCard.querySelectorAll(".promise-pick-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      submitText(`${res.name} ${btn.dataset.phrase} kudupen`);
    });
  });

  els.resultCard.querySelectorAll(".cand-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const cid = Number(btn.dataset.cid);
      const cname = btn.dataset.cname;
      if (res.spoken_name && res.spoken_name.toLowerCase() !== cname.toLowerCase()) {
        await api("/api/alias", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ customer_id: cid, alias: res.spoken_name }),
        });
      }
      handleIngestResult(
        {
          ...res,
          customer_id: cid,
          name: cname,
          needs_question: false,
          caption_ta: `${cname} — ₹${formatAmt(res.amount || 0)} ${res.intent === "payment" ? "வரவு" : "கடன்"}`,
          caption_en: `${cname}, Rs ${formatAmt(res.amount || 0)}, ${res.intent}`,
        },
        rawText
      );
    });
  });

  const addBtn = document.getElementById("addNewCustFromGate");
  if (addBtn) {
    addBtn.onclick = async () => {
      const created = await api("/api/customers", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: res.spoken_name }),
      });
      await refreshLedger();
      handleIngestResult(
        {
          ...res,
          customer_id: created.id,
          name: created.name,
          needs_question: res.amount == null,
          question_type: res.amount == null ? "missing_amount" : null,
          caption_ta: `${created.name} — ₹${formatAmt(res.amount || 0)}`,
          caption_en: `${created.name}, Rs ${formatAmt(res.amount || 0)}, ${res.intent}`,
        },
        rawText
      );
    };
  }

  const confirmAmtBtn = document.getElementById("confirmAmtBtn");
  if (confirmAmtBtn) {
    confirmAmtBtn.onclick = () => {
      handleIngestResult(
        {
          ...res,
          needs_question: false,
          caption_ta: `${res.name} — ₹${formatAmt(res.amount)}`,
          caption_en: `${res.name}, Rs ${formatAmt(res.amount)}, ${res.intent}`,
        },
        rawText
      );
    };
  }

  const editSanityBtn = document.getElementById("editSanityAmtBtn");
  if (editSanityBtn) {
    editSanityBtn.onclick = () => {
      const valStr = window.prompt("Enter amount (Rs):", String(res.amount || ""));
      const val = Number(valStr);
      if (val > 0) {
        handleIngestResult(
          {
            ...res,
            amount: val,
            needs_question: false,
            caption_ta: `${res.name} — ₹${formatAmt(val)}`,
            caption_en: `${res.name}, Rs ${formatAmt(val)}, ${res.intent}`,
          },
          rawText
        );
      }
    };
  }

  const applyAmtBtn = document.getElementById("applyAmtBtn");
  if (applyAmtBtn) {
    applyAmtBtn.onclick = () => {
      const val = Number(document.getElementById("manualAmtInput").value);
      if (val > 0) {
        handleIngestResult(
          {
            ...res,
            amount: val,
            needs_question: false,
            caption_ta: `${res.name} — ₹${formatAmt(val)}`,
            caption_en: `${res.name}, Rs ${formatAmt(val)}, ${res.intent}`,
          },
          rawText
        );
      }
    };
  }
}

async function openCustomerDetail(cid, autoRemind = false) {
  const detail = await api(`/api/customers/${cid}`);
  const lastActiveTx = detail.transactions.find((t) => !t.is_undone);
  const txHtml = detail.transactions.length
    ? detail.transactions
        .map(
          (t) => `
      <div class="tx-item ${t.is_undone ? "tx-undone" : ""}">
        <div>
          <strong>${t.type.toUpperCase()}</strong> ₹${formatAmt(t.amount)}
          <div class="cust-meta">${t.created_at ? formatDateTime(t.created_at) + " • " : ""}${t.note ? `<strong>${escapeHtml(t.note)}</strong> • ` : ""}${escapeHtml(t.raw_text || "")}</div>
        </div>
        ${!t.is_undone ? `<div class="action-row"><button type="button" class="btn-ghost edit-tx-btn" data-tid="${t.id}" data-type="${t.type}" data-amt="${t.amount}" data-note="${escapeHtml(t.raw_text || "")}">✏️</button><button type="button" class="btn-ghost undo-item-btn" data-tid="${t.id}">Undo</button></div>` : ""}
      </div>
    `
        )
        .join("")
    : `<div class="note">No transactions yet.</div>`;

  els.detailContent.innerHTML = `
    <div class="section-header">
      <div>
        <h2 style="margin:0">${escapeHtml(detail.name)}</h2>
        <div class="cust-meta">Balance: ₹${formatAmt(detail.balance)} | Limit: ${detail.credit_limit > 0 ? "₹" + formatAmt(detail.credit_limit) : "Off"} ${detail.aliases.length ? "| Aliases: " + escapeHtml(detail.aliases.join(", ")) : ""}</div>
      </div>
      <div class="action-row">
        <button type="button" id="closeDetailBtn">✕</button>
      </div>
    </div>
    <div class="action-row" style="margin-bottom:12px">
      <button type="button" class="btn-accent" id="remindBtn">📲 Remind</button>
      ${detail.balance > 0 ? `<button type="button" class="btn-accent" id="markPaidBtn">✅ Mark Paid (₹${formatAmt(detail.balance)})</button>` : ""}
    </div>
    <details id="customerMoreTools" style="margin-bottom:12px">
      <summary style="cursor:pointer;font-weight:600">More tools</summary>
      <div class="action-row" style="margin:10px 0">
        <button type="button" id="toggleEditCustBtn" class="btn-ghost">✏️ Edit / Delete</button>
        <button type="button" class="btn-primary" id="statementBtn">📜 Statement</button>
        ${lastActiveTx ? `<button type="button" class="btn-ghost" id="repeatLastBtn">🔁 Repeat ₹${formatAmt(lastActiveTx.amount)}</button>` : ""}
        ${detail.balance > 0 ? `<button type="button" class="btn-primary" id="upiQrBtn">📱 UPI QR</button><button type="button" class="btn-ghost" id="settleCustBtn">🤝 Waive / Settle</button>` : ""}
      </div>
      <form id="editCustomerForm" class="card hidden" style="margin-bottom:12px">
        <div class="field"><label>Name</label><input id="editCustName" value="${escapeHtml(detail.name)}" required /></div>
        <div class="field"><label>Phone</label><input id="editCustPhone" value="${escapeHtml(detail.phone || "")}" /></div>
        <div class="field"><label>Credit Limit (₹, 0 = off)</label><input id="editCustLimit" type="number" min="0" value="${formatAmt(detail.credit_limit || 0)}" required /></div>
        <div class="field"><label>Reminder Language</label><select id="editCustLang"><option value="ta" ${detail.reminder_language === "ta" ? "selected" : ""}>Tamil (தமிழ்)</option><option value="en" ${detail.reminder_language === "en" ? "selected" : ""}>English</option></select></div>
        <div class="field"><label>Snooze Until</label><input id="editCustSnooze" type="date" value="${escapeHtml(detail.snooze_until || "")}" /></div>
        <div class="field"><label>Promise Date</label><input id="editCustPromise" type="date" value="${escapeHtml(detail.promised_date || "")}" /></div>
        <div class="flag-row"><span>Do Not Remind</span><input id="editCustDnr" type="checkbox" ${detail.do_not_remind ? "checked" : ""} /></div>
        <div class="action-row" style="margin-top:10px">
          <button type="submit" class="btn-primary">Save Changes</button>
          <button type="button" id="deleteCustBtn" class="btn-danger">Delete</button>
        </div>
      </form>
    </details>
    <div id="upiQrArea"></div>
    <div id="remindArea"></div>
    <h3>History</h3>
    ${txHtml}
  `;

  els.detailSheet.classList.remove("hidden");
  document.getElementById("closeDetailBtn").onclick = () => els.detailSheet.classList.add("hidden");
  document.getElementById("toggleEditCustBtn").onclick = () => {
    document.getElementById("editCustomerForm").classList.toggle("hidden");
  };
  document.getElementById("editCustomerForm").onsubmit = async (e) => {
    e.preventDefault();
    await api(`/api/customers/${cid}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: document.getElementById("editCustName").value.trim(),
        phone: document.getElementById("editCustPhone").value.trim(),
        credit_limit: Number(document.getElementById("editCustLimit").value),
        reminder_language: document.getElementById("editCustLang").value,
        snooze_until: document.getElementById("editCustSnooze").value || "",
        do_not_remind: document.getElementById("editCustDnr").checked,
      }),
    });
    const promVal = document.getElementById("editCustPromise").value || null;
    if (promVal !== (detail.promised_date || null)) {
      await api(`/api/customers/${cid}/promise`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ promised_date: promVal }),
      });
    }
    await refreshLedger();
    openCustomerDetail(cid);
  };
  document.getElementById("deleteCustBtn").onclick = async () => {
    await api(`/api/customers/${cid}`, { method: "DELETE" });
    els.detailSheet.classList.add("hidden");
    await refreshLedger();
  };
  document.getElementById("statementBtn").onclick = async () => {
    const st = await api(`/api/customers/${cid}/statement?lang=${state.lang}`);
    document.getElementById("remindArea").innerHTML = `
      <pre class="reminder-box" style="white-space:pre-wrap;font-family:inherit">${escapeHtml(st.message)}</pre>
      <div class="action-row">
        ${st.wa_me_url ? `<a href="${st.wa_me_url}" target="_blank" rel="noopener"><button type="button" class="btn-accent">📲 Share on WhatsApp</button></a>` : ""}
        <button type="button" class="btn-primary" id="copyStmtBtn">📋 Copy Statement</button>
      </div>
    `;
    document.getElementById("copyStmtBtn").onclick = () => navigator.clipboard?.writeText(st.message);
  };
  const repeatBtn = document.getElementById("repeatLastBtn");
  if (repeatBtn && lastActiveTx) {
    repeatBtn.onclick = () => {
      els.detailSheet.classList.add("hidden");
      state.interactionStartMs = performance.now();
      handleIngestResult(
        {
          intent: lastActiveTx.type,
          customer_id: cid,
          name: detail.name,
          spoken_name: detail.name,
          amount: lastActiveTx.amount,
          confidence: 1.0,
          needs_question: false,
          caption_ta: `${detail.name} — ₹${formatAmt(lastActiveTx.amount)} ${lastActiveTx.type === "payment" ? "வரவு" : "கடன்"}`,
          caption_en: `${detail.name}, Rs ${formatAmt(lastActiveTx.amount)}, ${lastActiveTx.type}`,
        },
        `[Repeat] ${detail.name} ${lastActiveTx.amount} ${lastActiveTx.type}`
      );
    };
  }
  els.detailContent.querySelectorAll(".edit-tx-btn").forEach((btn) => {
    btn.onclick = async () => {
      const tid = Number(btn.dataset.tid);
      const newAmtStr = window.prompt("Edit amount (Rs):", btn.dataset.amt);
      if (newAmtStr === null) return;
      const newAmt = Number(newAmtStr);
      if (!(newAmt > 0)) return;
      const newNote = window.prompt("Edit note:", btn.dataset.note || "");
      await api(`/api/transactions/${tid}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ amount: newAmt, raw_text: newNote ?? undefined }),
      });
      await refreshLedger();
      openCustomerDetail(cid);
    };
  });

  els.detailContent.querySelectorAll(".undo-item-btn").forEach((btn) => {
    btn.onclick = async () => {
      await api("/api/undo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ transaction_id: Number(btn.dataset.tid) }),
      });
      await refreshLedger();
      openCustomerDetail(cid);
    };
  });

  const loadReminder = async () => {
    const rem = await api(`/api/remind/${cid}?lang=${state.lang}`);
    const area = document.getElementById("remindArea");
    const reviewNote = rem.tamil_needs_review
      ? `<div class="note">Note: Tamil template should be reviewed by a native speaker.</div>`
      : "";
    if (rem.has_phone && rem.wa_me_url) {
      area.innerHTML = `
        <div class="reminder-box">${escapeHtml(rem.message)}</div>
        ${reviewNote}
        <a href="${rem.wa_me_url}" target="_blank" rel="noopener">
          <button type="button" class="btn-accent" style="width:100%">Open WhatsApp (wa.me)</button>
        </a>
      `;
    } else {
      area.innerHTML = `
        <div class="reminder-box">${escapeHtml(rem.message)}</div>
        <div class="note">No phone saved — remind in person or copy message.</div>
        ${reviewNote}
        <button type="button" class="btn-primary" id="copyRemBtn" style="width:100%;margin-top:8px">Copy Message</button>
      `;
      document.getElementById("copyRemBtn").onclick = () => navigator.clipboard?.writeText(rem.message);
    }
  };

  document.getElementById("remindBtn").onclick = loadReminder;
  const upiQrBtn = document.getElementById("upiQrBtn");
  if (upiQrBtn) {
    upiQrBtn.onclick = async () => {
      const s = state.settings || await api("/api/settings");
      const upiUri = `upi://pay?pa=${encodeURIComponent(s.upi_id)}&pn=${encodeURIComponent(s.shop_name)}&am=${encodeURIComponent(detail.balance)}&cu=INR`;
      const qrSrc = `https://api.qrserver.com/v1/create-qr-code/?size=180x180&data=${encodeURIComponent(upiUri)}`;
      document.getElementById("upiQrArea").innerHTML = `
        <div class="card" style="text-align:center;margin-bottom:12px">
          <img src="${qrSrc}" alt="UPI QR" width="180" height="180" style="border-radius:8px;background:#fff;padding:6px" />
          <div class="cust-meta" style="margin-top:6px;word-break:break-all">${escapeHtml(upiUri)}</div>
        </div>
      `;
    };
  }
  const markPaidBtn = document.getElementById("markPaidBtn");
  if (markPaidBtn) {
    markPaidBtn.onclick = async () => {
      await api("/api/commit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          customer_id: cid,
          type: "payment",
          amount: detail.balance,
          raw_text: "[Counter Mark Paid]",
          idempotency_key: (crypto?.randomUUID ? crypto.randomUUID() : `paid-${Date.now()}`),
        }),
      });
      await refreshLedger();
      speakText(state.lang === "ta" ? `${detail.name} முழு பாக்கி செலுத்தப்பட்டது` : `${detail.name} marked paid`);
      openCustomerDetail(cid);
    };
  }
  const settleBtn = document.getElementById("settleCustBtn");
  if (settleBtn) {
    settleBtn.onclick = async () => {
      await api(`/api/customers/${cid}/settle`, { method: "POST" });
      await refreshLedger();
      speakText(state.lang === "ta" ? `${detail.name} கணக்கு முடிக்கப்பட்டது` : `${detail.name} settled`);
      openCustomerDetail(cid);
    };
  }
  if (autoRemind) loadReminder();
}

async function submitAudioBlob(blob) {
  const form = new FormData();
  form.append("file", blob, "recording.webm");
  form.append("lang", state.lang);
  const res = await fetch("/api/ingest", {
    method: "POST",
    headers: { "X-Session-Id": state.sessionId },
    body: form,
  });
  if (!res.ok) {
    throw new Error("Audio upload failed");
  }
  const payload = await res.json();
  handleIngestResult(payload, payload.spoken_name || "[voice audio]");
}

function setupSpeech() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  const hasMediaRecorder = !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.MediaRecorder);

  const startLocalAudioRecording = async () => {
    if (state.listening && state.mediaRecorder) {
      state.mediaRecorder.stop();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const rec = new MediaRecorder(stream);
      state.audioChunks = [];
      state.mediaRecorder = rec;
      state.listening = true;
      els.micBtn.classList.add("listening");
      updateLangUI();
      els.speechNote.textContent = "Recording local audio (tap mic again to send to ASR)...";

      rec.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) state.audioChunks.push(ev.data);
      };
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        state.listening = false;
        els.micBtn.classList.remove("listening");
        updateLangUI();
        const blob = new Blob(state.audioChunks, { type: rec.mimeType || "audio/webm" });
        els.speechNote.textContent = "Transcribing via local ASR...";
        try {
          await submitAudioBlob(blob);
          els.speechNote.textContent = "";
        } catch (err) {
          els.speechNote.textContent = `Local ASR error: ${err.message}`;
        }
      };
      rec.start();
    } catch (err) {
      state.listening = false;
      els.micBtn.classList.remove("listening");
      els.speechNote.textContent = `Microphone error (${err.message}) — use the text box.`;
    }
  };

  const showMicUnavailable = (errMsg) => {
    const msg = errMsg || t("mic_unavailable", "Mic not available, please type");
    setOrbState("error", "", msg);
    const td = document.getElementById("typeDrawer");
    if (td) td.classList.add("open");
    if (els.commandInput) els.commandInput.focus();
  };

  if ((!SpeechRec && !hasMediaRecorder) || !window.isSecureContext) {
    els.micBtn.addEventListener("click", () => showMicUnavailable());
    return;
  }

  const startBrowserSpeech = () => {
    if (state.listening) return;
    const rec = new SpeechRec();
    rec.lang = state.lang === "ta" ? "ta-IN" : "en-IN";
    rec.interimResults = true;
    rec.maxAlternatives = 5;
    state.recognition = rec;
    state.listening = true;
    els.micBtn.classList.add("listening");
    setOrbState("listening");
    updateLangUI();

    rec.onresult = (event) => {
      const res0 = event.results[0];
      const primary = res0[0].transcript;
      els.commandInput.value = primary;
      if (res0.isFinal) {
        setOrbState("processing", primary);
        const alts = [];
        for (let i = 0; i < res0.length; i++) {
          if (res0[i]?.transcript) alts.push(res0[i].transcript.trim());
        }
        submitText(primary, alts);
      }
    };
    rec.onerror = (event) => {
      if (event.error === "not-allowed" || event.error === "service-not-allowed") {
        showMicUnavailable(t("mic_unavailable", "Mic not available, please type"));
      } else {
        setOrbState("error", "", `Speech error (${event.error})`);
      }
    };
    rec.onend = () => {
      state.listening = false;
      els.micBtn.classList.remove("listening");
      if (document.getElementById("voiceOrb")?.dataset.state === "listening") {
        setOrbState("idle");
      }
      updateLangUI();
    };
    try {
      rec.start();
    } catch {
      state.listening = false;
      els.micBtn.classList.remove("listening");
      showMicUnavailable();
    }
  };

  const toggleMic = () => {
    state.interactionStartMs = performance.now();
    if ((state.asrEngine === "local" || !SpeechRec) && hasMediaRecorder) {
      startLocalAudioRecording();
      return;
    }
    if (state.listening && state.recognition) {
      state.recognition.stop();
    } else if (SpeechRec) {
      startBrowserSpeech();
    } else {
      showMicUnavailable();
    }
  };

  let holdStartMs = 0;
  els.micBtn.addEventListener("contextmenu", (e) => e.preventDefault());
  els.micBtn.addEventListener("pointerdown", () => {
    holdStartMs = performance.now();
    if (!state.listening) toggleMic();
  });
  els.micBtn.addEventListener("pointerup", () => {
    if (holdStartMs && performance.now() - holdStartMs > 380 && state.listening && state.recognition) {
      state.recognition.stop();
    }
    holdStartMs = 0;
  });
  els.micBtn.addEventListener("pointercancel", () => {
    holdStartMs = 0;
    if (state.listening && state.recognition) state.recognition.stop();
  });
  els.micBtn.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      toggleMic();
    }
  });

  if (new URLSearchParams(window.location.search).get("listen") === "1") {
    state.interactionStartMs = performance.now();
    if ((state.asrEngine === "local" || !SpeechRec) && hasMediaRecorder) {
      startLocalAudioRecording();
    } else if (SpeechRec) {
      startBrowserSpeech();
    }
  }
}

els.ttsToggleBtn.addEventListener("click", () => {
  state.ttsEnabled = !state.ttsEnabled;
  els.ttsToggleBtn.setAttribute("aria-pressed", String(state.ttsEnabled));
  els.ttsToggleBtn.style.opacity = state.ttsEnabled ? "1" : "0.45";
});

document.getElementById("ledgerSearchInput")?.addEventListener("input", (e) => {
  state.ledgerSearch = e.target.value || "";
  renderLedger();
});

const todayBtn = document.getElementById("todaySummaryBtn");
if (todayBtn) {
  todayBtn.onclick = async () => {
    const s = await api(`/api/daily-summary?lang=${state.lang}`);
    speakText(s.text);
    els.resultCard.classList.remove("hidden");
    els.resultCard.innerHTML = `
      <div class="result-ta">${escapeHtml(s.text_ta)}</div>
      <div class="result-en">${escapeHtml(s.text_en)}</div>
      <button type="button" id="closeTodayBtn">Close</button>
    `;
    document.getElementById("closeTodayBtn").onclick = () => els.resultCard.classList.add("hidden");
  };
}

const rf = document.getElementById("restoreFileInput");
if (rf) {
  rf.onchange = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const box = document.getElementById("restorePreviewBox");
    try {
      const backupObj = JSON.parse(await file.text());
      const dry = await api("/api/restore", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ backup: backupObj, confirm: false }),
      });
      box.classList.remove("hidden");
      box.innerHTML = `
        <div class="note">Dry-run: ${dry.counts.customers} customers, ${dry.counts.transactions} transactions, ${dry.counts.aliases} aliases. Replace current data?</div>
        <div class="action-row">
          ${state.settings?.feature_pin_lock && state.settings?.has_pin ? '<input id="restorePin" type="password" inputmode="numeric" maxlength="4" placeholder="Current PIN">' : ""}
          <button type="button" class="btn-danger" id="confirmRestoreBtn">Confirm Replace</button>
          <button type="button" class="btn-ghost" id="cancelRestoreBtn">Cancel</button>
        </div>
      `;
      document.getElementById("cancelRestoreBtn").onclick = () => box.classList.add("hidden");
      document.getElementById("confirmRestoreBtn").onclick = async () => {
        try {
          await api("/api/restore", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ backup: backupObj, confirm: true, pin: document.getElementById("restorePin")?.value }),
          });
          box.textContent = "Restore completed.";
          await refreshLedger();
        } catch (err) {
          box.textContent = err.message;
        }
      };
    } catch (err) {
      box.classList.remove("hidden");
      box.innerHTML = `<div class="note" style="color:#f87171">${escapeHtml(err.message || "Invalid backup file")}</div>`;
    }
  };
}

async function renderCollectFirst() {
  const el = document.getElementById("collectFirstCard");
  if (!el || !state.settings?.feature_collect_priority) {
    if (el) el.classList.add("hidden");
    return;
  }
  const hideDemo = state.settings?.feature_onboarding && !state.settings?.show_demo_data;
  if (hideDemo) {
    el.classList.add("hidden");
    return;
  }
  try {
    const data = await api("/api/collect-priority?limit=5");
    const items = data.items || [];
    if (!items.length) {
      el.classList.add("hidden");
      return;
    }
    el.classList.remove("hidden");
    el.innerHTML = `
      <details><summary>${escapeHtml(t("collect_first_heading"))}</summary>
      ${items.map((it) => `
        <div class="cust-meta" style="display:flex;justify-content:space-between;padding:2px 0">
          <span><strong>${escapeHtml(it.name)}</strong> — ${escapeHtml(state.lang === "ta" ? it.explanation_ta : it.explanation_en)}</span>

        </div>
      `).join("")}</details>
    `;
  } catch {
    el.classList.add("hidden");
  }
}

document.querySelectorAll(".filter-tab").forEach((pill) => {
  pill.addEventListener("click", () => {
    document.querySelectorAll(".filter-tab").forEach((p) => p.classList.remove("active"));
    pill.classList.add("active");
    state.ledgerFilter = pill.dataset.filter || "all";
    renderLedger();
  });
});

document.getElementById("eodBtn")?.addEventListener("click", async () => {
  const rep = await api(`/api/eod-report?lang=${state.lang}`);
  els.resultCard.classList.remove("hidden");
  els.resultCard.innerHTML = `
    <div class="result-ta">இன்றைய கணக்கு / Day-Close Report</div>
    <pre class="reminder-box" style="white-space:pre-wrap;font-family:inherit">${escapeHtml(rep.text)}</pre>
    <div class="action-row">
      <button type="button" class="btn-primary" id="copyEodBtn">📋 Copy Summary</button>
      <a href="/api/export/csv" download="udhaar_ledger.csv"><button type="button" class="btn-accent">⬇️ Download CSV</button></a>
      <button type="button" class="btn-ghost" id="closeEodBtn">Close</button>
    </div>
  `;
  document.getElementById("copyEodBtn").onclick = () => navigator.clipboard?.writeText(rep.text);
  document.getElementById("closeEodBtn").onclick = () => els.resultCard.classList.add("hidden");
});

document.getElementById("remindAllBtn")?.addEventListener("click", async () => {
  const overdueList = state.customers.filter((c) => c.overdue && c.balance > 0);
  if (!overdueList.length) {
    els.resultCard.classList.remove("hidden");
    els.resultCard.innerHTML = `<div class="result-en">No overdue customers right now.</div>`;
    return;
  }
  let idx = 0;
  const showStep = async () => {
    if (idx >= overdueList.length) {
      els.resultCard.innerHTML = `<div class="result-ta">அனைத்தும் முடிந்தது</div><div class="result-en">All overdue reminders reviewed.</div>`;
      return;
    }
    const cust = overdueList[idx];
    const rem = await api(`/api/remind/${cust.id}?lang=${state.lang}`);
    els.resultCard.classList.remove("hidden");
    els.resultCard.innerHTML = `
      <div class="result-ta">Overdue ${idx + 1}/${overdueList.length}: ${escapeHtml(cust.name)} (₹${formatAmt(cust.balance)})</div>
      <div class="reminder-box">${escapeHtml(rem.message)}</div>
      <div class="action-row">
        ${rem.wa_me_url ? `<a href="${rem.wa_me_url}" target="_blank" rel="noopener"><button type="button" class="btn-accent">📲 Open WhatsApp</button></a>` : `<button type="button" class="btn-primary" id="copyQueueRemBtn">Copy Message</button>`}
        <button type="button" class="btn-ghost" id="nextOverdueBtn">Next →</button>
      </div>
    `;
    document.getElementById("copyQueueRemBtn")?.addEventListener("click", () => navigator.clipboard?.writeText(rem.message));
    document.getElementById("nextOverdueBtn").onclick = () => { idx += 1; showStep(); };
  };
  showStep();
});

els.langTaBtn?.addEventListener("click", () => {
  state.lang = "ta";
  updateLangUI();
  renderLedger();
  renderCollectFirst();
});
els.langEnBtn?.addEventListener("click", () => {
  state.lang = "en";
  updateLangUI();
  renderLedger();
  renderCollectFirst();
});

els.commandForm.addEventListener("submit", (e) => {
  e.preventDefault();
  state.interactionStartMs = performance.now();
  const text = els.commandInput.value.trim();
  submitText(text);
});

els.addCustBtn.addEventListener("click", () => {
  document.getElementById("newCustName").value = "";
  document.getElementById("newCustPhone").value = "";
  if ("contacts" in navigator && "ContactsManager" in window) {
    els.contactPickerWrap.classList.remove("hidden");
  } else {
    els.contactPickerWrap.classList.add("hidden");
  }
  els.addCustomerSheet.classList.remove("hidden");
});

els.closeAddCustBtn.addEventListener("click", () => els.addCustomerSheet.classList.add("hidden"));

els.pickContactBtn.addEventListener("click", async () => {
  try {
    const picked = await navigator.contacts.select(["name", "tel"], { multiple: false });
    if (picked && picked.length) {
      if (picked[0].name?.length) document.getElementById("newCustName").value = picked[0].name[0];
      if (picked[0].tel?.length) document.getElementById("newCustPhone").value = picked[0].tel[0];
    }
  } catch {
    // Graceful fallback: user can type manually
  }
});

els.addCustomerForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = document.getElementById("newCustName").value.trim();
  const phone = document.getElementById("newCustPhone").value.trim() || null;
  if (!name) return;
  await api("/api/customers", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, phone }),
  });
  els.addCustomerSheet.classList.add("hidden");
  await refreshLedger();
});

els.resetShopBtn?.addEventListener("click", async () => {
  if (!window.confirm(t("reset_shop_confirm"))) return;
  await api("/api/shop/reset", { method: "POST" });
  if (state.settings) state.settings.show_demo_data = false;
  els.resetDemoNote.textContent = t("reset_shop_done");
  await refreshLedger();
});

document.getElementById("clearFailureLogBtn")?.addEventListener("click", async () => {
  const res = await api("/api/failure-log/clear", { method: "POST" });
  els.resetDemoNote.textContent = `Failure log cleared (${res.deleted} rows).`;
});

const FEATURE_FLAG_META = [
  { key: "feature_onboarding", label: "First-run voice onboarding" },
  { key: "feature_voice_cancel_promise", label: "Voice cancel & promise-to-pay" },
  { key: "feature_payment_receipt", label: "Payment receipt (Send thanks)" },
  { key: "feature_duplicate_guard", label: "Duplicate-entry guard" },
  { key: "feature_customer_prefs", label: "Per-customer reminder prefs" },
  { key: "feature_collect_priority", label: "Collect first priority list" },
  { key: "feature_backup_restore", label: "JSON backup & restore" },
  { key: "feature_item_notes_history", label: "Item notes & history readback" },
  { key: "feature_pin_lock", label: "Casual 4-digit PIN lock" },
  { key: "feature_daily_summary", label: "Daily voice summary" },
];

function _populateSettingsSheet(s) {
  document.getElementById("setShopName").value = s.shop_name;
  document.getElementById("setUpi").value = s.upi_id;
  document.getElementById("setOverdue").value = s.overdue_days;
  document.getElementById("setLang").value = s.default_lang;
  const fc = document.getElementById("featureFlagsContainer");
  if (fc) {
    fc.innerHTML = `
      <div style="font-weight:600;margin-bottom:6px">Feature Flags</div>
      ${FEATURE_FLAG_META.map((f) => `
        <label class="flag-row">
          <span>${escapeHtml(f.label)}</span>
          <input type="checkbox" class="feat-flag-cb" data-key="${f.key}" ${s[f.key] ? "checked" : ""} />
        </label>
      `).join("")}
      <div class="field" style="margin-top:8px"><label for="setDupWin">Duplicate Guard Window (sec)</label><input id="setDupWin" type="number" min="10" max="3600" value="${s.duplicate_window_sec || 120}" /></div>
      <div class="field"><label for="setPinIdle">PIN Idle Timeout (min)</label><input id="setPinIdle" type="number" min="1" max="120" value="${s.pin_idle_minutes || 5}" /></div>
    `;
  }
  const llmNote = document.getElementById("llmStatusNote");
  if (llmNote) llmNote.textContent = `Optional LLM: ${s.llm_status || "LLM not set"}`;
}

els.settingsBtn.addEventListener("click", async () => {
  if (state.settings) {
    _populateSettingsSheet(state.settings);
    els.settingsSheet.classList.remove("hidden");
  }
  try {
    const s = await api("/api/settings");
    state.settings = s;
    _populateSettingsSheet(s);
    els.settingsSheet.classList.remove("hidden");
  } catch (err) {
    if (!state.settings) showToast(err.message || "Failed to load settings", "error");
  }
});

els.closeSettingsBtn.addEventListener("click", () => els.settingsSheet.classList.add("hidden"));

els.settingsForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const payload = {
    shop_name: document.getElementById("setShopName").value,
    upi_id: document.getElementById("setUpi").value,
    overdue_days: Number(document.getElementById("setOverdue").value),
    default_lang: document.getElementById("setLang").value,
    duplicate_window_sec: Number(document.getElementById("setDupWin")?.value || 120),
    pin_idle_minutes: Number(document.getElementById("setPinIdle")?.value || 5),
  };
  document.querySelectorAll(".feat-flag-cb").forEach((cb) => {
    payload[cb.dataset.key] = cb.checked;
  });
  const updated = await api("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  state.settings = updated;
  state.lang = updated.default_lang;
  els.shopTitle.textContent = updated.shop_name;
  els.settingsSheet.classList.add("hidden");
  updateLangUI();
  await refreshLedger();
});

function initResponsiveVoiceShell() {
  const mq = window.matchMedia("(max-width: 639px)");
  const phoneMicSlot = document.getElementById("phoneMicSlot");
  const desktopMicHost = document.querySelector(".voice-input-bar");
  const typeDrawer = document.getElementById("typeDrawer");
  const ledgerPanel = document.getElementById("ledgerPanel");
  const menuSheet = document.getElementById("menuSheet");

  const syncMicPlacement = () => {
    if (!els.micBtn || !phoneMicSlot || !desktopMicHost) return;
    if (mq.matches) {
      if (els.micBtn.parentElement !== phoneMicSlot) phoneMicSlot.appendChild(els.micBtn);
    } else {
      if (els.micBtn.parentElement !== desktopMicHost) desktopMicHost.prepend(els.micBtn);
      typeDrawer?.classList.remove("open");
      ledgerPanel?.classList.remove("open");
    }
  };
  mq.addEventListener("change", syncMicPlacement);
  syncMicPlacement();

  document.getElementById("phoneTypeBtn")?.addEventListener("click", () => {
    typeDrawer?.classList.toggle("open");
    if (typeDrawer?.classList.contains("open")) els.commandInput?.focus();
  });
  document.getElementById("closeTypeBtn")?.addEventListener("click", () => {
    typeDrawer?.classList.remove("open");
  });
  document.getElementById("phoneLedgerBtn")?.addEventListener("click", () => {
    ledgerPanel?.classList.add("open");
  });
  document.getElementById("closeLedgerBtn")?.addEventListener("click", () => {
    ledgerPanel?.classList.remove("open");
  });

  document.getElementById("menuBtn")?.addEventListener("click", () => {
    menuSheet?.classList.remove("hidden");
  });
  document.getElementById("closeMenuBtn")?.addEventListener("click", () => {
    menuSheet?.classList.add("hidden");
  });
  document.getElementById("menuSettingsBtn")?.addEventListener("click", () => {
    menuSheet?.classList.add("hidden");
    els.settingsBtn?.click();
  });
  document.getElementById("menuMoreToolsBtn")?.addEventListener("click", () => {
    menuSheet?.classList.add("hidden");
    const mt = document.getElementById("moreToolsSection");
    if (mt) {
      mt.style.display = "block";
      mt.open = true;
      mt.scrollIntoView({ behavior: "smooth" });
    }
  });
  document.getElementById("menuAboutBtn")?.addEventListener("click", () => {
    menuSheet?.classList.add("hidden");
    els.settingsBtn?.click();
    setTimeout(() => document.getElementById("pipelineStatus")?.scrollIntoView({ behavior: "smooth" }), 80);
  });

  if (window.visualViewport && typeDrawer) {
    window.visualViewport.addEventListener("resize", () => {
      if (!mq.matches) return;
      const kbOffset = Math.max(0, window.innerHeight - window.visualViewport.height);
      typeDrawer.style.bottom = kbOffset > 40 ? `${kbOffset + 12}px` : "";
    });
  }

  document.addEventListener("keydown", (e) => {
    const tag = (document.activeElement?.tagName || "").toLowerCase();
    const editing = tag === "input" || tag === "textarea" || tag === "select";
    if (e.key === " " && !editing) {
      e.preventDefault();
      els.micBtn?.click();
    } else if (e.key === "Escape") {
      if (state.listening && state.recognition) state.recognition.stop();
      typeDrawer?.classList.remove("open");
      ledgerPanel?.classList.remove("open");
      menuSheet?.classList.add("hidden");
      els.settingsSheet?.classList.add("hidden");
      els.detailSheet?.classList.add("hidden");
      els.addCustomerSheet?.classList.add("hidden");
    }
  });
}

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/sw.js").catch(() => {});
}

window.addEventListener("online", () => {
  drainRetryQueue();
});

initResponsiveVoiceShell();
setupSpeech();
setInterval(updateClock, 30000);
initPinLockUI();
loadInitial();
