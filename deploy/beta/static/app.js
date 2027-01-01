"use strict";
// SHNU private beta page. Everything SHNU writes goes in with textContent, never as HTML.

const $ = (id) => document.getElementById(id);
const trail = $("trail"), form = $("composer"), input = $("composer-input"), sendBtn = $("send");
const tools = $("demo-tools"), statusEl = $("status");
const tpl = $("tpl-turn");

let history = [];                       // turns sent back to SHNU: {role, content}
let conversation = newId();
let busy = false;

function newId() { return Math.random().toString(36).slice(2, 14); }

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  if (r.status === 401) { location.href = "/login"; throw new Error("signed out"); }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || `Something went wrong (error ${r.status}).`);
  return j;
}

function addTurn(kind, who) {
  const li = tpl.content.firstElementChild.cloneNode(true);
  li.classList.add(kind);
  li.querySelector(".who").textContent = who;
  trail.append(li);
  document.body.classList.add("has-chat");
  return li;
}

function paragraphs(el, text) {
  el.replaceChildren();
  for (const chunk of text.split(/\n{2,}/)) {
    const p = document.createElement("p");
    p.textContent = chunk;
    el.append(p);
  }
}

function scrollDown() {
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  window.scrollTo({top: document.body.scrollHeight, behavior: reduce ? "auto" : "smooth"});
}

const THUMB = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 10v11H4a1 1 0 0 1-1-1v-9a1 1 0 0 1 1-1h3Zm0 0 4-7a2 2 0 0 1 2.9 2.2L13 10h5.6a2 2 0 0 1 2 2.4l-1.4 7A2 2 0 0 1 17.2 21H7"/></svg>';

function rating(li, turn) {
  const row = document.createElement("div");
  row.className = "rate";
  const up = document.createElement("button"), down = document.createElement("button");
  up.type = down.type = "button";
  up.innerHTML = THUMB; down.innerHTML = THUMB;
  down.querySelector("svg").style.transform = "rotate(180deg)";
  up.setAttribute("aria-label", "Helpful reply"); down.setAttribute("aria-label", "Not a helpful reply");
  up.setAttribute("aria-pressed", "false"); down.setAttribute("aria-pressed", "false");
  const thanks = document.createElement("span");
  thanks.className = "thanks";
  row.append(up, down, thanks);

  const pick = async (liked) => {
    const same = (liked ? up : down).getAttribute("aria-pressed") === "true";
    const value = same ? null : liked;
    up.setAttribute("aria-pressed", String(value === true));
    down.setAttribute("aria-pressed", String(value === false));
    thanks.textContent = value === null ? "" : "Thanks, noted.";
    li.querySelector(".why")?.remove();
    try { await api("/api/rate", {conversation, turn, liked: value}); } catch (e) { thanks.textContent = e.message; }
    if (value === false) askWhy(li, turn);
  };
  up.addEventListener("click", () => pick(true));
  down.addEventListener("click", () => pick(false));
  li.append(row);
}

function askWhy(li, turn) {
  const f = document.createElement("form");
  f.className = "why";
  const box = document.createElement("input");
  box.placeholder = "What was wrong? (optional)";
  box.setAttribute("aria-label", "What was wrong with this reply");
  box.maxLength = 1000;
  const b = document.createElement("button");
  b.className = "primary"; b.textContent = "Send";
  f.append(box, b);
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!box.value.trim()) return;
    try {
      await api("/api/rate", {conversation, turn, liked: false, note: box.value.trim()});
      f.replaceWith(Object.assign(document.createElement("p"), {className: "fineprint", textContent: "Sent. That helps."}));
    } catch (err) { box.value = ""; box.placeholder = err.message; }
  });
  li.append(f);
  box.focus();
}

function renderCall(body, call) {
  const slip = document.createElement("div");
  slip.className = "slip";
  const name = document.createElement("p");
  name.className = "slip-name";
  name.textContent = call.name;
  const dl = document.createElement("dl");
  for (const [k, v] of Object.entries(call.arguments || {})) {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = k; dd.textContent = typeof v === "string" ? `"${v}"` : JSON.stringify(v);
    dl.append(dt, dd);
  }
  const note = document.createElement("p");
  note.className = "slip-note";
  note.textContent = "Demo tools don't run in this beta. This is the call SHNU chose.";
  slip.append(name, dl, note);
  body.replaceChildren(slip);
}

async function send(text) {
  text = text.trim();
  if (!text || busy) return;
  busy = true; sendBtn.disabled = true;
  const sent = addTurn("user", "You");
  paragraphs(sent.querySelector(".body"), text);
  input.value = ""; grow();

  const li = addTurn("thinking", "SHNU");
  const body = li.querySelector(".body");
  body.innerHTML = '<p class="thinking-text">Thinking…</p>';
  const started = Date.now(), think = body.firstElementChild;
  const tick = setInterval(() => { think.textContent = `Thinking… ${Math.round((Date.now() - started) / 1000)}s`; }, 1000);
  scrollDown();

  try {
    const r = await api("/api/chat", {message: text, history, demo_tools: tools.checked, conversation});
    li.classList.remove("thinking");
    history.push({role: "user", content: text});
    if (r.kind === "call") {
      li.classList.add("call"); li.querySelector(".who").textContent = "SHNU wants to call a tool";
      renderCall(body, r.call);
    } else if (r.kind === "handoff") {
      li.classList.add("handoff"); li.querySelector(".who").textContent = "SHNU passed this on";
      paragraphs(body, "None of the demo tools fits this request, so a real assistant would hand it to a person or a bigger model.");
    } else if (r.kind === "notice") {
      li.classList.add("notice");
      paragraphs(body, r.text);
      history.pop();
    } else {
      li.classList.add("shnu");
      paragraphs(body, r.text);
    }
    if (r.raw) history.push({role: "assistant", content: r.raw});
    if (r.kind !== "notice") rating(li, r.turn);
  } catch (e) {
    li.classList.remove("thinking"); li.classList.add("notice");
    paragraphs(body, e.message);
  } finally {
    clearInterval(tick);
    busy = false; sendBtn.disabled = false; input.focus(); scrollDown();
  }
}

function grow() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 160) + "px";
}

form.addEventListener("submit", (e) => { e.preventDefault(); send(input.value); });
input.addEventListener("input", grow);
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(input.value); }
});

document.querySelectorAll(".starters button").forEach((b) => b.addEventListener("click", () => {
  if (b.dataset.tools) tools.checked = true;
  send(b.dataset.prompt);
}));

$("new-chat").addEventListener("click", () => {
  if (busy) return;
  history = []; conversation = newId();
  trail.replaceChildren();
  document.body.classList.remove("has-chat");
  input.focus();
});

$("sign-out").addEventListener("click", async () => {
  await fetch("/api/logout", {method: "POST"}).catch(() => {});
  location.href = "/login";
});

// sheets
document.querySelectorAll("[data-open]").forEach((b) => b.addEventListener("click", () => $(b.dataset.open).showModal()));
document.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", () => b.closest("dialog").close()));
$("feedback-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const box = $("feedback-text"), msg = $("feedback-msg");
  if (!box.value.trim()) { msg.className = "form-msg error"; msg.textContent = "Write something first."; return; }
  try {
    await api("/api/feedback", {text: box.value.trim()});
    box.value = ""; msg.className = "form-msg"; msg.textContent = "Sent. Thank you.";
    setTimeout(() => { $("feedback").close(); msg.textContent = ""; }, 1200);
  } catch (err) { msg.className = "form-msg error"; msg.textContent = err.message; }
});

// status line: starting up, queue, ready
async function poll() {
  try {
    const s = await api("/api/status");
    $("about-meta").textContent = `Model release ${s.model_revision}. Signed in as ${s.user}.`;
    if (s.open_access) $("sign-out").hidden = true;
    if (!s.ready) { statusEl.className = "status warn"; statusEl.textContent = "SHNU is starting up. Loading the models takes a few minutes."; }
    else if (s.waiting > 1) { statusEl.className = "status"; statusEl.textContent = `${s.waiting - 1} ${s.waiting === 2 ? "person is" : "people are"} ahead of you. SHNU answers one message at a time.`; }
    else { statusEl.className = "status"; statusEl.textContent = ""; }
  } catch { /* keep the last line */ }
}
poll();
setInterval(poll, 8000);
input.focus();
