"use strict";
const form = document.getElementById("login-form");
const msg = document.getElementById("login-msg");
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = form.name.value.trim(), password = form.password.value;
  if (!name || !password) { msg.textContent = "Enter your name and password."; return; }
  const btn = form.querySelector("button");
  btn.disabled = true; msg.textContent = "";
  try {
    const r = await fetch("/api/login", {method: "POST", headers: {"Content-Type": "application/json"},
                                         body: JSON.stringify({name, password})});
    const j = await r.json().catch(() => ({}));
    if (r.ok) { location.href = "/"; return; }
    msg.textContent = j.error || "Sign-in didn't work. Try again.";
  } catch { msg.textContent = "Can't reach the beta right now. Check your connection and try again."; }
  btn.disabled = false;
});
