# SHNU GPT private beta page

A small chat page for invited testers of SHNU GPT. Nothing here is public: every page needs a tester login,
search engines are told to stay away, and the usage log goes only to a private Hugging Face dataset.

## What testers see

- A chat with SHNU. Each turn sits on a rising line of nodes, like the Mashnu mark: hollow for the tester, solid
  indigo for SHNU, amber while SHNU is thinking (with a seconds counter, since CPU replies take a few seconds).
- **Demo tools** (weather, currency, reminders). With them on, a tool request shows the call SHNU chose as a filled
  slip; a request no tool fits shows that SHNU passed it on. Tools never run.
- 👍 / 👎 on every reply, an optional "what was wrong" note after 👎, and a **Send feedback** box.
- **About this beta**: who writes the replies (SHNU 125M, trained from scratch by Mashnu AI; the tool-call model
  fine-tuned by Mashnu AI on Qwen2.5-0.5B-Instruct, Apache-2.0), limits, and what is kept.

## How it fits together

```
tester ──HTTPS──> Caddy ──> server.py (FastAPI, :7860) ──> shnu serve /chat (:8000, tested launch path)
                                  │
                                  └── events-*.jsonl ──every 5 min──> private dataset Kirancrispy/shnu-gpt-beta-logs
```

`server.py` never loads a model. It handles logins (signed cookies, `BETA_USERS`), one generation at a time with
a visible queue, 60 messages per tester per hour, and logs `login`, `chat` (message, reply, route, latency),
`rating` and `feedback` events. It refuses to push logs if the dataset is public.

## Run it

- **Oracle Cloud (Always Free A1 VM):** `oracle/setup.sh` installs everything, asks once for a Hugging Face token
  (read `Kirancrispy/shnu-gpt`, write `Kirancrispy/shnu-gpt-beta-logs`), starts both services, gets HTTPS from
  Caddy on `<ip>.sslip.io` (or `DOMAIN=...`) and prints your own login. Then `oracle/check.sh` checks it end to
  end. Testers: `oracle/add-tester.sh NAME` prints a password; `oracle/remove-tester.sh NAME` revokes it.
- **Locally, no models:** `python stub_backend.py 8911 &` then
  `SHNU_BACKEND_URL=http://127.0.0.1:8911 COOKIE_SECURE=0 uvicorn server:app --port 7861` and open
  http://127.0.0.1:7861 (no login without `BETA_USERS`; localhost only). `smoke_test.py` checks the API.
- **Kaggle, real models:** `scripts/kaggle/beta_e2e_kernel.py` runs both servers on the private release and checks
  the page's API through a throwaway login, including the log push.
