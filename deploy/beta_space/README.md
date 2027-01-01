---
title: SHNU GPT private beta
emoji: 💬
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.34.0
python_version: "3.11"
app_file: app.py
pinned: false
short_description: Private beta chat for SHNU GPT by Mashnu AI
---

# SHNU GPT private beta

Private chat page for invited testers of SHNU GPT (Mashnu AI). Keep this Space private.

- **Model:** private repo `Kirancrispy/shnu-gpt`, revision `b43890a` (SHNU 125M, trained from scratch by Mashnu AI,
  writes every reply; tool-call model fine-tuned by Mashnu AI on Qwen2.5-0.5B-Instruct, Apache-2.0).
- **Serving:** the tested `shnu serve` /chat endpoint (shnu-llm commit `8c46a4c`) on localhost, Gradio page in front.
- **Logs:** chats, 👍/👎 and written feedback go to the private dataset `Kirancrispy/shnu-gpt-beta-logs`
  (`events/*.jsonl`) every 5 minutes, only while that dataset is private.

Secrets: `HF_TOKEN` (read the model repo, write the logs dataset). Optional `BETA_USERS`
(`name:password;name2:password2`) adds a tester login page.

Free CPU hardware: the Space sleeps after 48 hours without visits; the first visit after that takes a few minutes
while the models load.
