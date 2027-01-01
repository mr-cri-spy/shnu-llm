#!/usr/bin/env bash
# One-time setup of the SHNU GPT private beta on an Oracle Cloud Always Free VM
# (Ampere A1, Ubuntu 22.04 or 24.04, 2 OCPU / 12 GB is plenty). Run as the default "ubuntu" user:
#
#   curl -fsSLO https://raw.githubusercontent.com/mr-cri-spy/shnu-llm/beta/private-demo/deploy/beta/oracle/setup.sh
#   bash setup.sh                      # or: DOMAIN=beta.example.com bash setup.sh
#
# It asks once for a Hugging Face token (typed here, never shown or sent anywhere else) that can read
# Kirancrispy/shnu-gpt and write Kirancrispy/shnu-gpt-beta-logs. Everything stays private: the page needs a
# tester login, search engines are told to stay away, and the logs only go to a private dataset.
set -euo pipefail

REF="${REF:-beta/private-demo}"
REPO_URL="https://github.com/mr-cri-spy/shnu-llm.git"
APP=/opt/shnu-llm
ETC=/etc/shnu-beta
SHNU_REPO=Kirancrispy/shnu-gpt
SHNU_REV=b43890a2816e7468c6bb4627fc3e5ef1c21dc7b8
QWEN=Qwen/Qwen2.5-0.5B-Instruct
QWEN_REV=7ae557604adf67be50417f59c2c2f167def9a775
LOG_REPO=Kirancrispy/shnu-gpt-beta-logs

say() { printf '\n== %s\n' "$*"; }

say "Installing system packages"
sudo apt-get update -q
sudo apt-get install -y -q python3-venv python3-pip git curl debian-keyring debian-archive-keyring apt-transport-https netfilter-persistent
if ! command -v caddy >/dev/null; then
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' | sudo tee /etc/apt/sources.list.d/caddy-stable.list >/dev/null
  sudo apt-get update -q && sudo apt-get install -y -q caddy
fi

say "Getting the code ($REF)"
id shnu >/dev/null 2>&1 || sudo useradd --system --create-home --home-dir /var/lib/shnu --shell /usr/sbin/nologin shnu
if [ ! -d "$APP/.git" ]; then sudo git clone -q "$REPO_URL" "$APP"; fi
sudo git -C "$APP" fetch -q origin "$REF" && sudo git -C "$APP" checkout -q --detach FETCH_HEAD
sudo chown -R shnu:shnu "$APP"

say "Installing Python packages (CPU only; takes a few minutes)"
sudo -u shnu python3 -m venv "$APP/.venv"
sudo -u shnu "$APP/.venv/bin/pip" install -q --upgrade pip
sudo -u shnu "$APP/.venv/bin/pip" install -q --extra-index-url https://download.pytorch.org/whl/cpu \
  -r "$APP/deploy/beta/requirements.txt" -e "$APP"

say "Secrets"
sudo mkdir -p "$ETC" && sudo chmod 750 "$ETC" && sudo chown root:shnu "$ETC"
if [ ! -f "$ETC/env" ]; then
  read -r -s -p "Paste the Hugging Face token (input hidden), then press Enter: " HFT; echo
  [ -n "$HFT" ] || { echo "No token given; stopping."; exit 1; }
  SECRET=$(python3 -c 'import secrets; print(secrets.token_hex(32))')
  PW=$(python3 -c 'import secrets; print(secrets.token_urlsafe(12))')
  sudo tee "$ETC/env" >/dev/null <<ENV
HF_TOKEN=$HFT
SESSION_SECRET=$SECRET
BETA_USERS=kiran:$PW
LOG_REPO=$LOG_REPO
LOG_DIR=/var/lib/shnu/beta_logs
SHNU_BACKEND_URL=http://127.0.0.1:8000
SHNU_REVISION=$SHNU_REV
COOKIE_SECURE=1
ENV
  sudo chmod 640 "$ETC/env" && sudo chown root:shnu "$ETC/env"
  unset HFT
  echo "Your own login: name kiran, password $PW  (change or add testers with add-tester.sh)"
fi

say "Downloading the pinned SHNU GPT release and the tool-call adapter"
sudo -u shnu env $(sudo cat "$ETC/env" | grep '^HF_TOKEN=' ) "$APP/.venv/bin/python" - <<PY
from huggingface_hub import hf_hub_download, snapshot_download
snapshot_download("$SHNU_REPO", revision="$SHNU_REV")
print(hf_hub_download("$SHNU_REPO", "tool_caller/exp036_lora.pt", revision="$SHNU_REV"))
snapshot_download("$QWEN", revision="$QWEN_REV")
PY
ADAPTER=$(sudo -u shnu env $(sudo cat "$ETC/env" | grep '^HF_TOKEN=') "$APP/.venv/bin/python" -c \
  "from huggingface_hub import hf_hub_download as d; print(d('$SHNU_REPO','tool_caller/exp036_lora.pt',revision='$SHNU_REV'))")

say "Services"
sudo tee /etc/systemd/system/shnu-backend.service >/dev/null <<UNIT
[Unit]
Description=SHNU GPT /chat (shnu serve, localhost only)
After=network-online.target
[Service]
User=shnu
EnvironmentFile=$ETC/env
WorkingDirectory=$APP
ExecStart=$APP/.venv/bin/shnu serve --hf-repo $SHNU_REPO --hf-revision $SHNU_REV --host 127.0.0.1 --port 8000 \
  --label shnu-gpt --tool-model $QWEN --tool-model-revision $QWEN_REV --tool-adapter $ADAPTER \
  --tool-device cpu --tool-label shnu-tool-caller
Restart=always
RestartSec=5
[Install]
WantedBy=multi-user.target
UNIT
sudo tee /etc/systemd/system/shnu-beta.service >/dev/null <<UNIT
[Unit]
Description=SHNU GPT private beta page (localhost only, behind Caddy)
After=shnu-backend.service
[Service]
User=shnu
EnvironmentFile=$ETC/env
WorkingDirectory=$APP/deploy/beta
ExecStart=$APP/.venv/bin/uvicorn server:app --host 127.0.0.1 --port 7860 --proxy-headers
Restart=always
RestartSec=5
[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --now shnu-backend shnu-beta

say "HTTPS"
IP=$(curl -fsS https://ifconfig.me || curl -fsS https://api.ipify.org)
HOST="${DOMAIN:-${IP//./-}.sslip.io}"
sudo tee /etc/caddy/Caddyfile >/dev/null <<CADDY
$HOST {
    encode gzip
    header Strict-Transport-Security "max-age=31536000"
    reverse_proxy 127.0.0.1:7860
}
CADDY
sudo systemctl reload caddy || sudo systemctl restart caddy

say "Opening ports 80 and 443 in the VM firewall"
# Oracle's Ubuntu images end INPUT with a REJECT rule; the new rules must sit above it.
for p in 443 80; do
  if ! sudo iptables -C INPUT -p tcp --dport $p -m state --state NEW -j ACCEPT 2>/dev/null; then
    N=$(sudo iptables -L INPUT --line-numbers -n | awk '$2=="REJECT"{print $1; exit}')
    if [ -n "$N" ]; then sudo iptables -I INPUT "$N" -p tcp --dport $p -m state --state NEW -j ACCEPT
    else sudo iptables -A INPUT -p tcp --dport $p -m state --state NEW -j ACCEPT; fi
  fi
done
sudo netfilter-persistent save >/dev/null

say "Done"
echo "Page: https://$HOST  (the models take a few minutes to load the first time)"
echo "Also open ports 80 and 443 in the Oracle console: VCN > Security List > Add Ingress Rules, source 0.0.0.0/0."
echo "Check it with: bash $APP/deploy/beta/oracle/check.sh"
