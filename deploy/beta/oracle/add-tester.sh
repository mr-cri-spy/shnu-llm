#!/usr/bin/env bash
# Add or reset a tester login and print their password once:   bash add-tester.sh asha
set -euo pipefail
NAME="${1:?usage: add-tester.sh NAME}"
[[ "$NAME" =~ ^[A-Za-z0-9._-]{2,32}$ ]] || { echo "Use 2-32 letters, digits, dot, dash or underscore."; exit 1; }
ENV=/etc/shnu-beta/env
PW=$(python3 -c 'import secrets; print(secrets.token_urlsafe(12))')
CUR=$(sudo grep '^BETA_USERS=' "$ENV" | cut -d= -f2-)
NEW=$(python3 - "$CUR" "$NAME" "$PW" <<'PY'
import sys
cur, name, pw = sys.argv[1:]
pairs = [p for p in cur.split(";") if p and p.split(":", 1)[0] != name]
print(";".join(pairs + [f"{name}:{pw}"]))
PY
)
sudo sed -i "s|^BETA_USERS=.*|BETA_USERS=$NEW|" "$ENV"
sudo systemctl restart shnu-beta
echo "Login for $NAME: password $PW"
