#!/usr/bin/env bash
# Remove a tester's login (their open sessions stop working at once):   bash remove-tester.sh asha
set -euo pipefail
NAME="${1:?usage: remove-tester.sh NAME}"
ENV=/etc/shnu-beta/env
CUR=$(sudo grep '^BETA_USERS=' "$ENV" | cut -d= -f2-)
NEW=$(python3 -c 'import sys; c,n=sys.argv[1:]; print(";".join(p for p in c.split(";") if p and p.split(":",1)[0]!=n))' "$CUR" "$NAME")
sudo sed -i "s|^BETA_USERS=.*|BETA_USERS=$NEW|" "$ENV"
sudo systemctl restart shnu-beta
echo "Removed $NAME"
