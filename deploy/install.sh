#!/bin/bash
# Set up (or update) the Garmin site on an Ubuntu server. Safe to run again.
#
#   Fresh server:    sudo bash install.sh            (clones the repo to $APP)
#   Existing server: sudo /opt/garmin/garmin_agent/deploy/install.sh
#                    (needed after changes to deploy/systemd/ or deploy/duckdns/)
#
# Runs the stack as the user who called sudo (DEPLOY_USER=... to override), who is
# added to the docker group. Secrets are never in git and are set up by hand; the
# script tells you what is missing: .env (see .env.example) with GARMIN_DOMAIN,
# the DuckDNS token, and the router forwarding ports 80 and 443 to this server.
set -euo pipefail

REPO=https://github.com/adamzelina1/garmin-agent-web.git
APP=/opt/garmin/garmin_agent
DEPLOY_USER=${DEPLOY_USER:-${SUDO_USER:-}}
PROD_COMPOSE="docker-compose.yml:deploy/docker-compose.prod.yml"

[ "$(id -u)" -eq 0 ] || { echo "Run with sudo." >&2; exit 1; }
[ -n "$DEPLOY_USER" ] && [ "$DEPLOY_USER" != root ] || { echo "Run via sudo from your normal user, or set DEPLOY_USER." >&2; exit 1; }
as_user() { sudo -u "$DEPLOY_USER" -H "$@"; }
step() { echo; echo "== $*"; }

step "packages"
DEBIAN_FRONTEND=noninteractive apt-get install -y -q git curl ufw docker.io docker-compose-v2 > /dev/null
systemctl enable --now docker > /dev/null 2>&1
usermod -aG docker "$DEPLOY_USER"
echo "$(docker --version | cut -d, -f1), deploy user $DEPLOY_USER"

step "checkout $APP"
if [ ! -d "$APP/.git" ]; then
    install -d -o "$DEPLOY_USER" -g "$DEPLOY_USER" "$(dirname "$APP")"
    as_user git clone -q "$REPO" "$APP"
fi
as_user git -C "$APP" config core.autocrlf false
echo "at $(as_user git -C "$APP" log --oneline -1)"

step ".env"
ENV_FILE="$APP/.env"
missing=()
if [ ! -f "$ENV_FILE" ]; then
    missing+=("$ENV_FILE: copy .env.example and fill in the secrets (or bring the old server's .env)")
else
    chmod 600 "$ENV_FILE"
    grep -q '^COMPOSE_FILE=' "$ENV_FILE" || printf '\n# Production stack (deploy/docker-compose.prod.yml)\nCOMPOSE_FILE=%s\n' "$PROD_COMPOSE" >> "$ENV_FILE"
    grep -q '^GARMIN_DOMAIN=.' "$ENV_FILE" || missing+=("GARMIN_DOMAIN=<public hostname> in $ENV_FILE")
    grep -q '^GARMIN_ALLOW_SIGNUP=0' "$ENV_FILE" || echo "note: sign-up is open (set GARMIN_ALLOW_SIGNUP=0 once everyone has an account)"
fi
echo "ok"

step "commands and timers"
install -m 755 "$APP/deploy/duckdns/duckdns-update" /usr/local/bin/duckdns-update
ln -sfn "$APP/deploy/garmin-deploy.sh" /usr/local/bin/garmin-deploy
for unit in garmin-deploy.timer duckdns.service duckdns.timer; do
    install -m 644 "$APP/deploy/systemd/$unit" /etc/systemd/system/
done
sed -e "s|@DEPLOY_USER@|$DEPLOY_USER|" -e "s|@APP@|$APP|" "$APP/deploy/systemd/garmin-deploy.service" \
    > /etc/systemd/system/garmin-deploy.service
systemctl daemon-reload
systemctl enable --now garmin-deploy.timer duckdns.timer > /dev/null 2>&1

install -d -m 700 /etc/duckdns
if [ ! -s /etc/duckdns/domain ] && [ -f "$ENV_FILE" ]; then
    domain=$(sed -n 's/^GARMIN_DOMAIN=\(.*\)\.duckdns\.org$/\1/p' "$ENV_FILE")
    [ -n "$domain" ] && echo "$domain" > /etc/duckdns/domain
fi
[ -s /etc/duckdns/token ] || missing+=("DuckDNS token: ssh -t <server> \"read -rsp 'Token: ' T && echo \\\$T | sudo tee /etc/duckdns/token >/dev/null && sudo chmod 600 /etc/duckdns/token\"")
echo "garmin-deploy (every 5 min), duckdns-update (every 5 min)"

step "firewall"
ufw allow OpenSSH > /dev/null
ufw allow 80/tcp comment 'garmin https' > /dev/null
ufw allow 443 comment 'garmin https' > /dev/null
ufw allow 8000/tcp comment 'garmin_web (LAN)' > /dev/null
ufw status | grep -q 'Status: active' || ufw --force enable > /dev/null
echo "ssh, 80, 443, 8000 open"

step "start the stack"
if [ -f "$ENV_FILE" ] && grep -q '^GARMIN_DOMAIN=.' "$ENV_FILE"; then
    (cd "$APP" && as_user docker compose up -d --build 2>&1 | tail -3)
    docker ps --format '{{.Names}}  {{.Status}}' | grep garmin- || true
else
    echo "skipped until .env is complete"
fi

step "still to set up by hand"
if [ ${#missing[@]} -eq 0 ]; then echo "nothing in software, all set"; else printf -- '- %s\n' "${missing[@]}"; fi
echo "- router: forward TCP 80 and 443 to this server (port 8000 stays LAN-only)"
exit 0
