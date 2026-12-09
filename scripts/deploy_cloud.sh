#!/usr/bin/env bash
set -euo pipefail

# One-shot Ubuntu 22.04/24.04 setup script for TeluguAICallAssistant (24x7 Docker + Caddy/Cloudflared)
REPO_URL="https://github.com/chinni299/TeluguAIassistant.git"
BRANCH="AInaidu"
APP_DIR="$HOME/TeluguAICallAssistant"

echo "=== 1. Installing Docker, Git, and Cloudflared ==="
sudo apt-get update -y
sudo apt-get install -y docker.io git curl
sudo systemctl enable --now docker

if ! command -v cloudflared >/dev/null 2>&1; then
  ARCH=$(dpkg --print-architecture)
  curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${ARCH}.deb" -o /tmp/cloudflared.deb
  sudo dpkg -i /tmp/cloudflared.deb
  rm -f /tmp/cloudflared.deb
fi

echo "=== 2. Cloning / Updating Repository ($BRANCH) ==="
if [ ! -d "$APP_DIR" ]; then
  git clone -b "$BRANCH" "$REPO_URL" "$APP_DIR"
else
  cd "$APP_DIR" && git fetch origin && git checkout "$BRANCH" && git pull origin "$BRANCH"
fi

cd "$APP_DIR"
mkdir -p data/call_audio/input data/call_audio/output data/call_audio/cache logs

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo ""
  echo "ACTION REQUIRED: Edit $APP_DIR/.env with your TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID, then re-run this script."
  exit 1
fi

echo "=== 3. Building and Starting 24x7 Docker Container ==="
sudo docker build -t telugu-ai-call .
sudo docker rm -f telugu-ai 2>/dev/null || true
sudo docker run -d \
  --name telugu-ai \
  --restart unless-stopped \
  -p 8000:8000 \
  --env-file .env \
  -v "$APP_DIR/data:/app/data" \
  telugu-ai-call

echo "=== 4. Verifying Local Health ==="
sleep 4
curl -fsS http://127.0.0.1:8000/api/health || true
echo ""
echo "=== DONE! Container 'telugu-ai' is running 24x7 on port 8000. ==="
echo "To expose HTTPS/WSS permanently, configure Caddy with a domain or run a Cloudflare Named Tunnel."
