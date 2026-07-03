# AeroMind — Deployment Guide

## What Docker is actually doing here

Your code runs inside a **container** — an isolated box that has Python, all dependencies, and your code pre-installed. The box behaves identically whether it's on your laptop, a $5/mo VPS, or a $2.50/hr H100 GPU server. That's the whole magic.

Two containers run together:
```
┌─────────────────────┐     HTTP      ┌──────────────────────┐
│   aeromind-app      │ ────────────► │   aeromind-ollama    │
│   Python + API      │  :11434       │   Model server        │
│   port 8000         │               │   (Qwen2.5 1.5B)     │
└─────────────────────┘               └──────────────────────┘
         │                                      │
         ▼                                      ▼
  aeromind-app-data                  aeromind-ollama-weights
  (memory, KG, sessions)             (model weights ~1GB)
```

Both containers are defined in `docker-compose.yml`. The volumes at the bottom are where data lives on disk — they survive restarts.

---

## Local deployment (your machine)

```bash
# 1. Install Docker Desktop (if not already installed)
#    https://docs.docker.com/get-docker/

# 2. Start everything
docker compose up -d

# First run downloads qwen2.5:1.5b (~1GB). Watch progress:
docker compose logs -f ollama-pull

# 3. Check it's running
curl http://localhost:8000/health

# 4. Send a message
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "what is 2+2", "stream": false}'

# 5. View live logs
docker compose logs -f aeromind

# 6. Open the CLI REPL inside the container
docker compose exec aeromind python main.py

# 7. Stop everything (data is preserved in volumes)
docker compose down
```

---

## Cloud VM deployment (the interesting part)

This is where it gets powerful. Any cloud provider works. Example with a cheap GPU VM:

### Option A — RunPod (cheapest GPU, $0.20–0.50/hr for RTX 3090/4090)
1. Go to runpod.io → Deploy → GPU Cloud
2. Pick **RTX 4090** (24GB VRAM) — ~$0.40/hr
3. Select **RunPod PyTorch** as the template (has CUDA already)
4. Set **Container Disk** to 20GB, **Volume Disk** to 20GB
5. SSH in and run:

```bash
# Install Docker (usually pre-installed on RunPod)
curl -fsSL https://get.docker.com | sh

# Clone your repo
git clone https://github.com/your-username/AeroMind.git
cd AeroMind

# Enable GPU passthrough to Ollama — uncomment the deploy section in docker-compose.yml:
# (lines 47-53 in docker-compose.yml)
nano docker-compose.yml

# Change the model to 7B now that you have a real GPU:
# Find "qwen2.5:1.5b" in docker-compose.yml → change to "qwen2.5:7b"

# Start
docker compose up -d

# The API is now live on your pod's IP:8000
```

### Option B — AWS EC2 / GCP / Azure (any VPS)

```bash
# SSH into your server
ssh user@your-server-ip

# Install Docker
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
newgrp docker

# Install nvidia-container-toolkit (if GPU server)
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker

# Clone and start
git clone https://github.com/your-username/AeroMind.git
cd AeroMind
docker compose up -d
```

---

## Switching to a larger model (GPU)

Edit one line in `docker-compose.yml`:

```yaml
# CPU (current default):
entrypoint: ["ollama", "pull", "qwen2.5:1.5b"]

# RTX 4090 (24GB VRAM) — noticeably smarter:
entrypoint: ["ollama", "pull", "qwen2.5:7b"]

# H100 (80GB VRAM) — near GPT-4 quality:
entrypoint: ["ollama", "pull", "qwen2.5:72b"]
```

Then uncomment the GPU section in the `ollama` service and update `config/settings.py`:
```python
MODEL_FAST = "qwen2.5:7b"   # match what you pulled
MODEL_DEEP = "qwen2.5:7b"
```

Rebuild: `docker compose up -d --build`

---

## Useful commands

```bash
# See what's running
docker compose ps

# Live logs from AeroMind
docker compose logs -f aeromind

# Live logs from Ollama
docker compose logs -f ollama

# Check memory/CPU usage
docker stats

# Run the monitor dashboard inside the container
docker compose exec aeromind python monitor.py --watch

# Run benchmarks
docker compose exec aeromind python benchmarks/benchmark.py --cost

# Trigger memory consolidation
curl -X POST http://localhost:8000/memory/sleep

# View the world model
curl http://localhost:8000/world/model

# Wipe all data and start fresh (keeps model weights)
docker compose down
docker volume rm aeromind-app-data aeromind-app-logs
docker compose up -d

# Wipe everything including model weights (re-downloads on next start)
docker compose down -v
```

---

## What happens to your data

| Data | Where | Survives restart | Survives `down` | Survives `down -v` |
|---|---|---|---|---|
| Model weights | `aeromind-ollama-weights` volume | ✓ | ✓ | ✗ |
| Vector memory | `aeromind-app-data` volume | ✓ | ✓ | ✗ |
| Knowledge graph | `aeromind-app-data` volume | ✓ | ✓ | ✗ |
| Session history | `aeromind-app-data` volume | ✓ | ✓ | ✗ |
| Code changes | Image (rebuilt with `--build`) | ✓ | ✓ | ✓ |

Rule: `docker compose down` is safe — it stops containers but keeps volumes. `docker compose down -v` wipes everything.

---

## Exposing the API publicly (optional)

By default the API only listens on `localhost`. To expose it:

```bash
# Simple: just open the port in your cloud provider's firewall/security group
# Then access via http://your-server-ip:8000

# Proper: put nginx in front (handles HTTPS, rate limiting, auth)
# Add to docker-compose.yml:
#
#   nginx:
#     image: nginx:alpine
#     ports:
#       - "80:80"
#       - "443:443"
#     volumes:
#       - ./nginx.conf:/etc/nginx/nginx.conf
#     depends_on:
#       - aeromind
```

For personal use the raw port is fine. Don't expose it publicly without adding authentication.
