# Deploying Michigan Rent Predictor on Your VPS (45.55.239.62)

These steps run the Flask + CatBoost API behind an automatic-HTTPS reverse proxy with no cold starts.

## 1. Check RAM & Add Swap (if on a 1 GB droplet)

```bash
free -h
```

If you have 1 GB RAM and no swap yet, add a 2 GB swapfile so `catboost` + `pandas` have plenty of headroom alongside Detroit Murals:

```bash
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

## 2. Point a Domain / Subdomain at `45.55.239.62`

Create an **A record** in your DNS provider (for example `rent.yourdomain.com` -> `45.55.239.62`). HTTPS is required so your personal site can call `/api/predict` without mixed-content browser blocks.

## 3. Clone & Start the Container

```bash
git clone https://github.com/10brink/rent.git
cd rent
docker compose up -d --build
```

Verify the container is healthy locally on the VPS:

```bash
curl -s http://127.0.0.1:5001/health
```

## 4. Enable Automatic HTTPS with Caddy

Install Caddy on the VPS, copy `Caddyfile.example` into `/etc/caddy/Caddyfile` with your real subdomain, and reload:

```bash
sudo cp Caddyfile.example /etc/caddy/Caddyfile
# Edit rent.yourdomain.com in /etc/caddy/Caddyfile
sudo systemctl reload caddy
```

(If you use Nginx + Certbot instead, proxy `https://rent.yourdomain.com` to `http://127.0.0.1:5001`.)

## 5. Verify Public HTTPS Endpoints

```bash
curl -s https://rent.yourdomain.com/health
curl -s https://rent.yourdomain.com/api/cities
```

## 6. Connect Your Personal Website

In `molecular-moon/.env`, set:

```env
PUBLIC_RENT_URL=https://rent.yourdomain.com
```

Then rebuild the Astro site (`npm run build`). If you host the Astro site on a custom domain instead of `https://10brink.github.io`, add it to `ALLOWED_ORIGINS` in `docker-compose.yml` and run `docker compose up -d`.
