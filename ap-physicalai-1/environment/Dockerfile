# Dockerfile — GPU-образ с CUDA, PyTorch, MuJoCo Playground
FROM nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# ── Core packages ──────────────────────────────────────────────
RUN apt-get update && apt-get install -y \
    # Virtual framebuffer + X11
    xvfb \
    x11vnc \
    x11-xserver-utils \
    # Window manager (lightweight)
    fluxbox \
    # noVNC (browser-based VNC client)
    novnc \
    python3-websockify \
    # Python + libs
    python3 \
    python3-pip \
    # MuJoCo / OpenGL dependencies
    libgl1-mesa-glx \
    libgl1-mesa-dev \
    libglu1-mesa \
    libglu1-mesa-dev \
    libosmesa6-dev \
    libglew-dev \
    libglfw3 \
    libglfw3-dev \
    libegl1-mesa-dev \
    # Utilities
    wget \
    curl \
    net-tools \
    supervisor \
    git \
    && rm -rf /var/lib/apt/lists/*

# ── Обновляем pip и ставим обёртку для докачки тяжёлых .whl ───
RUN pip3 install --no-cache-dir --upgrade pip && \
    printf '%s\n' \
      '#!/usr/bin/env python3' \
      'import hashlib, json, os, subprocess, sys, time, urllib.parse' \
      'cache = "/tmp/whl_cache"' \
      'os.makedirs(cache, exist_ok=True)' \
      'args = sys.argv[1:]' \
      'rep = "/tmp/pip_rep.json"' \
      'subprocess.check_call(["pip3", "install", "--dry-run", "--report", rep] + args)' \
      'with open(rep) as f:' \
      '    items = json.load(f).get("install", [])' \
      'def sha256(p):' \
      '    h = hashlib.sha256()' \
      '    with open(p, "rb") as f:' \
      '        for b in iter(lambda: f.read(1048576), b""): h.update(b)' \
      '    return h.hexdigest()' \
      'def dl(url, dst, exp):' \
      '    for i in range(1, 25):' \
      '        if os.path.exists(dst) and exp and sha256(dst) == exp: return' \
      '        print(f">>> [{i}] {os.path.basename(dst)}", flush=True)' \
      '        r = subprocess.run(["curl", "-fSL", "-C", "-", "--max-time", "200", "-o", dst, url])' \
      '        if r.returncode in (22, 33) and os.path.exists(dst):' \
      '            os.remove(dst)' \
      '            r = subprocess.run(["curl", "-fSL", "--max-time", "200", "-o", dst, url])' \
      '        if r.returncode == 0 and (not exp or sha256(dst) == exp): return' \
      '        time.sleep(2)' \
      '    raise RuntimeError(f"Failed: {url}")' \
      'whls, all_whl = [], True' \
      'for item in items:' \
      '    di = item.get("download_info", {})' \
      '    url = di.get("url", "")' \
      '    if not url.startswith("http"):' \
      '        if not url.startswith("file://"): all_whl = False' \
      '        continue' \
      '    name = urllib.parse.unquote(url.split("?")[0].split("/")[-1])' \
      '    if not name.endswith(".whl"):' \
      '        all_whl = False' \
      '        continue' \
      '    dst = os.path.join(cache, name)' \
      '    exp = di.get("archive_info", {}).get("hashes", {}).get("sha256")' \
      '    dl(url, dst, exp)' \
      '    whls.append(dst)' \
      'os.remove(rep)' \
      'if all_whl:' \
      '    subprocess.check_call(["pip3", "install", "--no-cache-dir", "--no-index", "--find-links", cache] + args)' \
      'else:' \
      '    if whls: subprocess.check_call(["pip3", "install", "--no-cache-dir", "--no-deps"] + whls)' \
      '    subprocess.check_call(["pip3", "install", "--no-cache-dir"] + args)' \
    > /usr/local/bin/pip-resumable && chmod +x /usr/local/bin/pip-resumable

# ── PyTorch (CUDA 12) ────────────────────────────────────────
RUN --mount=type=cache,target=/tmp/whl_cache \
    set -e; \
    WHL="/tmp/whl_cache/torch-2.6.0+cu124-cp310-cp310-linux_x86_64.whl"; \
    URL="https://download.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp310-cp310-linux_x86_64.whl"; \
    SHA="7f2ba7f7c0459320a521696f6b5bccc187f59890b23c9dfb6c49b0b87c6bfc97"; \
    for i in $(seq 1 15); do \
        if [ "$(sha256sum "$WHL" 2>/dev/null | awk '{print $1}')" = "$SHA" ]; then break; fi; \
        curl -fSL -C - --max-time 200 -o "$WHL" "$URL" || true; \
    done; \
    echo "$SHA  $WHL" | sha256sum -c -; \
    pip-resumable "$WHL"

# ── MuJoCo Playground + RSL-RL ───────────────────────────────
RUN --mount=type=cache,target=/tmp/whl_cache \
    pip-resumable "playground[learning]==0.1.0"

RUN --mount=type=cache,target=/tmp/whl_cache \
    pip-resumable --upgrade "jax[cuda12]==0.6.2"

# ── Дополнительные зависимости ────────────────────────────────
RUN --mount=type=cache,target=/tmp/whl_cache \
    pip-resumable \
    mujoco==3.5.0 \
    mujoco-mjx==3.5.0 \
    "gymnasium[mujoco]==1.3.0" \
    numpy==2.2.6 \
    "imageio[ffmpeg]==2.37.3" \
    pytest==9.1.1 \
    tensorboard==2.21.0

# Фикс для supervisord (в setuptools >= 82 удалён pkg_resources)
RUN pip3 install --no-cache-dir "setuptools<81"

# ── Environment variables ──────────────────────────────────────
ENV DISPLAY=:99
ENV MUJOCO_GL=glx
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=all

# ── Supervisor config (manages all processes) ──────────────────
COPY environment/supervisord.conf /etc/supervisor/conf.d/supervisord.conf

WORKDIR /workspace

EXPOSE 5900 6080

ENTRYPOINT []
CMD ["/usr/bin/supervisord", "-c", "/etc/supervisor/conf.d/supervisord.conf"]