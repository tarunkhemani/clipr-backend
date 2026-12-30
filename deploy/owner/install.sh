#!/usr/bin/env bash
set -euo pipefail
umask 022
backend_rev=${1:?backend commit required}
frontend_rev=${2:?frontend commit required}
[[ $backend_rev =~ ^[[:xdigit:]]{40}$ && $frontend_rev =~ ^[[:xdigit:]]{40}$ ]]
release_dir=$(cd "$(dirname "$0")" && pwd)
exec 9>/run/lock/freeclip-deploy.lock
flock -w 900 9
cloud-init status --wait >/dev/null || test -f /opt/freeclip/host-ready
test -f /opt/freeclip/host-ready
if ! docker compose version >/dev/null 2>&1; then
    DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 install -y docker-compose-v2
fi
checkout() {
    local component=$1 revision=$2 path=$3
    if [[ ! -d $path/.git ]]; then
        git init --quiet "$path"
        git -C "$path" remote add origin "https://github.com/tarunkhemani/clipr-$component.git"
    fi
    if ! git -C "$path" cat-file -e "$revision^{commit}" 2>/dev/null; then
        git -C "$path" fetch --depth=1 --no-tags origin "$revision"
    fi
    git -C "$path" checkout --quiet --detach "$revision"
    test "$(git -C "$path" rev-parse HEAD)" = "$revision"
    # Restore Git's public source modes when a prior bootstrap used a restrictive umask.
    git -C "$path" archive --format=tar "$revision" | tar -x -C "$path"
}
backend=/opt/freeclip/sources/backend-$backend_rev
frontend=/opt/freeclip/sources/frontend-$frontend_rev
install -d /opt/freeclip/sources
echo 'Fetching the pinned application sources'
checkout backend "$backend_rev" "$backend"
checkout frontend "$frontend_rev" "$frontend"
echo 'Building the workspace API and Codex worker'
docker build -t "freeclip-runtime:$backend_rev" "$backend"
docker build --build-arg "APP_IMAGE=freeclip-runtime:$backend_rev" -t "freeclip-owner:$backend_rev" "$release_dir"
echo 'Building the React workspace'
site=/opt/freeclip/sites/$frontend_rev
if [[ ! -s $site/index.html ]]; then
    staging=/opt/freeclip/sites/stage-$frontend_rev
    install -d -m 0755 "$staging"
    docker run --rm -v "$frontend:/src" -v "$staging:/build" -w /src \
        -e VITE_API_BASE_URL=/api -e VITE_PROJECT_API_BASE_URL=/api/v1 node:22-bookworm-slim \
        sh -ec 'npm ci --no-audit --no-fund && npm run build -- --outDir /build --emptyOutDir'
    test -s "$staging/index.html"
    mv -T "$staging" "$site"
fi
bash "$release_dir/keep_assets.sh" /opt/freeclip/sites "$frontend_rev"
echo 'Configuring owner access and persistent media'
install -d -m 0750 -o 10001 -g 10001 /var/lib/freeclip/media
install -d -m 0700 -o 10001 -g 10001 /var/lib/freeclip/worker-codex
install -d -m 0750 -o root -g 10001 /var/lib/freeclip/youtube
export FREECLIP_YOUTUBE_COOKIE_FILE=
if [[ -s /var/lib/freeclip/youtube/session.txt ]]; then
    export FREECLIP_YOUTUBE_COOKIE_FILE=/run/freeclip-youtube/session.txt
fi
install -d /var/lib/freeclip/caddy-data /var/lib/freeclip/caddy-config
python3 "$release_dir/configure.py"
export BACKEND_REV=$backend_rev SITE_DIR=$site
compose=(docker compose --project-name freeclip -f "$release_dir/compose.yml")
"${compose[@]}" config --quiet
"${compose[@]}" run --rm --no-deps gateway caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile
"${compose[@]}" run --rm --no-deps api python -B -c \
    'from app.core.settings import get_settings, initialize_storage; from app.storage.database import Database; s=get_settings(); initialize_storage(s); db=Database(s.data_dir); db.upgrade(); db.close()'
"${compose[@]}" up -d api worker
"${compose[@]}" up -d --force-recreate gateway
echo 'Owner workspace containers started'
