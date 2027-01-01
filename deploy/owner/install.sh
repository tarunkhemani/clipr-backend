#!/usr/bin/env bash
# The one script for a new server, a release, a rebuild and going back.
#   sudo bash install.sh <backend commit> <frontend commit>            build, back up, switch, check, clean up
#   sudo bash install.sh <backend commit> <frontend commit> --build    only build. The site keeps running
#   sudo bash install.sh --check                                       show the running release and whether it is idle
#   sudo bash install.sh --back                                        return to the previous release
# With FREECLIP_KEEP_OLD_RELEASES=true a release does not remove older releases.
# Settings of this server that differ from the defaults belong in /etc/freeclip/release.env. See README.md.
set -euo pipefail
umask 022
root=/opt/freeclip
state=$root/release.env
settings=/etc/freeclip
data=/var/lib/freeclip
release_dir=$(cd "$(dirname "$0")" && pwd)
mode=switch backend_rev= frontend_rev=
case ${1:-} in
    --check|--back) mode=${1#--} ;;
    *)
        backend_rev=${1:?backend commit required} frontend_rev=${2:?frontend commit required}
        [[ $backend_rev =~ ^[[:xdigit:]]{40}$ && $frontend_rev =~ ^[[:xdigit:]]{40}$ ]]
        [[ ${3:-} == '' || ${3:-} == --build ]]
        [[ ${3:-} == --build ]] && mode=build ;;
esac
exec 9>/run/lock/freeclip-deploy.lock
flock -w 900 9

# What runs now. The containers know best, also after a release by hand.
running_backend=$(docker inspect -f '{{.Config.Image}}' freeclip-api-1 2>/dev/null | sed -n 's/^freeclip-owner://p' || true)
running_frontend=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/srv/site"}}{{.Source}}{{end}}{{end}}' \
    freeclip-gateway-1 2>/dev/null | sed 's:.*/::' || true)
PREVIOUS_BACKEND= PREVIOUS_FRONTEND=
[[ ! -s $state ]] || . "$state"
echo "Running now: backend ${running_backend:-none}, frontend ${running_frontend:-none}"
echo "To go back:  backend ${PREVIOUS_BACKEND:-none}, frontend ${PREVIOUS_FRONTEND:-none}"

# Keep what this server uses today, unless release.env already says something else.
install -d -m 0755 "$settings"
if [[ ! -e $settings/release.env ]]; then
    sending=false
    if [[ -n $running_backend ]] && docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' freeclip-api-1 |
        grep -qx 'CLIPR_PUBLISHER_SEND_ENABLED=true'; then sending=true; fi
    (umask 077; echo "FREECLIP_PUBLISHER_SEND_ENABLED=$sending" > "$settings/release.env")
fi
set -a; . "$settings/release.env"; set +a
export FREECLIP_YOUTUBE_COOKIE_FILE=
[[ ! -s $data/youtube/session.txt ]] || export FREECLIP_YOUTUBE_COOKIE_FILE=/run/freeclip-youtube/session.txt
# The Instagram publisher runs only where its connection has been set up.
services=(api worker)
[[ ! -s $settings/publisher.env ]] || services+=(publisher-live)

# Releases made by hand before this script have another folder name.
# "return 0", because a bare return inside the error handler below would pass on the error itself.
folder() { local path; for path in "$root/deploy/$1" "$root/deploy/pub16-$1"; do [[ ! -s $path/compose.yml ]] || { echo "$path"; return 0; }; done; return 1; }
compose() {
    local backend=$1 frontend=$2; shift 2
    BACKEND_REV=$backend SITE_DIR=$root/sites/$frontend docker compose --project-name freeclip --profile publishing \
        -f "$(folder "$backend")/compose.yml" "$@"
}
idle() { [[ ! -e $data/media/clipr.sqlite3 ]] || python3 -B "$release_dir/release_state.py" "$@"; }
image() { docker inspect -f '{{.Config.Image}}' "freeclip-$1-1" 2>/dev/null || true; }

start() {
    local backend=$1 frontend=$2 n service
    compose "$backend" "$frontend" up -d --no-deps "${services[@]}" || return 1
    for ((n = 0; n < ${FREECLIP_START_TRIES:-60}; n++)); do
        if curl -fsS --max-time 5 http://127.0.0.1:8000/health 2>/dev/null |
            python3 -c 'import json,sys; h=json.load(sys.stdin); sys.exit(not (h["status"]=="ok" and h["capabilities"]["worker"]["running"]))' 2>/dev/null &&
            { [[ ${services[*]} != *publisher-live* ]] || docker exec freeclip-publisher-live-1 python -B publisher_live.py --health; }; then
            for service in "${services[@]}"; do [[ $(image "$service") == "freeclip-owner:$backend" ]] || return 1; done
            compose "$backend" "$frontend" up -d --no-deps --force-recreate gateway || return 1
            return 0
        fi
        sleep 2
    done
    return 1
}
settings_files=(workspace.env gateway/Caddyfile)
keep_settings() { local f; for f in "${settings_files[@]}"; do [[ ! -e $settings/$f ]] || cp -p "$settings/$f" "$settings/$f.previous"; done; }
swap_settings() {
    local f
    for f in "${settings_files[@]}"; do
        [[ -e $settings/$f.previous ]] || continue
        mv "$settings/$f" "$settings/$f.swap"; mv "$settings/$f.previous" "$settings/$f"; mv "$settings/$f.swap" "$settings/$f.previous"
    done
}
remember() {
    printf 'BACKEND=%s\nFRONTEND=%s\nPREVIOUS_BACKEND=%s\nPREVIOUS_FRONTEND=%s\n' "$@" > "$state.new"
    mv "$state.new" "$state"
}

if [[ $mode == check ]]; then
    df -h "$root" | tail -1
    idle check
    exit 0
fi
if [[ $mode == back ]]; then
    [[ -n $PREVIOUS_BACKEND && -n $PREVIOUS_FRONTEND ]] && folder "$PREVIOUS_BACKEND" >/dev/null ||
        { echo 'There is no previous release on this server.' >&2; exit 1; }
    idle check
    # The version of 29 December 2026 knows neither chosen languages nor clips posted by hand, the next ones no parts of videos,
    # those of 1 January 2027 no queued links to streams, to parts or with captions by Clipr, and the last of that day no hashtags.
    previous_has() { docker run --rm --entrypoint test "freeclip-owner:$PREVIOUS_BACKEND" -f "$1" 2>/dev/null; }
    known=()
    ! previous_has tools/ready_older_version.py || known+=(languages)
    ! previous_has app/media/video_parts.py || known+=(parts)
    ! previous_has app/domain/written_captions.py || known+=(anywhere)
    ! previous_has app/domain/hashtags.py || known+=(hashtags)
    if ((${#known[@]} < 4)); then
        docker exec freeclip-api-1 python -B -m tools.ready_older_version ${known[@]+"${known[@]}"} || {
            [[ $? != 3 ]] || exit 1
            echo 'WARNING: the saved projects could not be prepared. One with a chosen language or a part of a video may not open, and a queued link to a stream or with hashtags can stop the posting queue.' >&2
        }
    fi
    swap_settings
    start "$PREVIOUS_BACKEND" "$PREVIOUS_FRONTEND" || { echo 'The previous release did not start either.' >&2; exit 1; }
    remember "$PREVIOUS_BACKEND" "$PREVIOUS_FRONTEND" "$running_backend" "$running_frontend"
    echo "Back on backend $PREVIOUS_BACKEND, frontend $PREVIOUS_FRONTEND"
    exit 0
fi

cloud-init status --wait >/dev/null || test -f "$root/host-ready"
test -f "$root/host-ready"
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
        git -C "$path" fetch --quiet --depth=1 --no-tags origin "$revision"
    fi
    git -C "$path" checkout --quiet --detach "$revision"
    test "$(git -C "$path" rev-parse HEAD)" = "$revision"
    # Restore Git's public source modes when a prior bootstrap used a restrictive umask.
    git -C "$path" archive --format=tar "$revision" | tar -x -C "$path"
}
backend=$root/sources/backend-$backend_rev
frontend=$root/sources/frontend-$frontend_rev
site=$root/sites/$frontend_rev
install -d "$root/sources" "$root/sites" "$root/deploy"
echo 'Fetching the pinned sources'
checkout backend "$backend_rev" "$backend"
checkout frontend "$frontend_rev" "$frontend"
# From here on the files of the release itself count, not those of the folder this script was started from.
install -d "$root/deploy/$backend_rev"
git -C "$backend" archive "$backend_rev" deploy/owner | tar -x --strip-components=2 -C "$root/deploy/$backend_rev"
release_dir=$root/deploy/$backend_rev
echo 'Building Clipr. This also brings the current system and FFmpeg fixes'
docker build --quiet --pull -t "freeclip-runtime:$backend_rev" "$backend"
docker build --quiet --build-arg "APP_IMAGE=freeclip-runtime:$backend_rev" -t "freeclip-owner:$backend_rev" "$release_dir"
if [[ ! -s $site/index.html ]]; then
    echo 'Building the pages'
    staging=$root/sites/stage-$frontend_rev
    install -d -m 0755 "$staging"
    docker run --rm -v "$frontend:/src" -v "$staging:/build" -w /src \
        -e VITE_API_BASE_URL=/api -e VITE_PROJECT_API_BASE_URL=/api/v1 node:22-bookworm-slim \
        sh -ec 'npm ci --no-audit --no-fund && npm run build -- --outDir /build --emptyOutDir'
    test -s "$staging/index.html"
    chmod 0755 "$staging"
    mv -T "$staging" "$site"
fi
[[ $mode == switch ]] || { echo "Built backend $backend_rev and frontend $frontend_rev"; exit 0; }

bash "$release_dir/keep_assets.sh" "$root/sites" "$frontend_rev"
echo 'Preparing settings and folders'
install -d -m 0750 -o 10001 -g 10001 "$data/media"
install -d -m 0700 -o 10001 -g 10001 "$data/worker-codex"
install -d -m 0750 -o root -g 10001 "$data/youtube"
install -d "$data/caddy-data" "$data/caddy-config"
idle check
[[ $running_backend == "$backend_rev" ]] || keep_settings
python3 -B "$release_dir/configure.py"
undo() {
    trap - ERR
    echo 'The new release did not start properly.' >&2
    if [[ -n $running_backend && $running_backend != "$backend_rev" ]] && folder "$running_backend" >/dev/null; then
        docker logs --tail 30 freeclip-api-1 >&2 || true
        docker logs --tail 30 freeclip-worker-1 >&2 || true
        swap_settings
        start "$running_backend" "$running_frontend" && echo "Clipr runs again on backend $running_backend" >&2
    fi
    exit 1
}
trap undo ERR
compose "$backend_rev" "$frontend_rev" config --quiet
compose "$backend_rev" "$frontend_rev" run --rm --no-deps gateway caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile
if [[ -e $data/media/clipr.sqlite3 ]]; then
    install -d -m 0700 "$data/releases"
    before=$data/releases/before-$backend_rev.sqlite3
    rm -f "$before"
    idle backup "$before"
fi
compose "$backend_rev" "$frontend_rev" run --rm --no-deps api python -B -c \
    'from app.core.settings import get_settings, initialize_storage; from app.storage.database import Database; s=get_settings(); initialize_storage(s); db=Database(s.data_dir); db.upgrade(); db.close()'
start "$backend_rev" "$frontend_rev"
[[ -z ${before:-} ]] || idle compare "$before"
trap - ERR
if [[ $running_backend == "$backend_rev" && $running_frontend == "$frontend_rev" ]]; then
    remember "$backend_rev" "$frontend_rev" "$PREVIOUS_BACKEND" "$PREVIOUS_FRONTEND"
else
    remember "$backend_rev" "$frontend_rev" "$running_backend" "$running_frontend"
    PREVIOUS_BACKEND=$running_backend PREVIOUS_FRONTEND=$running_frontend
fi
echo "Clipr runs on backend $backend_rev, frontend $frontend_rev"

# Nothing below can harm the running release, so a failure is only reported.
extras() {
    install -d "$root/tools"
    install -m 0755 "$release_dir"/{backup.py,watch.py,publishing-credentials.py} "$root/tools/"
    install -m 0644 "$release_dir"/freeclip-{backup,watch}.{service,timer} /etc/systemd/system/
    command -v fail2ban-client >/dev/null || DEBIAN_FRONTEND=noninteractive apt-get install -y fail2ban >/dev/null
    touch "$data/caddy-data/refused.log"
    install -m 0644 "$release_dir/fail2ban/freeclip.filter" /etc/fail2ban/filter.d/freeclip.conf
    install -m 0644 "$release_dir/fail2ban/freeclip.jail" /etc/fail2ban/jail.d/freeclip.conf
    systemctl daemon-reload
    systemctl enable --now fail2ban
    systemctl reload fail2ban
    if [[ -s $settings/safety.env && -s $settings/backup-certificate.pem ]]; then
        systemctl enable --now freeclip-backup.timer freeclip-watch.timer
    else
        echo 'Backups and alerts are off. README.md, "Backups and alerts", says how to switch them on.'
    fi
}
set +e
(set -e; extras)
[[ $? == 0 ]] || echo 'WARNING: backups, alerts or the limit on password attempts could not be set up.' >&2
set -e
# Backups of the last five releases, one database each.
ls -t "$data"/releases/before-*.sqlite3 2>/dev/null | tail -n +6 | xargs -r rm -f --
keep=("$backend_rev" "$frontend_rev")
[[ -z $PREVIOUS_BACKEND || -z $PREVIOUS_FRONTEND ]] || keep+=("$PREVIOUS_BACKEND" "$PREVIOUS_FRONTEND")
[[ ${FREECLIP_KEEP_OLD_RELEASES:-} == true ]] || bash "$release_dir/clean_releases.sh" "${keep[@]}" || echo 'WARNING: old releases could not be removed.' >&2
docker exec freeclip-worker-1 python -B -m tools.ask_model || echo 'WARNING: ChatGPT did not answer a test question. See above.' >&2
