#!/usr/bin/env bash
# Remove old releases: their images, sources and pages. Never touches volumes, videos, settings or backups.
#   clean_releases.sh <backend to keep> <frontend to keep> [<previous backend> <previous frontend>]
set -euo pipefail
(( $# == 2 || $# == 4 ))
for revision in "$@"; do [[ $revision =~ ^[[:xdigit:]]{40}$ ]]; done
root=/opt/freeclip
backends=("$1" "${3:-$1}")
frontends=("$2" "${4:-$2}")
free() { df --output=avail -B1M "$root" | tail -1; }
before=$(free)
keep() { local name=$1 revision; shift; for revision in "$@"; do [[ $name == *"$revision"* ]] && return 0; done; return 1; }
shopt -s nullglob
for path in "$root"/sources/backend-* "$root"/deploy/*; do
    name=${path##*/}
    [[ $name =~ [[:xdigit:]]{40}$ ]] || continue
    keep "$name" "${backends[@]}" || { echo "Removing $path"; rm -rf -- "$path"; }
done
for path in "$root"/sources/frontend-* "$root"/sites/*; do
    name=${path##*/}
    [[ $name =~ [[:xdigit:]]{40}(\.files)?$ ]] || continue
    keep "$name" "${frontends[@]}" || { echo "Removing $path"; rm -rf -- "$path"; }
done
docker image ls --format '{{.Repository}}:{{.Tag}}' | while IFS= read -r image; do
    [[ $image =~ ^freeclip-(owner|runtime):[[:xdigit:]]{40}$ ]] || continue
    # Docker refuses to remove an image that a container still uses.
    keep "$image" "${backends[@]}" || { echo "Removing image $image"; docker image rm "$image" >/dev/null || true; }
done
docker image prune --force >/dev/null
docker builder prune --force --keep-storage 4GB >/dev/null
echo "Free space: $before MB before, $(free) MB now"
