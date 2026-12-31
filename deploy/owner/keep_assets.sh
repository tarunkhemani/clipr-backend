#!/usr/bin/env bash
# A tab opened before a release still asks for that release's page files. Copy them into the new site.
#   keep_assets.sh <sites folder> <new site>
# Each site keeps a list of its own files, so only one earlier release is carried along.
set -euo pipefail
cd "$1"
new=$2
own_files() { (cd "$1" && find assets -type f); }
[[ -s $new.files ]] || { own_files "$new" > "$new.files.part"; mv "$new.files.part" "$new.files"; }
previous=
for site in $(ls -dt -- */ 2>/dev/null); do
    site=${site%/}
    [[ $site == "$new" || $site == stage-* || ! -s $site/index.html ]] && continue
    previous=$site
    break
done
[[ -n $previous ]] || exit 0
if [[ -s $previous.files ]]; then cat "$previous.files"; else own_files "$previous"; fi | while IFS= read -r file; do
    [[ -e $new/$file || ! -f $previous/$file ]] || cp -p -- "$previous/$file" "$new/$file"
done
