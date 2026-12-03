#!/usr/bin/env bash
# Resolve a checkout's build inputs to the effective, runner-account image ID.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

tag="${1:?CI image tag required}"
dockerfile="$(realpath --relative-to=. -- "${2:?Dockerfile required}")"
label=org.flashserve.fla-npu-ci.inputs
required="${CI_REQUIRE_PRELOADED_IMAGE:-false}"
rebuild="${CI_REBUILD_IMAGE:-false}"
if [[ "$required" == true && "$rebuild" == true ]]; then
    echo "[CI][ERROR] CI_REBUILD_IMAGE=true conflicts with CI_REQUIRE_PRELOADED_IMAGE=true." >&2
    exit 2
fi

# Hash exactly the bytes passed to Docker. Extend this context when adding a
# local COPY/ADD dependency. Unrelated operator changes should reuse the image.
context="$(mktemp)"
trap 'rm -f -- "$context"' EXIT
inputs=("$dockerfile" requirements.txt ci/atk_release.py)
for ignore in .dockerignore "$dockerfile.dockerignore"; do
    if [[ -f "$ignore" ]]; then inputs+=("$ignore"); fi
done
tar --format=gnu --mtime=@0 --owner=0 --group=0 --numeric-owner \
    -cf "$context" -- "${inputs[@]}"
digest="$(sha256sum "$context")"
digest="${digest%% *}"

# The runner's Docker wrapper resolves the fixed tag to an account-specific
# layer. Serialize tag updates and capture that layer's immutable ID under lock.
lock_dir="${CI_NPU_LOCK_DIR:-/tmp}/.fla-ci-images"
mkdir -p "$lock_dir"
exec 9<"$lock_dir"
flock -x 9
inspect="{{.Id}} {{with .Config.Labels}}{{index . \"$label\"}}{{end}}"
current=""
local_image="$(docker image ls --quiet "$tag")"
if [[ -n "$local_image" ]]; then
    current="$(docker image inspect --format "$inspect" "$tag")"
fi
read -r id stored_digest <<< "$current"
if [[ "$stored_digest" != "$digest" || "$rebuild" == true ]]; then
    if [[ "$required" == true ]]; then
        echo "[CI][ERROR] Required preloaded Docker image is missing or its inputs differ: $tag" >&2
        exit 1
    fi
    echo "[CI] Building $tag from $dockerfile (inputs $digest)" >&2
    docker build --label "$label=$digest" -t "$tag" -f "$dockerfile" - < "$context" >&2
    current="$(docker image inspect --format "$inspect" "$tag")"
    read -r id stored_digest <<< "$current"
fi
if [[ ! "$id" =~ ^sha256:[0-9a-f]{64}$ || "$stored_digest" != "$digest" ]]; then
    echo "[CI][ERROR] Could not resolve $tag to an image matching inputs $digest." >&2
    exit 1
fi
if [[ -n "${3:-}" ]]; then
    # Some daemons drop an untagged manifest as soon as another PR moves $tag.
    docker tag "$id" "$3"
fi
echo "[CI] Using $tag at $id (inputs $digest)" >&2
printf '%s\n' "$id"
