#!/usr/bin/env bash
# Daily scheduler entry point. Run from a clone with the canonical origin.
set -euo pipefail
channel=${1:-release}
inputs=()
case "$channel" in
    release) ;;
    advisory) inputs=(-F 'inputs[advisory]=true') ;;
    *) echo "Unsupported canary channel: $channel" >&2; exit 2 ;;
esac
candidate=wip/latest-torch
repo=johnmarktaylor91/torchlens
remote="https://github.com/$repo.git"
# The release and advisory channels share the candidate branch and may start
# minutes apart while a push still runs its hooks. One lock covers the read,
# push, check and dispatch, so a later run sees the earlier run's push.
lock_file="${XDG_RUNTIME_DIR:-/tmp}/torchlens-latest-torch.lock"
lock_wait=${LATEST_TORCH_LOCK_WAIT:-900}
command -v flock >/dev/null || { echo "flock is required to serialize canary dispatches" >&2; exit 1; }
exec 9>>"$lock_file"
if ! flock -w "$lock_wait" 9; then
    echo "Another canary dispatch held $lock_file for ${lock_wait}s; $channel run not dispatched" >&2
    exit 1
fi
# Git may leave background maintenance running after a fetch or push; keep the
# lock descriptor out of it so the lock ends with this script.
git() { command git "$@" 9>&-; }
main_sha=$(gh api "repos/$repo/git/ref/heads/main" --jq .object.sha)
# The remote branch is dedicated to this canary. A diverged branch fails the
# normal fast-forward update and requires investigation.
git fetch --no-tags --no-write-fetch-head "$remote" "$main_sha"
git cat-file -e "$main_sha^{commit}"
current=$(git ls-remote "$remote" "refs/heads/$candidate" \
    | awk -v ref="refs/heads/$candidate" '$2 == ref { print $1 }')
if [[ "$current" == "$main_sha" ]]; then
    printf '%s is already at %s; push skipped\n' "$candidate" "$main_sha"
else
    git push "$remote" "$main_sha:refs/heads/$candidate"
fi
actual=$(gh api "repos/$repo/git/ref/heads/$candidate" --jq .object.sha)
test "$actual" = "$main_sha"
run=$(gh api -H 'X-GitHub-Api-Version: 2026-03-10' --method POST \
    "repos/$repo/actions/workflows/latest-torch.yml/dispatches" -f ref="$candidate" "${inputs[@]}" \
    --jq .workflow_run_id)
[[ "$run" =~ ^[0-9]+$ ]]
identity=$(gh api "repos/$repo/actions/runs/$run" \
    --jq '[.head_sha,.head_branch,.event,.path] | join(" ")')
test "$identity" = "$main_sha $candidate workflow_dispatch .github/workflows/latest-torch.yml"
printf 'Latest Torch run %s accepted on %s at %s\n' "$run" "$candidate" "$main_sha"
