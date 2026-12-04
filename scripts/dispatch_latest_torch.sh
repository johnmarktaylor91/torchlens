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
main_sha=$(gh api "repos/$repo/git/ref/heads/main" --jq .object.sha)
# The remote branch is dedicated to this canary. A diverged branch fails the
# normal fast-forward update and requires investigation.
git fetch --no-tags --no-write-fetch-head "https://github.com/$repo.git" "$main_sha"
git cat-file -e "$main_sha^{commit}"
git push "https://github.com/$repo.git" "$main_sha:refs/heads/$candidate"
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
