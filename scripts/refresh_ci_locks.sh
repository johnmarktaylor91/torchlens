#!/usr/bin/env bash
# Daily lock update coordinator. The caller supplies its normal landing gate,
# push command and failure reporter as executables accepting the arguments below.
set -euo pipefail
: "${CI_LANDING_CHECK:?set to the normal gate accepting WORKTREE BASE SHA}"
: "${CI_LANDING_PUSH:?set to the normal landing command accepting REPO SHA}"
: "${CI_REPORT_FAILURE:?set to the failure reporter accepting WORKFLOW RUN_ID}"
: "${CI_WORKTREE_ROOT:?set to an existing directory for candidate worktrees}"
repo=johnmarktaylor91/torchlens
remote="https://github.com/$repo.git"
branch=wip/latest-torch
base=$(gh api "repos/$repo/git/ref/heads/main" --jq .object.sha)
candidate_base=$(gh api "repos/$repo/git/ref/heads/$branch" --jq .object.sha)
test "$candidate_base" = "$base"

dispatch() {
    gh api -H 'X-GitHub-Api-Version: 2026-03-10' --method POST \
        "repos/$repo/actions/workflows/$1/dispatches" -f ref="$2" --jq .workflow_run_id
}

verify_run() {
    local workflow=$1 id=$2 ref=$3 sha=$4
    [[ "$id" =~ ^[0-9]+$ ]] || return 1
    gh run watch "$id" --repo "$repo" --interval 60 || return 1
    local actual conclusion
    actual=$(gh run view "$id" --repo "$repo" --json headSha,headBranch,event \
        --jq '[.headSha,.headBranch,.event] | join(" ")')
    test "$actual" = "$sha $ref workflow_dispatch" || return 1
    conclusion=$(gh run view "$id" --repo "$repo" --json conclusion --jq .conclusion)
    if [[ "$conclusion" != success ]]; then
        "$CI_REPORT_FAILURE" "$workflow" "$id"
        return 1
    fi
}

resolve_id=$(dispatch resolve-ci-locks.yml "$branch")
verify_run resolve-ci-locks.yml "$resolve_id" "$branch" "$base"
ref="wip/upstream-locks-$resolve_id"
tree="$CI_WORKTREE_ROOT/torchlens-upstream-locks-$resolve_id"
git fetch --no-tags --no-write-fetch-head "$remote" "$base"
git worktree add -b "$ref" "$tree" "$base"
(
    cd "$tree"
    artifact=$(gh api "repos/$repo/actions/runs/$resolve_id/artifacts?name=ci-locks" \
        --jq 'if (.artifacts|length)==1 and (.artifacts[0].expired|not) then .artifacts[0].id else error("missing unique live lock artifact") end')
    [[ "$artifact" =~ ^[0-9]+$ ]]
    archive=$(mktemp)
    trap 'rm -f "$archive"' EXIT
    gh api "repos/$repo/actions/artifacts/$artifact/zip" > "$archive"
    python3 scripts/verify_lock_artifact.py "$archive" tools/ci_locks/locks
    if git diff --quiet; then
        exit 0
    fi
    mapfile -t paths < <(git diff --name-only -- tools/ci_locks/locks)
    for path in "${paths[@]}"; do
        [[ "$path" =~ ^tools/ci_locks/locks/[a-z0-9._-]+\.txt$ ]]
    done
    git commit --only -m 'ci: refresh verified dependency locks' -- "${paths[@]}"
    sha=$(git rev-parse HEAD)
    git push "$remote" "$sha:refs/heads/$ref"
    # Full workflows also exercise interactions between changed environments.
    nightly=$(dispatch nightly.yml "$ref")
    weekly=$(dispatch weekly.yml "$ref")
    failed=0
    verify_run nightly.yml "$nightly" "$ref" "$sha" || failed=1
    verify_run weekly.yml "$weekly" "$ref" "$sha" || failed=1
    monthly=$(gh api -H 'X-GitHub-Api-Version: 2026-03-10' --method POST \
        "repos/$repo/actions/workflows/weekly.yml/dispatches" -f ref="$ref" \
        -F 'inputs[hosted_large_graphs]=true' --jq .workflow_run_id)
    verify_run weekly.yml "$monthly" "$ref" "$sha" || failed=1
    test "$failed" = 0
    "$CI_LANDING_CHECK" "$tree" "$base" "$sha"
    test "$(gh api "repos/$repo/git/ref/heads/main" --jq .object.sha)" = "$base"
    "$CI_LANDING_PUSH" "$repo" "$sha"
    test "$(gh api "repos/$repo/git/ref/heads/main" --jq .object.sha)" = "$sha"
    git push --delete "$remote" "$ref"
)
git worktree remove "$tree"
# The branch either has no delta or its tested commit is reachable from main.
published=$(gh api "repos/$repo/git/ref/heads/main" --jq .object.sha)
git fetch --no-tags --no-write-fetch-head "$remote" "$published"
tip=$(git rev-parse "refs/heads/$ref")
git merge-base --is-ancestor "$tip" "$published"
git update-ref -d "refs/heads/$ref" "$tip"
