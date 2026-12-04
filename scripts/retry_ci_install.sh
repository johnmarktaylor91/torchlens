#!/usr/bin/env bash
# Keep short package-index outages inside the install step. The third failure
# returns the installer's status to CI, and test commands never pass through here.
set -eu
export UV_HTTP_RETRIES=6
for delay in 30 60; do
    if "$@"; then
        exit 0
    else
        status=$?
    fi
    echo "Dependency install exited $status. Retrying in ${delay}s." >&2
    sleep "$delay"
done
exec "$@"
