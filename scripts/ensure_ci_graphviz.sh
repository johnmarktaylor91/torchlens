#!/usr/bin/env bash
# Keep the distro Graphviz and both layout tools on the fixed Ubuntu CI image.
set -euo pipefail

probe() {
    command -v dot >/dev/null && command -v neato >/dev/null &&
        dot -Tsvg <<< 'graph { a -- b }' >/dev/null &&
        neato -n -Tsvg <<< 'graph { a [pos="0,0"]; b [pos="10,10"]; a -- b }' >/dev/null
}

# An image with a working distro installation needs no network access.
if [[ "$(dpkg-query -W -f='${db:Status-Status}' graphviz 2>/dev/null)" == installed ]] && probe; then
    exit 0
fi

# Limit both download time and total wall time. Ubuntu runner mirror lists
# can stall while apt walks unused suites and translations.
. /etc/os-release
[[ "$ID" == ubuntu && "$VERSION_CODENAME" == noble ]]
source_file=$(mktemp --suffix=.list)
trap 'rm -f "$source_file"' EXIT
chmod 644 "$source_file"
options=(-o "Dir::Etc::sourcelist=$source_file" -o Dir::Etc::sourceparts=-
         -o APT::Get::List-Cleanup=0 -o Acquire::Languages=none -o Acquire::Retries=1
         -o Acquire::https::Timeout=15 -o APT::Update::Error-Mode=any)
for mirror in https://archive.ubuntu.com/ubuntu https://azure.archive.ubuntu.com/ubuntu; do
    for suite in noble noble-updates noble-security; do
        printf 'deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] %s %s main universe\n' "$mirror" "$suite"
    done > "$source_file"
    if sudo timeout --kill-after=10s 90s apt-get "${options[@]}" update &&
        sudo timeout --kill-after=10s 120s apt-get "${options[@]}" install -y graphviz &&
        probe; then
        exit 0
    fi
done
echo 'Could not install and exercise the Ubuntu Graphviz package from either signed mirror.' >&2
exit 1
