#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — wait until the servers of the browser journeys answer
#
# usage: wait_for_studio_servers.sh PID URL [PID URL]...
#
# A source server bundles its dependencies before the first answer, which takes seconds on a quiet host and much longer
# on a busy one. The limit only ends a wait that cannot succeed; a server that has ended is reported at once.
set -euo pipefail
limit=${STUDIO_SERVER_WAIT_SECONDS:-240}
[[ $# -ge 2 && $(($# % 2)) -eq 0 ]] || {
    echo "usage: wait_for_studio_servers.sh PID URL [PID URL]..." >&2
    exit 2
}
while [[ $# -gt 0 ]]; do
    server=$1 url=$2
    shift 2
    while true; do
        kill -0 "$server" 2>/dev/null || {
            echo "the server of $url has ended" >&2
            exit 1
        }
        if curl --fail --silent --max-time "$limit" --output /dev/null "$url"; then break; fi
        ((SECONDS < limit)) || {
            echo "no answer from $url within $limit seconds" >&2
            exit 1
        }
        sleep 1
    done
done
