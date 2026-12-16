#!/bin/bash
# Run only explicit fetch requests on the login host. JSON travels over stdin.
set -euo pipefail
source hpc/profile.sh controller
req=${1//\\//}
shift
cap=5
dest=data/external
while (( $# )); do
    case "$1" in
        --max-gb) cap=${2:?Missing --max-gb value} ;;
        --resource-dir) dest=${2//\\//} ;;
        *) echo "Unexpected fetch runner argument." >&2; exit 2 ;;
    esac
    shift 2
done
relative='^[A-Za-z0-9_][A-Za-z0-9_.-]*(/[A-Za-z0-9_][A-Za-z0-9_.-]*)*$'
if ! [[ "$req" =~ $relative && "$req" == */*.json && "$dest" =~ $relative ]]; then
    echo "Expected simple relative request and resource paths inside the project." >&2
    exit 2
fi
if ! [[ "$cap" =~ ^[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$ && "${cap%%[eE]*}" =~ [1-9] ]]; then
    echo "Specify a positive download budget in GB." >&2
    exit 2
fi
if [[ "${DP800_TRANSPORT:-}" == shared && -z "${DP800_HOST:-}${DP800_REMOTE:-}${DP800_JUMP:-}" ]]; then
    exec bash hpc/receive_fetch.sh "$req" "$cap" "$dest" <"$req"
fi
source hpc/remote_env.sh
dp800_remote bash hpc/receive_fetch.sh "$req" "$cap" "$dest" <"$req"
