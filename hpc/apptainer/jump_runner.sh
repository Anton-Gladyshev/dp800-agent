#!/bin/bash
# Windows Git Bash and POSIX controllers use the same validated SSH transport.
set -euo pipefail
source hpc/profile.sh controller
: "${DP800_HOST:?Set DP800_HOST to your worker login host}"
exec bash hpc/slurm_runner.sh "$@"
