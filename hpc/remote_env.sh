# Loaded by the SSH helpers. Prefer an alias in ~/.ssh/config.
: "${DP800_HOST:?Set DP800_HOST to your SSH alias}"
: "${DP800_REMOTE:?Set DP800_REMOTE to the absolute path of the project on the HPC}"
if ! [[ "$DP800_HOST" =~ ^[A-Za-z0-9_][@A-Za-z0-9_.-]*$ && "$DP800_REMOTE" =~ ^/[A-Za-z0-9_./-]+$ ]]; then
    echo "Use a simple SSH alias and an absolute project path without spaces." >&2
    exit 2
fi
