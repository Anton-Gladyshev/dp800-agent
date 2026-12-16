# Shared direct and two-hop SSH transport for training, optional downloads and handoff.
source hpc/profile.sh controller
: "${DP800_HOST:?Set DP800_HOST to your SSH alias}"
: "${DP800_REMOTE:?Set DP800_REMOTE to the absolute path of the project on the HPC}"
host_re='^[A-Za-z0-9_][@A-Za-z0-9_.-]*$'
if ! [[ "$DP800_HOST" =~ $host_re && "$DP800_REMOTE" =~ ^/[A-Za-z0-9_./-]+$ ]] ||
   [[ -n "${DP800_JUMP:-}" && ! "$DP800_JUMP" =~ $host_re ]]; then
    echo "Use simple SSH host aliases and an absolute project path without spaces." >&2
    exit 2
fi

dp800_remote() {
    # Only callers using path/number arguments are supported. Keep shell expressions
    # and untrusted JSON off the command line, including on the intermediate machine.
    local word host="$DP800_HOST" cmd="cd '$DP800_REMOTE' &&"
    for word in "$@"; do
        [[ "$word" =~ ^[A-Za-z0-9_./+-]+$ ]] || { echo "Invalid worker argument." >&2; return 2; }
        cmd+=" '$word'"
    done
    if [[ -n "${DP800_JUMP:-}" ]]; then
        host=$DP800_JUMP
        cmd="ssh -T -o BatchMode=yes -o ServerAliveInterval=60 '$DP800_HOST' \"$cmd\""
    fi
    # Disable Git Bash's rewriting of the remote POSIX project path.
    MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' ssh -T -o ServerAliveInterval=60 "$host" "$cmd"
}
