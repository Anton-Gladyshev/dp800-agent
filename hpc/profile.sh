# Load the wizard's local NAME=value files as data. Never evaluate them as shell.
# Explicit environment overrides win. This also works in Git Bash.
dp800_load_profile() {
    local profile=$1 path="hpc/.env.$1" key value line
    [[ -e "$path" ]] || return 0
    [[ -f "$path" && -r "$path" && ! -L "$path" ]] || {
        echo "Expected a readable local file at $path." >&2; return 2;
    }
    while IFS= read -r line || [[ -n "$line" ]]; do
        line=${line%$'\r'}
        [[ -n "$line" ]] || continue
        key=${line%%=*}
        value=${line#*=}
        if [[ "$line" != *=* || -z "$value" || "$value" =~ [[:space:][:cntrl:]] ]]; then
            echo "Invalid $path. Run python -m scripts.configure --check." >&2; return 2
        fi
        case "$profile:$key" in
            controller:DP800_MODEL_URL) continue ;;  # Only the model client needs the URL.
            controller:DP800_TRANSPORT|controller:DP800_HOST|controller:DP800_REMOTE|controller:DP800_JUMP) ;;
            cluster:DP800_SLURM_PARTITION|cluster:DP800_SLURM_ACCOUNT|cluster:DP800_SLURM_GRES|\
            cluster:DP800_SLURM_CPUS|cluster:DP800_SLURM_MEM|cluster:DP800_SLURM_TIME|\
            cluster:DP800_RUNTIME|cluster:DP800_VENV|cluster:DP800_SIF|cluster:DP800_BIND|cluster:DP800_RESOURCE_DIR) ;;
            *) echo "Unexpected key in $path. Run python -m scripts.configure --check." >&2; return 2 ;;
        esac
        if [[ -z "${!key+x}" ]]; then export "$key=$value"; fi
    done < "$path"
    if [[ "$profile" = controller ]]; then
        case "${DP800_TRANSPORT:-}" in
            ssh) : "${DP800_HOST:?SSH host missing}" "${DP800_REMOTE:?Worker path missing}" ;;
            shared|manual) ;;
            *) echo "Expected an SSH, shared or manual controller profile." >&2; return 2 ;;
        esac
    elif [[ "${DP800_RUNTIME:-}" != python && "${DP800_RUNTIME:-}" != apptainer ]]; then
        echo "Expected a Python or Apptainer worker profile." >&2; return 2
    fi
}
dp800_load_profile "$1"
