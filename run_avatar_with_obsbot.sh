#!/usr/bin/env bash
# Start avatar-v2 with OBSBOT voice camera control enabled.
# Usage: ./run_avatar_with_obsbot.sh   [args passed through to python main.py]
#
# Sets AVATAR_OBSBOT_CONTROL=1 and AVATAR_OBSBOT_CONTROL_CLI to the built obsbot_cli
# unless already set in the environment.
#
# Optional: copy .env.example to .env in the repo root and edit; this script sources .env
# when present (KEY=value lines; no spaces around =).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ -f "$ROOT/.env" ]]; then
	set -a
	# shellcheck disable=SC1091
	source "$ROOT/.env"
	set +a
fi

_DEFAULT_CLI="$ROOT/libdev_v2.1.0_8/obsbot_cli/build/obsbot_cli"
export AVATAR_OBSBOT_CONTROL="${AVATAR_OBSBOT_CONTROL:-1}"
export AVATAR_OBSBOT_CONTROL_CLI="${AVATAR_OBSBOT_CONTROL_CLI:-$_DEFAULT_CLI}"

if [[ ! -x "$AVATAR_OBSBOT_CONTROL_CLI" ]]; then
	echo "run_avatar_with_obsbot: obsbot_cli not found or not executable:" >&2
	echo "  $AVATAR_OBSBOT_CONTROL_CLI" >&2
	echo "Build it: libdev_v2.1.0_8/obsbot_cli/README.md" >&2
	echo "Or set AVATAR_OBSBOT_CONTROL_CLI to your control binary." >&2
	exit 1
fi

# Prefer repo venv (./bin/python); avoid bare `python` — on many Linux systems it is still Python 2.
if [[ -x "$ROOT/bin/python" ]]; then
	_PY="$ROOT/bin/python"
elif command -v python3 >/dev/null 2>&1; then
	_PY="$(command -v python3)"
else
	echo "run_avatar_with_obsbot: need Python 3 (./bin/python or python3)." >&2
	exit 1
fi

exec "$_PY" main.py "$@"
