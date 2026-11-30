#!/bin/bash
# The agent's comments server: setup puts it into mcp.json once a Google key or a Figma token is in place, runs it
# from the runner's virtualenv, and leaves the credentials themselves out of the file every worker reads.
#   bash setup/tests/test-comments-mcp.sh
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
. "$HERE/lib.sh"

# The function under test, taken from setup.sh as it is (sourcing it would run its phases).
eval "$(sed -n '/^mcp_json() {/,/^}/p' "$HERE/../setup.sh")"
type mcp_json >/dev/null || { echo "FAIL mcp_json is not in setup.sh"; exit 1; }

TOOLS=/opt/agent-tools GOOGLE_MCP=/opt/agent-tools/workspace-mcp GOOGLE_DIR="$T/google" WORKSPACE_MCP_VERSION=2.3.0
RUNNER_OPT=/opt/arceus-runner FIGMA_DIR="$T/figma"
mkdir -p "$GOOGLE_DIR" "$FIGMA_DIR"
env_of() { mcp_json | jq -c '.mcpServers.comments.env'; }

check "nothing in place: no comments server" '[ "$(env_of)" = null ]'
: > "$FIGMA_DIR/token"
check "an empty token file: still none" '[ "$(env_of)" = null ]'

echo figd_SECRET > "$FIGMA_DIR/token"
check "a Figma token: the server, told where the token is" "[ \"\$(env_of)\" = '{\"FIGMA_TOKEN_FILE\":\"$FIGMA_DIR/token\"}' ]"
check "it runs from the runner's virtualenv" \
  '[ "$(mcp_json | jq -r .mcpServers.comments.command)" = /opt/arceus-runner/venv/bin/arceus-comments-mcp ]'
check "the token itself stays in its file" '! mcp_json | grep -q figd_SECRET'

echo '{"type":"service_account","client_email":"agent@proj.iam.gserviceaccount.com","private_key":"PRIVATE"}' \
  > "$GOOGLE_DIR/service-account.json"
check "and the Google key: both, by path" \
  "[ \"\$(env_of)\" = '{\"GOOGLE_SERVICE_ACCOUNT_KEY_FILE\":\"$GOOGLE_DIR/service-account.json\",\"FIGMA_TOKEN_FILE\":\"$FIGMA_DIR/token\"}' ]"
check "the key itself stays in its file" '! mcp_json | grep -q PRIVATE'

rm "$FIGMA_DIR/token"
check "the Google key alone: the server with it" \
  "[ \"\$(env_of)\" = '{\"GOOGLE_SERVICE_ACCOUNT_KEY_FILE\":\"$GOOGLE_DIR/service-account.json\"}' ]"

finish
