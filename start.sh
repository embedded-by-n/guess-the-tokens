#!/usr/bin/env bash
# Guess the tokens: starts the model (if it isn't running already),
# then starts the game. Press Ctrl+C to stop both.
#
# Anything you add after ./start.sh goes to the game, for example:
#   ./start.sh --music ~/Music/yoursong.mp3
#
# To use a different model or llama-server, set these first, for example:
#   MODEL=~/models/other.gguf ./start.sh

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}"
MODEL="${MODEL:-$HOME/models/gemma-3-4b-it-Q4_K_M.gguf}"
LLAMA_PORT="${LLAMA_PORT:-8080}"
LLAMA_URL="http://127.0.0.1:$LLAMA_PORT"
LOG_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/token-game"
started_here=""

healthy() { curl -sf "$LLAMA_URL/health" >/dev/null 2>&1; }

cleanup() {
  if [[ -n "$started_here" ]]; then
    echo
    echo "Stopping the model."
    kill "$started_here" 2>/dev/null || true
    wait "$started_here" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

if healthy; then
  echo "The model is already running at $LLAMA_URL, so I'll use that one."
else
  if [[ ! -x "$LLAMA_SERVER" ]]; then
    echo "I can't find llama-server at: $LLAMA_SERVER"
    echo "Run it like this instead:  LLAMA_SERVER=/path/to/llama-server ./start.sh"
    exit 1
  fi
  if [[ ! -f "$MODEL" ]]; then
    echo "I can't find the model at: $MODEL"
    echo "See 'Get a model' in README.md, or run:  MODEL=/path/to/model.gguf ./start.sh"
    exit 1
  fi
  mkdir -p "$LOG_DIR"
  LOG="$LOG_DIR/llama-server_$(date +%Y-%m-%d_%H%M%S).log"
  echo "Starting the model: $(basename "$MODEL")"
  echo "Its log goes to: $LOG"
  "$LLAMA_SERVER" -m "$MODEL" -ngl 99 -c 8192 --host 127.0.0.1 --port "$LLAMA_PORT" \
      >"$LOG" 2>&1 &
  started_here=$!
  printf "Loading"
  for _ in $(seq 1 120); do
    if healthy; then
      echo " ready."
      break
    fi
    if ! kill -0 "$started_here" 2>/dev/null; then
      started_here=""
      echo
      echo "The model stopped while loading. The last lines of its log:"
      tail -n 15 "$LOG"
      exit 1
    fi
    printf "."
    sleep 1
  done
  if ! healthy; then
    echo
    echo "The model took longer than 2 minutes to load. Check its log: $LOG"
    exit 1
  fi
fi

python3 "$HERE/token_game.py" --llama "$LLAMA_URL" "$@"
