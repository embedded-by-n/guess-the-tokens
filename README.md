# Guess the tokens

A slow loop game for a local AI model.

You write a prompt. If you want, you write your own version first. Then you guess how many tokens the model will write. While it runs, a duck walks a spiral one step per token toward a flag at your guess, and your music speeds up and slows down with the model. At the end you see your guess next to the real count. A chart shows how close your guesses get over time.

Every run is added to a provenance log. Nothing in the log is ever overwritten.

## Why

Customisability has never been so close to your fingertips. Rushing is too. A local model on modest hardware has a speed limit built in, and this game uses that slower pace instead of hiding it.

- **Guessing first** builds calibration. You learn how big your prompts really are, and tokens are what cost money and energy.
- **Writing your own version first** puts your words on the record, with a timestamp, before the model writes anything. That is evidence of the line between AI as a tool and AI writing for you.
- **The music and the duck** let you hear and see the pace of the loop, so you don't need to read a number.

## What you need

- Linux, Python 3 and curl. Nothing to install with pip.
- [llama.cpp](https://github.com/ggml-org/llama.cpp), built, so you have `llama-server`. The launcher looks for it at `~/llama.cpp/build/bin/llama-server`.
- A chat model as a `.gguf` file. The launcher looks for `~/models/gemma-3-4b-it-Q4_K_M.gguf`.
- An NVIDIA GPU is optional. If `nvidia-smi` works, each run also records the GPU energy it used.

## Get a model (once)

At the terminal prompt:

```
mkdir -p ~/models && cd ~/models && curl -L -O https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf && sha256sum gemma-3-4b-it-Q4_K_M.gguf
```

The hash it prints should be:

```
882e8d2db44dc554fb0ea5077cb7e4bc49e7342a1f0da57901c0802ea21a0863
```

## Play

**Step 1.** At the terminal prompt, go to this folder:

```
cd ~/GitHub/embedded-by-n/guess-the-tokens
```

**Step 2.** At the terminal prompt, start it:

```
./start.sh
```

Or with music, using any audio file you have:

```
./start.sh --music ~/Music/yoursong.mp3
```

The launcher starts the model if it isn't already running, waits for it to load, then starts the game. The game opens in your browser at http://127.0.0.1:8765.

**Step 3.** To stop, press Ctrl+C in that terminal. That stops the game. It also stops the model if the launcher was the one that started it. A model you started yourself keeps running.

## On the page

1. Write your prompt on the left.
2. If you want, write your own version in the second box. It is timestamped as you type.
3. Type your guess. The Run button stays grey until you have guessed.
4. Press Run and watch the spiral.
5. The result and the model's text show on the right. The chart under the spiral shows how far off each guess was, over time.

## What gets recorded

Each run is one line of JSON, appended to:

```
~/AI Vault/provenance/token-game.jsonl
```

Each line records:

- who wrote what (`authors`: you wrote the prompt, your own version and the guess; the model wrote the output)
- your prompt, your own version and your guess, with when you wrote them
- the model's output, and its thinking if the model shows any
- SHA-256 hashes of the prompt, your version, the output and the model file
- tokens written, prompt tokens, tokens per second and seconds to the first token
- the seed and the other settings sent to the model
- GPU energy in Wh and mean watts, sampled every 0.5 s with nvidia-smi (this is the whole GPU, not just this run)
- start and end times, the status, and the music file name

The model file is hashed once, in the background, the first time it is used. Until that finishes, `model_sha256` is empty. The hash is cached in `~/.cache/token-game/`.

## Options

Add these after `./start.sh` or after `python3 token_game.py`:

| Option | What it does | Default |
|---|---|---|
| `--music FILE` | audio to play while the model writes | no music |
| `--vault FOLDER` | where the `provenance` folder goes | `~/AI Vault` |
| `--max-tokens N` | the most tokens one run may write | 1024 |
| `--port N` | the port for the game page | 8765 |
| `--llama URL` | where llama-server is | http://127.0.0.1:8080 |
| `--no-browser` | don't open the page automatically | opens it |

To change what the launcher uses, set these before `./start.sh`, for example `MODEL=~/models/other.gguf ./start.sh`:

| Setting | Default |
|---|---|
| `MODEL` | `~/models/gemma-3-4b-it-Q4_K_M.gguf` |
| `LLAMA_SERVER` | `~/llama.cpp/build/bin/llama-server` |
| `LLAMA_PORT` | 8080 |

## If something goes wrong

- **The page says llama-server is not reachable.** The model isn't running. At the terminal prompt, `curl -s 127.0.0.1:8080/health` should print `{"status":"ok"}`. Then refresh the page.
- **"Address already in use".** Another copy of the game is still running. Stop it with Ctrl+C in its terminal, or use `--port 8766`.
- **The model stopped while loading.** The launcher prints the last lines of the model's log. The full log is in `~/.cache/token-game/`.
- **No energy number.** Some laptop GPUs don't report power draw to `nvidia-smi`. Everything else still works.
- **No music.** Use mp3, ogg, m4a, opus, flac or wav. Click Run once more if the browser blocked it the first time.

## Files

- `token_game.py` is the game: a small web server and the page, all in one file.
- `start.sh` is the launcher.

## Credits

Concept and design by Nina Hall, Master of Applied Cybernetics, ANU School of Cybernetics. The code was written by Claude (Opus 5.5, Anthropic) from her design in a chat on 27 November 2026. It was tested against a fake model server, then run by Nina on her laptop with Gemma 3 4B. The commit history records each version.

The duck is an original drawing. No music is included.
