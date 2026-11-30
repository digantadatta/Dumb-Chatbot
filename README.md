# Dumb Chatbot

A desktop chatbot that answers **instantly, out loud and wrong**. It is a small LLM agent that runs entirely on your own PC: no account, no API key, no cloud.

## What it does

- **Starts replying in about 10 ms.** The agent picks its tool in code and sends the first words before the model has run; the model then finishes the sentence (about 1 second on a laptop CPU).
- **Talks.** Replies are spoken phrase by phrase while they are still being written, with a moving mouth. Only offline system voices are used.
- **Dumb sound effects.** Boing, honk, quack, kazoo, slide whistle, sad trombone, drumroll and more, all synthesized in code. There is a sound board to press.
- **Useless tools.** A calculator that is always wrong (and shows the real answer), a potato clock, a rubber duck for advice, a leaky memory that mangles your name.
- **Knows when to stop joking.** Crisis, emergency, medical and other risky messages get a plain, serious answer with no sound effects. This is keyword matching, so it is a safety net and not a guarantee.

## Run it

Python 3.10 or newer:

```bash
pip install -r requirements.txt
python Chatbot.py
```

It opens as its own window (through Edge or Chrome app mode). Other modes:

| Command | What you get |
| --- | --- |
| `python Chatbot.py` | The desktop app |
| `python Chatbot.py --cli` | Chat in the terminal |
| `python Chatbot.py --serve` | Server only; prints the address to open |

### Get the model

The app looks for [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache-2.0, about 1 GB) in `$DUMB_MODEL`, then a `model` folder next to the app, then your Hugging Face cache. To download it:

```bash
pip install huggingface_hub
hf download Qwen/Qwen2.5-0.5B-Instruct
```

Without the model, or while it is loading (a few seconds), the bot answers from `dialogs.txt` with the original TF-IDF retrieval brain.

## Build the Windows app

```powershell
pip install pyinstaller pillow
powershell -ExecutionPolicy Bypass -File build_app.ps1 -Shortcut
```

This makes `dist\Dumb Chatbot\Dumb Chatbot.exe`. Add `-WithModel` to put the model in the folder too, so you can copy it to another PC.

## How it stays fast

1. A regex router chooses the tool, instead of a second LLM call.
2. The tool's result (or an opening that fits the question) becomes the start of the reply and is sent at once.
3. The LLM continues that sentence. Its prompt cache is warmed at startup and only new tokens are processed.
4. `dumbbot/llm.py` is a minimal Qwen2 runtime with no `transformers` import. Its output matches Hugging Face's to about 1e-5.

It runs in full precision on purpose: int8 was faster but wrecked the model.

## Project structure

| Path | Purpose |
| --- | --- |
| `Chatbot.py` | Entry point |
| `dumbbot/agent.py` | Router, tools, prompt, safety, reply loop |
| `dumbbot/llm.py` | Local model runtime |
| `dumbbot/dialog.py` | Dialogue memory (TF-IDF retrieval, no dependencies) |
| `dumbbot/server.py`, `dumbbot/app.py` | Local server (loopback only, token protected) and app window |
| `dumbbot/web/` | Interface, voice and sound effects |
| `dialogs.txt` | Question and response pairs, cleaned by `scripts/clean_dialogs.py` |
| `tests/` | `python -m pytest tests` |
| `Chatbot.ipynb`, `nlp_utils.py`, `contractions.py` | The original v1 notebook and its helpers (needs `nltk pandas scikit-learn matplotlib wordcloud`) |

## License

Released under the MIT License - see [LICENSE](LICENSE).
