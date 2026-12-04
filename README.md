# embedd

A local text-embedding service with your own vocabulary, shared by [csess](../csess), mailsync and any other tool that searches by meaning.

- **One model:** [potion-multilingual-128M](https://huggingface.co/minishlab/potion-multilingual-128M) (Model2Vec, MIT), run in pure Go. No Python, no Ollama, no network. The code is mailsync's `internal/embed`.
- **Your words:** a vocab file maps terms the model doesn't know (`azan`, `csess`, `wtui`) to plain meanings. Edit it, and the next request uses it.
- **One version string:** model + vocab. Clients cache vectors under it and re-embed when it changes.
- **Private:** HTTP over a unix socket (`~/.local/state/embedd/embedd.sock`, mode 0600). Nothing listens on the network.

## First-time setup (with mailsync and csess)

Order: model, then embedd, then vocab, then mailsync, then csess. embedd must be running before mailsync's first index pass.

1. **Model, once:** `mailsync index model`. It goes to `~/.local/state/mailsync/models/potion-multilingual-128M`, where embedd and csess also look. `embedd fetch-model` works too, but then mailsync has no copy of its own for searching while embedd is down.
2. **embedd:** build it, install the launchd job (see [Install](#install)), then check `embedd status`.
3. **Vocab, before the first index:** `cp contrib/vocab.example.yaml ~/.config/embedd/vocab.yaml`, edit it, and check pairs with `embedd sim`. Each later change to terms or meanings costs one full re-embed in every client.
4. **mailsync:** set `index.embedd: ~/.local/state/embedd/embedd.sock` in its config, then run `mailsync index` (or start the daemon; its first pass does the same). `mailsync index status` should show the same version for the vectors and embedd.
5. **csess:** nothing to run. The first launch embeds your sessions (1–2 s) and its header shows `≈ embedd`. `csess -index` does it ahead of time.

In the wrong order nothing breaks, it just costs a repeat run:
- **mailsync indexed while embedd is down:** vectors wait ("waiting for embedd" in its log) and fill in on the next pass.
- **mailsync indexed without `index.embedd`:** it uses its own model, without your vocab. Adding `index.embedd` later re-embeds everything once.
- **csess launched before embedd:** it embeds locally (`≈ local`), then re-embeds once when embedd appears.

## Install

    go build -o /usr/local/bin/embedd .
    sed "s|HOME_DIR|$HOME|g" contrib/local.embedd.plist > ~/Library/LaunchAgents/local.embedd.plist
    launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.embedd.plist
    cp contrib/vocab.example.yaml ~/.config/embedd/vocab.yaml   # then make it yours

The model: embedd uses mailsync's copy (`~/.local/state/mailsync/models/potion-multilingual-128M`) when it's there. Otherwise run `embedd fetch-model` (~530 MB, pinned revision, SHA-256 checked). `-model DIR` or `EMBEDD_MODEL` picks another one, such as a model you distilled yourself (see below).

Logs: `~/Library/Logs/embedd.log`. Restart: `launchctl kickstart -k gui/$(id -u)/local.embedd`.

## Use

    embedd status                         # version, model, vocab terms, socket, and clients
    embedd expand "fix azan screen"       # fix azan prayer times adhan call to prayer salat screen
    embedd sim "azan screen" "prayer times display" "kitty window"
                                          # cosine with and without the vocab, to tune entries

`embedd status` also lists the tools that have used embedd since it started: name, last request, request and text counts, and whether they were last served the current version. A client marked "older version" re-embeds on its next pass, for example after a vocab edit. Clients name themselves with an `X-Embedd-Client` header (csess, mailsync); requests without it show as `unnamed`.

`embedd sim` is the tuning loop: add a term, run `sim` on a pair that should be close, and check the `vocab` column against `raw`. Example: "azan screen" vs "prayer times display" goes from 0.28 (raw) to 0.84 with the `azan` entry.

## Vocab file

`~/.config/embedd/vocab.yaml` (`-vocab`, `EMBEDD_VOCAB`):

```yaml
azan: [prayer times, adhan, call to prayer]
csess: claude code session search
claude-mem:
  - claude code memory plugin
  - session summaries
会議: meeting
```

- Matching ignores case. Terms that start or end with a letter or digit match whole words only (`azan` doesn't match `bazaar`). Other terms, like Japanese ones, match anywhere.
- Each match is kept and followed by its meanings, in both documents and queries.
- Longer terms win: `claude-mem` is matched before `claude`.
- Keys are taken literally: `2fa`, `yes`, `会議` are all terms. A term listed twice (ignoring case) is an error.
- A broken file is logged and the previous vocab stays in use.
- Changing a term or its meanings changes the version, so clients re-embed everything once. Comments, order and layout don't count. That's a second or so for csess. For a big mail index it takes minutes, so batch your edits.

### Generating it with AI

Feed the model a list of your own words and let it write the YAML. For example, take frequent words from your session titles or mail subjects, then prompt:

> For each term below, write one YAML line `term: [meaning, ...]` with 2–4 short plain-English meanings a general-purpose embedding model would know. Skip common English words. Output only the YAML. Terms: …

Review it before saving. Wrong meanings pull unrelated documents together.

### Training your own model

Model2Vec can distill a new static model from a bigger sentence-transformer, adding your terms as whole tokens (`model2vec.distill(model_name=..., vocabulary=[...])`, Python, one-time). Save it as `tokenizer.json` + `model.safetensors` in a folder and point `-model` at it. The model stamp in the version changes, so clients re-embed. The vocab file still applies on top.

## API

| Request | Response |
|---|---|
| `GET /v1/version` | `{version, model, dim, vocab_terms, vocab_file}` |
| `POST /v1/embed {"texts": [...], "raw": false, "encoding": ""}` | `{version, dim, vectors: [[float32 × dim]]}` (unit length; `raw` skips the vocab). With `"encoding": "f32"`: `vectors_f32: ["<base64 of little-endian float32s>", …]` instead, for bulk jobs |
| `POST /v1/expand {"text": "..."}` | `{text}` after vocab expansion |
| `GET /v1/clients` | `[{name, last_seen, requests, texts, version}]`, since embedd started |

At most 4,096 texts per request. Example: `curl --unix-socket ~/.local/state/embedd/embedd.sock -d '{"texts":["hi"]}' http://x/v1/embed`.
