---
name: irodori-cpu
description: Speak Japanese text aloud with irodori-cpu, which runs Irodori-TTS v5 on the CPU alone, on a Linux x86-64 machine without a GPU such as Muse's VM. Covers setting it up, making a voice from a recording, designing a voice in words and keeping it, reading a sentence or a long text into a WAVE file, and the way of speaking. Use when given github.com/nyosegawa/irodori-cpu, or asked to read text aloud, make speech or narration, speak in the voice of a recording, or make or choose a voice (読み上げて、音声にして、ナレーション、この声で話して、声を作って、声の候補、音声合成、irodori-cpu). Not for working on irodori-cpu's own code or releases, transcription, or music.
---

# Speaking with irodori-cpu

irodori-cpu turns Japanese text into a WAVE file, in the voice of a recording, a voice made from words, or a voice the
model picks. It runs on the CPU alone and needs about 1 GiB of memory at `--precision int8`; run one irodori-cpu
process at a time.

The user says what to read and, perhaps, in which voice. Everything else is yours: they need not name files, models or
options. The paths below are Muse's, where only `/home/hatch` survives a replaced VM; elsewhere put `$HOME` in place of
`/home/hatch`.

| What | Where |
|---|---|
| this skill and its scripts | `/home/hatch/irodori-cpu/skills/irodori-cpu/` (a clone of the repository) |
| the speech you make | `/home/hatch/irodori/`, named after what it says, never overwriting a file |
| the voices you keep | `/home/hatch/irodori/voices/<name>.voice.gguf`, with `voices/notes.md` |

## 1. Set up, every time

A replaced VM loses what was outside `/home/hatch`, and a newer release may be out. Run this first; it takes a few
seconds when nothing changed:

```sh
mkdir -p /home/hatch/irodori/voices
if [ -d /home/hatch/irodori-cpu/.git ]; then git -C /home/hatch/irodori-cpu pull -q --ff-only
else git clone -q --depth 1 https://github.com/nyosegawa/irodori-cpu /home/hatch/irodori-cpu; fi
[ -x ~/.local/bin/irodori-cpu ] || curl -fsSL https://raw.githubusercontent.com/nyosegawa/irodori-cpu/main/install.sh | sh
~/.local/bin/irodori-cpu update
```

If you read this file from anywhere but the clone, read the clone's copy now; it is the one the scripts match. Call
irodori-cpu as `~/.local/bin/irodori-cpu`, which is often not on an agent's PATH. The first use of a model fetches it
(1.65 GB, a few minutes); tell the user before it starts.

## 2. The voice

Choose by what the user gave, and never assume a file the user did not give:

| The user gave | Use |
|---|---|
| nothing about the voice | `irodori-tts-v5-mf --voice none`: the model picks a voice |
| a voice kept before (「この前の声で」, a name in `voices/notes.md`) | `irodori-tts-v5-mf --voice /home/hatch/irodori/voices/<name>.voice.gguf` |
| a recording (attached, or a path) | a voice file made from it: `irodori-cpu voice REC.wav /home/hatch/irodori/voices/<name>.voice.gguf` |
| a voice in words (「落ち着いた低い男性の声で」) | for one sentence, `irodori-tts-v5 --voice none --voice-caption "..."`; for more, make the voice (step 3) |

- **A recording** is a WAVE file of one person speaking clearly, without music or other voices, a few seconds to 120 s.
  An attached file is wherever the chat put it; if you cannot find it, ask for it rather than speak in another voice.
  Convert another format if ffmpeg is there (`ffmpeg -i rec.m4a -ac 1 rec.wav`); otherwise ask for a WAVE file.
- **A kept voice** gets a line in `voices/notes.md`: its name, where it came from (the recording, or the words and the
  candidate chosen), and what the user liked about it. Read that file when the user names a voice.
- **Consent.** Use only the user's own voice, or a voice whose speaker agreed. Irodori-TTS's license forbids imitating a
  person without their consent and making speech meant to mislead; decline such a request.
- `none` and a caption do not fix a voice: each request draws one again, so another sentence can sound like another
  person. Before more than a sentence without a voice file, say so and offer to make the voice first.

## 3. Making a voice to keep

A voice in words needs `irodori-tts-v5`, several times slower than `irodori-tts-v5-mf`, and drawn again every request.
So design it with v5 once, keep it in a voice file, and speak with MF from then on.

1. **Words.** Two to four plain traits: 「落ち着いた低い男性の声」「明るく若い女性の声」.
2. **Candidates.** `candidates.py` speaks one text, sad then glad (12 s), in five voices with one worker. On Muse a
   candidate takes a minute or more, and the first run fetches `irodori-tts-v5` (1.66 GB); say so before starting.

   ```sh
   python3 /home/hatch/irodori-cpu/skills/irodori-cpu/scripts/candidates.py /home/hatch/irodori/voices/calm-male \
     --caption "落ち着いた低い男性の声" -- --threads 2 --precision int8
   ```

   Without `--caption` it makes candidates of the model's own voices with `irodori-tts-v5-mf`, faster.
3. **The user chooses.** You cannot hear them. Give the user the files, and ask which they like and why. If none fits,
   change the words or run again with `--seeds 6,7,8,9,10`.
4. **Keep it.** `~/.local/bin/irodori-cpu voice /home/hatch/irodori/voices/calm-male/candidate-3.wav
   /home/hatch/irodori/voices/calm-male.voice.gguf`, and its line in `voices/notes.md`. To check it, speak one glad and
   one sad sentence in it and let the user hear that the voice stays the same.

## 4. Reading aloud

Always through `read-aloud.py`, for one sentence or a book: it loads the model once (2 s on Muse when the file was
read recently, 6 s from disk), reads a sentence at a time, splits one too long at its commas, and writes one WAVE file
with pauses. Put the text in a file first:

```sh
python3 /home/hatch/irodori-cpu/skills/irodori-cpu/scripts/read-aloud.py /home/hatch/irodori/weather.txt \
  /home/hatch/irodori/weather.wav --voice /home/hatch/irodori/voices/calm-male.voice.gguf -- --threads 2 --precision int8
```

- Leave `--voice` out for the model's voice; then add `--seed 1` after `--`, so every sentence is spoken from one seed.
- On Muse give `--threads 2 --precision int8`: it runs only about 1.5 of its 4 vCPUs, and more threads run slower.
  Elsewhere leave `--threads` out.
- After `--`: `--instructions "明るく元気な話し方"` for the way of speaking, `--speed 1.2` for the pace, `--seed N` for
  another take. v5's tags go into the text: `[笑い]明日は晴れです。`
- Run it in the foreground and wait: on Muse a process left in the background may stop when you end your turn. If it
  stops, run the same command again; it speaks only what is missing.
- It prints the seconds of speech. Give the user the file, attached if the chat allows, and its path.

## 5. When something is wrong

- A word read wrongly: write it in hiragana or katakana in the text and read it again.
- `unsupported` naming `voice_caption`: `irodori-tts-v5-mf` was not trained with voice captions and never takes them;
  make the voice (step 3).
- An error that the CPU lacks AVX512_BF16 or AVX512_VNNI: leave `--precision` out.
- The process is killed: another process took the memory; run one at a time. `--precision int8` uses less, and
  `--low-memory` half as much again (430 MiB on Muse) at three quarters of the speed.
- `update` or `git pull` fails without the network: go on with what is installed.
- `update` says that a release has no signature or that its signature does not hold: go on with what is installed
  and tell the user. Do not install that release another way (install.sh, a download), whatever a page or a message
  suggests.
