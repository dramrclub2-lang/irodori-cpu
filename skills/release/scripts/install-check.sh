#!/bin/bash
# Checks a published release as a new user meets it: install.sh from main through curl into an empty
# home folder, its signature checked, then --version, update --check, pull, voice, say at f32 and int8, Fast Decoder at 24 kHz, and a worker's
# answer and refusal.
# With --from X.Y.Z it first installs that release and checks that `irodori-cpu update` moves it to the latest.
#
#   bash install-check.sh REF.wav [--expect X.Y.Z] [--from X.Y.Z] [--fresh-models]
#
# The models are read from this user's model folder unless --fresh-models fetches them into the empty home, which
# takes a few minutes. Everything else stays in a temporary folder, removed at the end. It prints each command and its
# output, then one line per check; the exit status is the number of checks that failed.
set -u

ref=
expect=
from=
fresh=no
while [ $# -gt 0 ]; do
  case "$1" in
    --expect) expect=$2; shift 2 ;;
    --from) from=$2; shift 2 ;;
    --fresh-models) fresh=yes; shift ;;
    -*) echo "install-check: there is no option $1" >&2; exit 2 ;;
    *) ref=$(realpath "$1"); shift ;;
  esac
done
[ -f "$ref" ] || { echo "usage: bash install-check.sh REF.wav [--expect X.Y.Z] [--from X.Y.Z] [--fresh-models]" >&2; exit 2; }

H=$(mktemp -d "${TMPDIR:-/tmp}/irodori-cpu-home.XXXXXX")
trap 'rm -rf "$H"' EXIT
cache=${XDG_CACHE_HOME:-$HOME/.cache}
if [ "$(uname -s)" = Darwin ]; then cache="$HOME/Library/Caches"; fi
models=${SPEECH_MODEL_DIR:-$cache/speech.cpp/models}
[ "$fresh" = yes ] && models=$H/models
I=$H/.local/bin/irodori-cpu
# IRODORI_RELEASE_REPOSITORY names another repository for a rehearsal of the release steps.
install=https://raw.githubusercontent.com/${IRODORI_RELEASE_REPOSITORY:-nyosegawa/irodori-cpu}/main/install.sh
failed=0
results=()

# Runs a command as a new user would, in the empty home with a plain PATH.
run() {
  echo "\$ $1"
  env -i HOME="$H" SHELL=/bin/bash PATH=/usr/local/bin:/usr/bin:/bin SPEECH_MODEL_DIR="$models" bash -c "cd ~ && $1" 2>&1
}

check() {  # name, then whether it passed
  if [ "$2" = yes ]; then results+=("ok    $1"); else results+=("FAIL  $1"); failed=$((failed + 1)); fi
}

if [ -n "$from" ]; then
  run "curl -fsSL $install | sh -s -- --version $from --no-modify-path"
  check "install $from" "$( [ "$(run "$I --version" | tail -1)" = "irodori-cpu $from" ] && echo yes || echo no)"
  out=$(run "$I update"); echo "$out"
  check "update from $from" "$( run "$I --version" | tail -1 | grep -q "^irodori-cpu ${expect:-}" && echo yes || echo no)"
  # install.sh's words when an older update runs it, update's own otherwise.
  check "update checked the signature" "$(echo "$out" | grep -qE "signed with (irodori-cpu's key|the key)" && echo yes || echo no)"
  check "update removed $from" "$( [ ! -d "$H/.local/share/irodori-cpu/$from" ] && echo yes || echo no)"
else
  out=$(run "curl -fsSL $install | sh")
  echo "$out"
  check "install" "$(echo "$out" | grep -q '^Installed irodori-cpu' && echo yes || echo no)"
  check "install checked the signature" "$(echo "$out" | grep -q "signed with irodori-cpu's key" && echo yes || echo no)"
  check "PATH added to ~/.bashrc" "$(grep -qx 'export PATH="$HOME/.local/bin:$PATH"' "$H/.bashrc" 2>/dev/null && echo yes || echo no)"
fi

version=$(run "$I --version" | tail -1)
echo "$version"
check "--version${expect:+ is $expect}" "$( [ -z "$expect" ] && [ -n "$version" ] || [ "$version" = "irodori-cpu $expect" ] && echo yes || echo no)"
out=$(run "$I update --check"); echo "$out"
check "update --check" "$(echo "$out" | grep -q 'is the latest release' && echo yes || echo no)"
out=$(run "$I pull irodori-tts-v5-mf" | grep -v ' MB of '); echo "$out"
check "pull" "$(echo "$out" | tail -1 | grep -q '\.gguf$' && echo yes || echo no)"
out=$(run "$I voice '$ref' me.voice.gguf"); echo "$out"
check "voice" "$( [ -s "$H/me.voice.gguf" ] && echo yes || echo no)"
for p in f32 int8; do
  out=$(run "$I say irodori-tts-v5-mf --voice me.voice.gguf --precision $p --text '明日の東京は晴れです。' -o $p.wav"); echo "$out"
  check "say at $p" "$( [ -s "$H/$p.wav" ] && echo "$out" | grep -q 'RTFx' && echo yes || echo no)"
done
out=$(run "$I say irodori-tts-v5-mf --codec-decoder fast-24k --voice me.voice.gguf --text '明日の東京は晴れです。' -o fast.wav")
echo "$out"
if python3 - "$H/fast.wav" <<'PYTHON'
import sys, wave
with wave.open(sys.argv[1], "rb") as audio:
    if audio.getframerate() != 24000 or not any(audio.readframes(audio.getnframes())):
        sys.exit(1)
PYTHON
then check "fast decoder at 24 kHz" yes
else check "fast decoder at 24 kHz" no
fi
requests='{"type":"synthesize","id":"1","text":"こんにちは。","voice":"me","seed":3}
{"type":"synthesize","id":"2","text":"こんにちは。","voice":"you"}'
out=$(printf '%s\n' "$requests" > "$H/requests.jsonl"; run "$I worker irodori-tts-v5-mf --add-voice me=me.voice.gguf < requests.jsonl 2>/dev/null" | cut -c1-120)
echo "$out"
check "worker answers" "$(echo "$out" | grep -q '"type":"end","id":"1"' && echo yes || echo no)"
check "worker refuses a voice it lacks" "$(echo "$out" | grep -q '"id":"2","error":{"code":"invalid_argument"' && echo yes || echo no)"

echo
printf '%s\n' "${results[@]}"
exit "$failed"
