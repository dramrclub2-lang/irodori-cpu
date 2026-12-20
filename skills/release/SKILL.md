---
name: release
description: Release a new version of irodori-cpu. Covers what must be true before it, choosing the version, raising it in CMakeLists.txt, the tag that builds the Linux and macOS archives and SHA256SUMS as a draft, the maintainer's signature that publishes it, the keys, and checking the published release on a Linux machine as a new user meets it, `update` from the previous release included. Use when asked to release, publish, cut or tag a version, bump the version, or check that install.sh or `update` works (リリース、バージョンを上げる、タグを打つ、署名、公開、インストールを確かめる、update を試す). Not for measuring or speeding up (speed-up) or for rewriting the README or docs (docs).
---

# Releasing irodori-cpu

A release is the archive CI builds from a tag `v<version>`, published once the maintainer has signed its SHA256SUMS
on their Mac. `irodori-cpu update` installs the latest release only when SHA256SUMS.sig holds for one of the keys in
`tools/release-keys.pub`, which it is built with, and install.sh checks the same with ssh-keygen where the system has
it. The agent prepares and tags a release and checks it once published; it cannot sign, and a release nobody signed
stays a draft that nothing installs. **Never delete, move or re-push a published tag or release**: an installed
irodori-cpu compares its version with the latest tag, and a moved tag would install other code under the same version.

## 1. Before the release

- Everything the release carries is on main and main's CI is green (`gh run list --branch main --limit 1`).
- `tools/release-keys.pub` holds the keys (The keys, below); CI refuses to make a release without one.
- Read what changed: `git log --oneline v<previous>..main`.
- A change to the computation (a kernel, a stage, the sampler) has passed the checks against the official dumps and
  `kernels-check` on the development machine (speed-up skill).
- The numbers the README and docs give are of the code being released. The commit that moves one measures it again and
  replaces it (speed-up and docs skills), so a release measures nothing and takes minutes: the tag, CI, the signature
  and the checks of section 4. If a change left a number behind, measure it with `bench/readme-numbers.py` before
  tagging. Use the EC2 machine in AGENTS.md and record which rows came from which machine in irodori-cpu-plan.
- Run `python3 tests/read-aloud-check.py build/irodori-cpu PREVIOUS` with the previous release's binary in place
  of PREVIOUS. The skill on main can reach a user before the binary does.

## 2. The version

- It is written once, in CMakeLists.txt: `project(irodori-cpu VERSION X.Y.Z ...)`. `irodori-cpu --version` reports
  it, and CI's release job refuses a tag that names another version.
- Semantic Versioning. While it is 0.x, a change a user or a program must adapt to (a command's arguments, the
  worker's protocol or errors, the voice file, the model files it reads) raises the minor version; anything else raises
  the patch.
- Raise it in one commit on main, with nothing else in it: `Release X.Y.Z`, and a body listing what the release brings
  in a few lines. Push it and wait for its CI.

## 3. Tag, sign and publish

```sh
git fetch origin && git tag vX.Y.Z origin/main && git push origin vX.Y.Z
gh run watch "$(gh run list --branch vX.Y.Z --limit 1 --json databaseId --jq '.[0].databaseId')" --exit-status
gh release view vX.Y.Z
```

CI attests that it built the archives from the tag and makes a draft release with `irodori-cpu-X.Y.Z-linux-x64.tar.gz`,
`irodori-cpu-X.Y.Z-linux-arm64.tar.gz` and `irodori-cpu-X.Y.Z-macos-arm64.tar.gz` (since 0.2.0; Linux x64's alone
before) and one `SHA256SUMS` over them. If the run fails, fix the cause on main and release the next patch version; do
not move the tag.

Before asking, time the draft's binary, since CI's compiler is not the one the README's numbers were measured with:
download its Linux x64 archive (`gh release download vX.Y.Z -p '*linux-x64.tar.gz'`), copy it to the development machine, and run its
worker and the previous release's through `bench/worker-bench.py` on the 20 sentences, alternately, at int8 and f32
(`--threads 2`, pinned to separate cores after checking `lscpu -e`). Compare medians over at least three rounds
on the same boot. Also check Fast Decoder on the draft. Compare the draft to the README on matching hardware,
thread count and quota. Investigate any unexplained slowdown from the previous release or the local build. 0.1.6 passed every other
check and ran at 0.6 of 0.1.5's speed, as GCC 11 compiled its int8 tile badly; the release cannot change once
published, so 0.1.7 replaced it.

Then ask the maintainer to sign and publish it on their Mac, from this repository's folder:

```sh
sh skills/release/scripts/sign.sh vX.Y.Z
```

It shows the commits since the latest release and asks before signing; the signature takes Touch ID once. It
publishes the release only if every archive's attestation and SHA-256 and the signature hold. The repository has
immutable releases on (since 0.1.5): once published, a release's files and tag can no longer change, so everything is
attached while it is a draft. Wait for it, then
check that `gh release view vX.Y.Z` lists `SHA256SUMS.sig` and is no longer a draft.

## The keys

`tools/release-keys.pub` holds the public halves, one line each, named by their comment: `primary`, in the Secure
Enclave of the maintainer's Mac (Secretive), and `backup`, a software key with a passphrase on an external drive.
A release signed by either holds. install.sh carries the same lines in `release_keys`, and CI fails when they differ.
The keys a release carries are the ones the *next* update checks with, so a change of keys takes effect one release
later:

- The Mac is lost or replaced: the maintainer makes a new primary key, the release that puts it in
  `tools/release-keys.pub` (and drops the old one) is signed with the backup key (`sign.sh vX.Y.Z --key <backup>`),
  and the releases after it with the new key.
- A key may have been used by someone else: the next release drops it and is signed with the other key. An
  irodori-cpu older than that release still trusts the dropped key until it updates.
- Both keys are lost: no update can be checked any more. Users must install again with install.sh, which is to be
  announced outside GitHub too.

To rehearse these steps without touching the real releases, build with another repository and other keys:
`cmake -B build -DIRODORI_RELEASE_REPOSITORY=<owner>/<repo> -DIRODORI_RELEASE_KEYS=<file>`.

## 4. Check what was published

Run `scripts/install-check.sh` (beside this file) on a Linux x86-64 machine with AVX-512, VNNI and BF16, such as the
development machine AGENTS.md describes. Copy it there with a reference recording, and run it twice:

```sh
bash install-check.sh ref.wav --expect X.Y.Z                  # a new user: curl | sh, pull, voice, say, worker
bash install-check.sh ref.wav --expect X.Y.Z --from <previous> # an existing user: update moves the previous release
```

Each run installs into an empty, temporary home folder and prints a line per check, the signature's included; its exit
status is the number of checks that failed. Add `--fresh-models` once in a while to fetch the model as a new user does (1.65 GB). Python 3 checks that Fast Decoder produces non-silent audio at 24 kHz.

Since 0.2.0 the release has archives for Linux arm64 and macOS arm64 too: run both lines on a Mac with Apple
silicon (this folder's Mac will do) and, when one is at hand, on a Linux arm64 machine. Skip `--from` if the
previous release had no archive for that platform.

A cloud machine is stopped when the checks end, whatever they found.

## 5. After it

- If a check failed, say which and how, and fix it in the next patch release.
- Tell the user the release's URL, what it brings, and the checks' results.
