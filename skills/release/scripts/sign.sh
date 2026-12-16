#!/bin/sh
# Signs and publishes the draft release CI made from a tag, on the maintainer's Mac. It shows what the release carries
# since the latest one, checks that the draft's archives are the ones build.yml built from the tag (their attestations)
# and that SHA256SUMS lists them, asks, signs SHA256SUMS with the release key, checks the signature with ssh-keygen and with
# update's own code built from the tag, attaches it and publishes the release. Nothing is published unless every step
# holds; a draft left behind is harmless, as nothing installs a draft.
#
#   sh skills/release/scripts/sign.sh vX.Y.Z [--key KEY]
#
# KEY (or $IRODORI_SIGNING_KEY) is the primary key's public half, whose private half Secretive holds, or the backup
# key's private file, whose passphrase ssh-keygen asks for. IRODORI_RELEASE_REPOSITORY names another repository for a
# rehearsal of these steps.
set -eu

repository=${IRODORI_RELEASE_REPOSITORY:-nyosegawa/irodori-cpu}
namespace=irodori-cpu-release
secretive=$HOME/Library/Containers/com.maxgoedjen.Secretive.SecretAgent/Data/socket.ssh

fail() {
    printf 'sign: %s\n' "$1" >&2
    exit 1
}

main() {
    tag=
    key=${IRODORI_SIGNING_KEY:-}
    while [ $# -gt 0 ]; do
        case "$1" in
            --key) [ $# -ge 2 ] || fail "--key needs a file"; key=$2; shift 2 ;;
            v[0-9]*) tag=$1; shift ;;
            *) fail "usage: sh sign.sh vX.Y.Z [--key KEY]" ;;
        esac
    done
    case "$tag" in
        v[0-9]*.[0-9]*.[0-9]*) ;;
        *) fail "usage: sh sign.sh vX.Y.Z [--key KEY]" ;;
    esac
    version=${tag#v}
    [ -n "$key" ] || fail "name the key with --key or IRODORI_SIGNING_KEY"
    [ -f "$key" ] || fail "there is no key file $key"
    for tool in gh git ssh-keygen shasum cmake; do
        command -v "$tool" >/dev/null 2>&1 || fail "$tool is needed"
    done
    cd "$(git rev-parse --show-toplevel)"
    # Only the question below reads the terminal; gh and git would otherwise take what is typed ahead of it.
    exec </dev/null

    git fetch --quiet origin main "refs/tags/$tag:refs/tags/$tag" || fail "there is no tag $tag on origin"
    commit=$(git rev-parse "$tag^{commit}")
    git merge-base --is-ancestor "$commit" origin/main || fail "$tag ($commit) is not on main"
    draft=$(gh release view "$tag" --repo "$repository" --json isDraft --jq .isDraft) || fail "there is no release $tag yet; wait for CI"
    [ "$draft" = true ] || fail "release $tag is published already, and a published release is never changed"
    previous=$(gh release view --repo "$repository" --json tagName --jq .tagName 2>/dev/null || true)

    work=$(mktemp -d "${TMPDIR:-/tmp}/irodori-cpu-sign.XXXXXX")
    trap 'rm -rf "$work"' EXIT
    trap 'rm -rf "$work"; exit 1' INT TERM
    # 0.2.0 and later carry an archive for each platform; the releases before them, Linux x64's alone.
    platforms=linux-x64
    if [ "$(printf '%s\n' 0.2.0 "$version" | sort -t. -k1,1n -k2,2n -k3,3n | head -1)" = 0.2.0 ]; then
        platforms="linux-arm64 linux-x64 macos-arm64"
    fi
    archives=
    for platform in $platforms; do archives="$archives irodori-cpu-$version-$platform.tar.gz"; done
    mkdir "$work/assets"
    gh release download "$tag" --repo "$repository" --dir "$work/assets" || fail "cannot download the draft's files"
    [ "$(ls "$work/assets" | LC_ALL=C sort | tr '\n' ' ')" = "SHA256SUMS$archives " ] ||
        fail "the draft has $(ls "$work/assets" | tr '\n' ' ')where it should have only SHA256SUMS and$archives"
    count=$(printf '%s\n' $archives | wc -l | tr -d ' ')
    [ "$(wc -l <"$work/assets/SHA256SUMS" | tr -d ' ')" = "$count" ] || fail "SHA256SUMS lists more than the archives"
    for archive in $archives; do
        expected=$(awk -v name="$archive" '$2 == name { print $1 }' "$work/assets/SHA256SUMS")
        actual=$(shasum -a 256 "$work/assets/$archive" | cut -d' ' -f1)
        [ -n "$expected" ] && [ "$actual" = "$expected" ] || fail "SHA256SUMS does not give $archive's SHA-256 $actual"
        gh attestation verify "$work/assets/$archive" --repo "$repository" --signer-workflow "$repository/.github/workflows/build.yml" \
            --source-ref "refs/tags/$tag" >/dev/null ||
            fail "$archive's attestation does not say that build.yml built it from $tag: it may have been replaced in the draft"
    done

    printf '\nirodori-cpu %s, commit %s, built by build.yml from the tag.\nSince %s:\n' "$tag" "$commit" "${previous:-the start}"
    if [ -n "$previous" ]; then git --no-pager log --oneline "$previous..$tag"; else git --no-pager log --oneline -20 "$tag"; fi
    printf '\nSHA256SUMS:\n'
    cat "$work/assets/SHA256SUMS"
    printf '\nSign and publish %s? [y/N] ' "$tag"
    read -r answer </dev/tty
    [ "$answer" = y ] || fail "nothing was signed"

    # A public half is signed with through an agent: Secretive's, unless the agent in use holds the key.
    if [ "${key%.pub}" != "$key" ] && [ -S "$secretive" ] && ! ssh-add -L 2>/dev/null | grep -qF "$(cut -d' ' -f2 "$key")"; then
        SSH_AUTH_SOCK=$secretive
        export SSH_AUTH_SOCK
    fi
    ssh-keygen -Y sign -f "$key" -n "$namespace" "$work/assets/SHA256SUMS" || fail "nothing was signed"

    # Checked against the keys the tag's irodori-cpu carries, by ssh-keygen and by update's own code from the tag.
    mkdir "$work/source"
    git archive "$tag" | tar -x -C "$work/source"
    keys=$work/source/tools/release-keys.pub
    awk -v ns="$namespace" 'NF >= 2 && $1 !~ /^#/ { printf "irodori-cpu namespaces=\"%s\" %s %s\n", ns, $1, $2 }' "$keys" >"$work/allowed_signers"
    ssh-keygen -Y verify -f "$work/allowed_signers" -I irodori-cpu -n "$namespace" -s "$work/assets/SHA256SUMS.sig" \
        <"$work/assets/SHA256SUMS" || fail "ssh-keygen does not accept the signature with $tag's keys; nothing was published"
    cmake -S "$work/source" -B "$work/build" -DCMAKE_BUILD_TYPE=Release >/dev/null
    cmake --build "$work/build" --target signature-check -j 8 >/dev/null
    "$work/build/signature-check" --verify "$keys" "$work/assets/SHA256SUMS" "$work/assets/SHA256SUMS.sig" ||
        fail "update's code does not accept the signature; nothing was published"

    gh release upload "$tag" "$work/assets/SHA256SUMS.sig" --repo "$repository"
    gh release edit "$tag" --repo "$repository" --draft=false --latest >/dev/null
    printf 'Published https://github.com/%s/releases/tag/%s\n' "$repository" "$tag"
}

main "$@"
