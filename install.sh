#!/bin/sh
# Installs irodori-cpu from a release on GitHub on Linux (x86-64 or arm64) or macOS (arm64), or updates it when run again, as speech.cpp's
# installer installs speech. It checks the signature of the release's SHA256SUMS with ssh-keygen when the system has it
# (irodori-cpu itself checks it on every update), checks the archive against SHA256SUMS, unpacks it into
# ~/.local/share/irodori-cpu/<version>/, checks that irodori-cpu starts, links ~/.local/bin/irodori-cpu to it and
# removes the other versions there. When ~/.local/bin is not on PATH, it adds it in the shell's startup file and says
# which, unless --no-modify-path is given. Models are not installed: irodori-cpu fetches one the first time it is named.
#
# usage: curl -fsSL https://raw.githubusercontent.com/nyosegawa/irodori-cpu/main/install.sh | sh
#        sh install.sh [--version X.Y.Z] [--no-modify-path]

set -eu

repository=nyosegawa/irodori-cpu
namespace=irodori-cpu-release
# The first release whose SHA256SUMS is signed; the ones before it carry no signature.
first_signed=0.1.4
# The first release with archives for Linux arm64 and macOS arm64; the ones before it are for Linux x64 alone.
first_arm=0.2.0
# The keys releases are signed with, tools/release-keys.pub's lines without its comments; CI checks that they agree.
release_keys='
ecdsa-sha2-nistp256 AAAAE2VjZHNhLXNoYTItbmlzdHAyNTYAAAAIbmlzdHAyNTYAAABBBJshUQ+UoI/tJT8wYznnPOiujowTSa3/4a1W+jafzChcA1i/Ajzd9nhfwwkBbKU9uhumeG63irNZv8Ppn4XJJYs= primary
ecdsa-sha2-nistp256 AAAAE2VjZHNhLXNoYTItbmlzdHAyNTYAAAAIbmlzdHAyNTYAAABBBIOLA8dMs9833N9xwf5FEcizq3B5qDabim/hhlKAB1dvHxDZ64bJC9obnuBhwz5/wpelsYshUu6BessLEl4E2LY= backup
'

fail() {
    printf 'irodori-cpu installer: %s\n' "$1" >&2
    exit 1
}

say() {
    printf '%s\n' "$1" >&2
}

home() {
    case "$1" in
        "$HOME"/*) printf '~/%s' "${1#"$HOME"/}" ;;
        *) printf '%s' "$1" ;;
    esac
}

value() {
    [ $# -ge 2 ] || fail "$1 needs a value"
    printf '%s' "$2"
}

# Whether release $1 is release $2 or later.
at_least() {
    old_ifs=$IFS
    IFS=.
    set -- $1 $2
    IFS=$old_ifs
    [ "$1" -gt "$4" ] || { [ "$1" -eq "$4" ] && { [ "$2" -gt "$5" ] || { [ "$2" -eq "$5" ] && [ "$3" -ge "$6" ]; }; }; }
}

# Checks $1/SHA256SUMS.sig, downloaded from $2, against $1/SHA256SUMS for release $3.
check_signature() {
    curl -fsSL -o "$1/SHA256SUMS.sig" "$2/SHA256SUMS.sig" || fail "cannot download $2/SHA256SUMS.sig, which release $3 must have"
    if ! command -v ssh-keygen >/dev/null 2>&1; then
        say "ssh-keygen is not on this system, so the signature of release $3 was not checked here; irodori-cpu checks it on every update."
        return
    fi
    printf '%s\n' "$release_keys" | awk -v ns="$namespace" 'NF >= 2 && $1 !~ /^#/ { printf "irodori-cpu namespaces=\"%s\" %s %s\n", ns, $1, $2 }' >"$1/allowed_signers"
    [ -s "$1/allowed_signers" ] || fail "this install.sh carries no keys to check release $3 with"
    if ! ssh-keygen -Y verify -f "$1/allowed_signers" -I irodori-cpu -n "$namespace" -s "$1/SHA256SUMS.sig" <"$1/SHA256SUMS" >/dev/null 2>&1; then
        fail "the signature of release $3's SHA256SUMS does not hold, so nothing was installed. Do not install it another way; see https://github.com/$repository"
    fi
    say "Release $3 is signed with irodori-cpu's key."
}

main() {
    version=
    modify_path=yes
    while [ $# -gt 0 ]; do
        case "$1" in
            --version) version=$(value "$@"); shift 2 ;;
            --version=*) version=${1#*=}; shift ;;
            --no-modify-path) modify_path=no; shift ;;
            -h | --help)
                say "usage: install.sh [--version X.Y.Z] [--no-modify-path]"
                say "Installs irodori-cpu's latest release, or X.Y.Z, into $HOME/.local/share/irodori-cpu, links"
                say "$HOME/.local/bin/irodori-cpu to it, and adds $HOME/.local/bin to PATH in the shell's startup file unless"
                say "--no-modify-path is given."
                exit 0
                ;;
            *) fail "there is no option $1; the options are --version and --no-modify-path" ;;
        esac
    done

    case "$(uname -s) $(uname -m)" in
        "Linux x86_64") platform=linux-x64 ;;
        "Linux aarch64" | "Linux arm64") platform=linux-arm64 ;;
        "Darwin arm64") platform=macos-arm64 ;;
        "Darwin x86_64") fail "the releases for macOS are for Apple silicon, not Intel Macs; build irodori-cpu from source as its README says" ;;
        *) fail "the releases are for Linux (x86-64, arm64) and macOS (arm64), not $(uname -s) $(uname -m); build irodori-cpu from source as its README says" ;;
    esac
    if [ "$platform" != macos-arm64 ]; then
        glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | sed -n 's/^glibc \([0-9]*\)\.\([0-9]*\).*/\1 \2/p')
        [ -n "$glibc" ] || fail "the releases need glibc 2.34 or later, and this system has no glibc (musl, as on Alpine?); build irodori-cpu from source"
        set -- $glibc
        if [ "$1" -lt 2 ] || { [ "$1" -eq 2 ] && [ "$2" -lt 34 ]; }; then
            fail "the releases need glibc 2.34 or later (Ubuntu 22.04, Debian 12, Fedora 35, RHEL 9), and this system has $1.$2"
        fi
    fi
    if [ "$platform" = linux-x64 ]; then
        for flag in avx512f avx512bw avx512vl; do
            if ! grep -qw "$flag" /proc/cpuinfo; then
                say "This CPU has no $flag: irodori-cpu runs its plain kernels here, several times slower than with AVX-512."
                break
            fi
        done
    fi
    command -v curl >/dev/null 2>&1 || fail "curl is needed to download the release"
    command -v tar >/dev/null 2>&1 || fail "tar is needed to unpack the release"

    # The latest release is where /releases/latest redirects, which needs no API and no token.
    if [ -z "$version" ]; then
        latest=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$repository/releases/latest") ||
            fail "cannot reach https://github.com/$repository/releases/latest"
        version=${latest##*/v}
    fi
    version=${version#v}
    case "$version" in
        *[!0-9.]* | *.*.*.* | .* | *. | *..*) fail "\"$version\" is not a release's version, such as 0.1.0" ;;
        [0-9]*.[0-9]*.[0-9]*) ;;
        *) fail "\"$version\" is not a release's version, such as 0.1.0" ;;
    esac
    if [ "$platform" != linux-x64 ] && ! at_least "$version" "$first_arm"; then
        fail "release $version is for Linux x64 alone; $first_arm is the first with an archive for $platform"
    fi

    root=$HOME/.local/share/irodori-cpu
    bin=$HOME/.local/bin
    target=$root/$version/irodori-cpu
    link=$bin/irodori-cpu
    archive=irodori-cpu-$version-$platform.tar.gz
    if [ -e "$link" ] || [ -L "$link" ]; then
        case "$(readlink "$link" 2>/dev/null || true)" in
            "$root"/*) ;;
            *) fail "$(home "$link") is there and is not this installer's link; move it away and run this again" ;;
        esac
    fi

    if [ "$(readlink "$link" 2>/dev/null || true)" = "$target" ] && [ -x "$target" ]; then
        say "irodori-cpu $version is installed already, in $(home "$root/$version")."
    else
        # The release is checked in a folder beside the versions, removed whatever happens, so that it is renamed into
        # place on one file system: mv across file systems copies, and could not keep the owner on Muse's VM.
        mkdir -p "$root"
        work=$(mktemp -d "$root/.install.XXXXXX")
        trap 'rm -rf "$work"' EXIT
        trap 'rm -rf "$work"; exit 1' INT TERM
        base=https://github.com/$repository/releases/download/v$version
        say "Downloading $base/$archive"
        curl -fsSL -o "$work/$archive" "$base/$archive" || fail "cannot download $base/$archive; check that release $version exists and has it"
        curl -fsSL -o "$work/SHA256SUMS" "$base/SHA256SUMS" || fail "cannot download $base/SHA256SUMS"
        if at_least "$version" "$first_signed"; then
            check_signature "$work" "$base" "$version"
        else
            say "Release $version came before releases were signed; its archive is checked against its SHA256SUMS only."
        fi
        sha256=$(awk -v name="$archive" '$2 == name || $2 == "*" name { print $1 }' "$work/SHA256SUMS")
        [ -n "$sha256" ] || fail "SHA256SUMS lists no $archive"
        if command -v sha256sum >/dev/null 2>&1; then
            actual=$(sha256sum "$work/$archive" | cut -d' ' -f1)
        else
            actual=$(shasum -a 256 "$work/$archive" | cut -d' ' -f1)
        fi
        [ "$actual" = "$sha256" ] || fail "the SHA-256 of $archive is $actual, not $sha256; nothing was installed"
        # Run as root (as commands are on Muse's VM), GNU tar would give the files the archive's owner, CI's uid 1001,
        # which the system may refuse.
        tar -xzf "$work/$archive" -C "$work" --no-same-owner || fail "cannot unpack $archive"
        unpacked=$work/irodori-cpu-$version-$platform
        started=$("$unpacked/irodori-cpu" --version 2>&1) || fail "the unpacked irodori-cpu does not start: $started"
        [ "$started" = "irodori-cpu $version" ] || fail "the unpacked irodori-cpu says \"$started\", not irodori-cpu $version"
        mkdir -p "$root" "$bin"
        rm -rf "${root:?}/$version"
        mv "$unpacked" "$root/$version"
        # The link is made beside the old one and renamed over it, so that irodori-cpu is never missing from PATH.
        ln -sf "$target" "$bin/.irodori-cpu.$$"
        mv -f "$bin/.irodori-cpu.$$" "$link"
        for old in "$root"/[0-9]*.[0-9]*.[0-9]*; do
            if [ -d "$old" ] && [ "$old" != "$root/$version" ]; then
                rm -rf "$old"
                say "Removed ${old##*/}, which $version replaces."
            fi
        done
        say "Installed irodori-cpu $version in $(home "$root/$version"), linked from $(home "$link")."
    fi

    case ":${PATH:-}:" in
        *":$bin:"*)
            say "Run: irodori-cpu --help"
            exit 0
            ;;
    esac
    line='export PATH="$HOME/.local/bin:$PATH"'
    case "${SHELL:-}" in
        */zsh) profile=${ZDOTDIR:-$HOME}/.zshrc ;;
        */bash) profile=$HOME/.bashrc ;;
        */fish)
            profile=$HOME/.config/fish/conf.d/irodori-cpu.fish
            line='fish_add_path -g "$HOME/.local/bin"'
            ;;
        *) profile=$HOME/.profile ;;
    esac
    if [ "$modify_path" = no ]; then
        say "$(home "$bin") is not on PATH, and --no-modify-path changed nothing. Add it with this line in your shell's startup file:"
        say "  $line"
        say "or run $(home "$link") directly."
    elif [ -f "$profile" ] && grep -qxF "$line" "$profile"; then
        say "$(home "$profile") adds $(home "$bin") to PATH already; open a new terminal, then run: irodori-cpu --help"
    else
        mkdir -p "$(dirname "$profile")"
        printf '\n# Added by irodori-cpu'"'"'s installer\n%s\n' "$line" >>"$profile"
        say "Added $(home "$bin") to PATH in $(home "$profile"), with the line"
        say "  $line"
        say "Open a new terminal, or run that line, then run: irodori-cpu --help"
    fi
}

main "$@"
