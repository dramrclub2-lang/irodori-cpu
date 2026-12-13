#!/usr/bin/env python3
"""Writes the data of signature-check and update-check into tests/data/signature/.

  python3 tests/make-signature-data.py WYCHEPROOF_P1363_JSON

WYCHEPROOF_P1363_JSON is ecdsa_secp256r1_sha256_p1363_test.json of github.com/C2SP/wycheproof (Apache-2.0),
testvectors_v1/, as of commit c0cfeee0654850a5f407628a00381e6e685227cd.

It needs openssl and ssh-keygen. The keys it makes are thrown away when it ends: only their public halves and what they
signed are kept, so the data cannot be signed again and is not meant to be.
"""
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import tarfile
import tempfile

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "signature")
N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
NAMESPACE = "irodori-cpu-release"
SPKI_P256 = bytes.fromhex("3059301306072a8648ce3d020106082a8648ce3d030107034200")


def run(*args, check=True, input=None):
    return subprocess.run(args, check=check, capture_output=True, input=input)


def wycheproof(path):
    data = json.load(open(path))
    lines = ["# Wycheproof (github.com/C2SP/wycheproof, Apache-2.0) " + os.path.basename(path) + " at c0cfeee:",
             "# result public-key(X||Y) message signature(r||s)"]
    for group in data["testGroups"]:
        key = group["publicKey"]["uncompressed"]
        assert key.startswith("04") and len(key) == 130
        for t in group["tests"]:
            if t["result"] == "acceptable":
                continue
            lines.append(f"{t['result']} {key[2:]} {t['msg'] or '-'} {t['sig'] or '-'}")
    return lines


def der_int(v):
    b = v.to_bytes(max(1, (v.bit_length() + 7) // 8), "big")
    if b[0] & 0x80:
        b = b"\0" + b
    return b"\x02" + bytes([len(b)]) + b


def der_signature(r, s):
    body = der_int(r) + der_int(s)
    return b"\x30" + bytes([len(body)]) + body


def parse_der_signature(der):
    assert der[0] == 0x30
    at = 2
    out = []
    for _ in range(2):
        assert der[at] == 2
        n = der[at + 1]
        out.append(int.from_bytes(der[at + 2:at + 2 + n], "big"))
        at += 2 + n
    return out


P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
G = (0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
     0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5)


# Affine points, None at infinity: slow and plain, for making the cases below, whose verdicts OpenSSL gives.
def add(a, b):
    if a is None:
        return b
    if b is None:
        return a
    if a[0] == b[0] and (a[1] + b[1]) % P == 0:
        return None
    if a == b:
        k = 3 * (a[0] * a[0] - 1) * pow(2 * a[1], -1, P) % P
    else:
        k = (b[1] - a[1]) * pow(b[0] - a[0], -1, P) % P
    x = (k * k - a[0] - b[0]) % P
    return (x, (k * (a[0] - x) - a[1]) % P)


def times(k, a):
    out = None
    for bit in bin(k % N)[2:]:
        out = add(out, out)
        if bit == "1":
            out = add(out, a)
    return out


def point_bytes(q):
    return q[0].to_bytes(32, "big") + q[1].to_bytes(32, "big")


def digest(m):
    return int.from_bytes(hashlib.sha256(m).digest(), "big") % N


def crafted(rng):
    """Cases random signatures all but never reach: (key, message, r, s)."""
    m = b"crafted"
    e = digest(m)
    cases = []
    # u1 G + u2 Q = R with R's x in [n, p), so that r is x - n: for r, s and R chosen, Q = (R - u1 G) / u2.
    x = N
    while True:
        y = pow((x ** 3 - 3 * x + B) % P, (P + 1) // 4, P)
        if y * y % P == (x ** 3 - 3 * x + B) % P:
            break
        x += 1
    big = (x, y)
    r, s = x - N, rng.randrange(1, N)
    w = pow(s, -1, N)
    u1, u2 = e * w % N, r * w % N
    q = times(pow(u2, -1, N), add(big, times(N - u1, G)))
    cases += [(point_bytes(q), m, r, s), (point_bytes(q), m, x, s) if x < 1 << 256 else None, (point_bytes(q), m, r, N - s)]
    # The keys G and -G, signed with their private keys 1 and n - 1.
    for d in (1, N - 1):
        k = rng.randrange(1, N)
        r = times(k, G)[0] % N
        s = pow(k, -1, N) * (e + r * d) % N
        cases += [(point_bytes(times(d, G)), m, r, s), (point_bytes(times(d, G)), m, r, (s + 1) % N)]
    # u1 G + u2 Q at infinity: Q = -(e / r) G.
    r, s = rng.randrange(1, N), rng.randrange(1, N)
    cases.append((point_bytes(times(N - e * pow(r, -1, N) % N, G)), m, r, s))
    return [c for c in cases if c is not None]


def openssl_vectors(work, rng):
    """Random keys and signatures, changes of them and crafted cases, each with OpenSSL's verdict."""
    lines = ["# openssl's verdicts: result public-key(X||Y) message signature(r||s)"]
    keys = []
    for i in range(40):
        pem = os.path.join(work, f"k{i}.pem")
        run("openssl", "ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", pem)
        der = run("openssl", "ec", "-in", pem, "-pubout", "-outform", "DER").stdout
        assert der.startswith(SPKI_P256)
        keys.append((pem, der[len(SPKI_P256) + 1:]))
    mpath = os.path.join(work, "m")
    cases = []
    for i, (pem, point) in enumerate(keys):
        message = rng.randbytes(rng.randrange(0, 80))
        open(mpath, "wb").write(message)
        r, s = parse_der_signature(run("openssl", "dgst", "-sha256", "-sign", pem, mpath).stdout)
        other = keys[(i + 1) % len(keys)][1]
        cases += [
            (point, message, r, s),
            (point, message, r, N - s),
            (point, message, r ^ (1 << rng.randrange(256)), s),
            (point, message, r, s ^ (1 << rng.randrange(256))),
            (point, bytes([message[0] ^ 1]) + message[1:] if message else b"\0", r, s),
            (point, message, s, r),
            (other, message, r, s),
            (point, message, rng.choice([0, 1, N - 1, N, N + 1, (1 << 256) - 1]), s),
            (point, message, r, rng.choice([0, 1, N - 1, N, N + 1, (1 << 256) - 1])),
        ]
    cases += crafted(rng)
    for p, m, cr, cs in cases:
        spki = os.path.join(work, "pub.der")
        open(spki, "wb").write(SPKI_P256 + b"\x04" + p)
        pub = os.path.join(work, "pub.pem")
        run("openssl", "ec", "-pubin", "-inform", "DER", "-in", spki, "-pubout", "-out", pub)
        open(mpath, "wb").write(m)
        sig = os.path.join(work, "sig")
        open(sig, "wb").write(der_signature(cr, cs))
        ok = run("openssl", "dgst", "-sha256", "-verify", pub, "-signature", sig, mpath, check=False).returncode == 0
        lines.append(f"{'valid' if ok else 'invalid'} {p.hex()} {m.hex() or '-'} {cr.to_bytes(32, 'big').hex()}{cs.to_bytes(32, 'big').hex()}")
    return lines


def sha512_vectors():
    # The message of length n is bytes (7i + 3) mod 256; signature-check makes it again.
    lines = ["# length sha512"]
    for n in list(range(0, 300)) + [1000, 100000]:
        m = bytes((7 * i + 3) & 0xFF for i in range(n))
        lines.append(f"{n} {hashlib.sha512(m).hexdigest()}")
    return lines


def ssh_sign(key, path, namespace=NAMESPACE, *options):
    run("ssh-keygen", "-Y", "sign", "-f", key, "-n", namespace, *options, path)
    sig = open(path + ".sig").read()
    os.remove(path + ".sig")
    return sig


def armor(blob):
    import base64
    text = base64.b64encode(blob).decode()
    return "-----BEGIN SSH SIGNATURE-----\n" + "\n".join(text[i:i + 70] for i in range(0, len(text), 70)) + "\n-----END SSH SIGNATURE-----\n"


def dearmor(sig):
    import base64
    body = "".join(l for l in sig.splitlines() if not l.startswith("-----"))
    return base64.b64decode(body)


def fake_release(version, says):
    name = f"irodori-cpu-{version}-linux-x64"
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz", format=tarfile.USTAR_FORMAT) as tar:
        d = tarfile.TarInfo(name)
        d.type, d.mode, d.mtime = tarfile.DIRTYPE, 0o755, 0
        tar.addfile(d)
        script = f'#!/bin/sh\necho "irodori-cpu {says}"\n'.encode()
        f = tarfile.TarInfo(f"{name}/irodori-cpu")
        f.mode, f.mtime, f.size = 0o755, 0, len(script)
        tar.addfile(f, io.BytesIO(script))
    return name + ".tar.gz", buffer.getvalue()


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    rng = random.Random(20261214)
    os.makedirs(os.path.join(OUT, "sshsig"), exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        open(os.path.join(OUT, "wycheproof-p256.txt"), "w").write("\n".join(wycheproof(sys.argv[1])) + "\n")
        open(os.path.join(OUT, "p256-openssl.txt"), "w").write("\n".join(openssl_vectors(work, rng)) + "\n")
        open(os.path.join(OUT, "sha512.txt"), "w").write("\n".join(sha512_vectors()) + "\n")

        keys = {}
        for name in ("test-a", "test-b", "test-c"):
            path = os.path.join(work, name)
            run("ssh-keygen", "-q", "-t", "ecdsa", "-b", "256", "-N", "", "-C", name, "-f", path)
            keys[name] = path
        open(os.path.join(OUT, "keys.pub"), "w").write(
            "# Throwaway keys of make-signature-data.py; their private halves were deleted.\n"
            + "".join(open(keys[n] + ".pub").read() for n in ("test-a", "test-b")))

        s = os.path.join(OUT, "sshsig")
        message = os.path.join(s, "message.txt")
        open(message, "w").write("0123abcd  irodori-cpu-9.9.9-linux-x64.tar.gz\n")
        good = ssh_sign(keys["test-a"], message)
        signed = {
            "a.sig": good,
            "b.sig": ssh_sign(keys["test-b"], message),
            "sha256.sig": ssh_sign(keys["test-a"], message, NAMESPACE, "-O", "hashalg=sha256"),
            "namespace.sig": ssh_sign(keys["test-a"], message, "file"),
            "unknown-key.sig": ssh_sign(keys["test-c"], message),
            "trailing.sig": armor(dearmor(good) + b"\0"),
            "truncated.sig": armor(dearmor(good)[:-1]),
        }
        for name, text in signed.items():
            open(os.path.join(s, name), "w").write(text)

        for version, says in (("0.9.1", "0.9.1"), ("0.9.2", "0.9.0")):
            d = os.path.join(OUT, "release", "v" + version)
            os.makedirs(d, exist_ok=True)
            archive, data = fake_release(version, says)
            open(os.path.join(d, archive), "wb").write(data)
            sums = os.path.join(d, "SHA256SUMS")
            open(sums, "w").write(f"{hashlib.sha256(data).hexdigest()}  {archive}\n")
            sig = ssh_sign(keys["test-a"], sums)
            open(sums + ".sig", "w").write(sig)


main()
