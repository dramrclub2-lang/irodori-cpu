"""Run with python3 tests/isa-audit.py build/irodori-cpu, on a Linux build. Needs binutils' nm and objdump.

A function that several files use, an inline one or a template's instance such as std::vector<float>::assign, is built
in each of them and kept once by the linker, from whichever file it meets first. Kept from a kernel set's file, it holds
that set's instructions and runs for every caller: 0.1.8's release stopped with SIGILL on a Zen 3, without AVX-512, in
the duration predictor's assign, the plain kernels chosen (2026-12-16). CMakeLists.txt's add_isa makes the x86 sets'
symbols local, so this fails when a global function of the binary uses ymm or zmm, but the sets' *_kernels() entries.
The ARM sets' files define global functions of their own, so there it fails on a weak one that uses the instructions
of a set above ARMv8.0.
"""
import platform
import re
import subprocess
import sys

ARM_SET_INSTRUCTIONS = re.compile(r"\s(sdot|udot|usdot|sudot|smmla|ummla|usmmla|bfmmla|bfdot|bfmlal[bt]|bfcvtn?2?|smstart|smstop)\s")


def main():
    binary = sys.argv[1]
    x86 = platform.machine() in ("x86_64", "AMD64")
    binding = {}
    nm = subprocess.run(["nm", "--defined-only", binary], capture_output=True, text=True, check=True).stdout
    for line in nm.splitlines():
        parts = line.split()
        if len(parts) == 3:
            binding[int(parts[0], 16)] = parts[1]
    dis = subprocess.run(["objdump", "-d", "--no-show-raw-insn", binary], capture_output=True, text=True, check=True).stdout
    found, wrong, name, address, uses = 0, [], None, 0, False

    def close():
        nonlocal found
        if not name or not uses:
            return
        found += 1
        kind = binding.get(address, "?")
        if (kind in "TW" and not name.endswith("_kernelsEv")) if x86 else kind in "WV":
            wrong.append((kind, name))

    for line in dis.splitlines():
        m = re.match(r"^([0-9a-f]+) <(.+)>:$", line)
        if m:
            close()
            name, address, uses = m.group(2), int(m.group(1), 16), False
        elif not uses:
            uses = ("%ymm" in line or "%zmm" in line) if x86 else bool(ARM_SET_INSTRUCTIONS.search(line))
    close()
    what = "ymm or zmm" if x86 else "a set's instructions above ARMv8.0"
    print(f"{found} functions use {what}; {len(wrong)} of them are shared with the other code")
    for kind, n in wrong:
        demangled = subprocess.run(["c++filt", n], capture_output=True, text=True).stdout.strip()
        print(f"  {kind} {demangled[:200]}")
    if x86 and found == 0:
        sys.exit("no function uses ymm or zmm, so the x86 sets are missing from the build")
    sys.exit(1 if wrong else 0)


main()
