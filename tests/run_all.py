#!/usr/bin/env python3
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = Path(__file__).resolve().parent

def find_f1ux():
    candidates = [
        ROOT / "build-wsl" / "bin" / "f1ux",
        ROOT / "build" / "bin" / "f1ux.exe",
        ROOT / "build" / "bin" / "f1ux",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    raise FileNotFoundError("f1ux binary not found")

F1UX = find_f1ux()

def run_cmd(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

def main():
    test_files = sorted(TESTS_DIR.glob("*.f1x"))
    if not test_files:
        print("No tests found!")
        return 1

    passed = 0
    failed = 0
    for tf in test_files:
        text = tf.read_text(encoding="utf-8")
        lines = text.splitlines()
        expect_fail = None
        expect_out = []
        extra_flags = []
        for l in lines:
            if l.startswith("# EXPECT_FAIL:"):
                expect_fail = l.split(":", 1)[1].strip()
            elif l.startswith("# EXPECT_OUT:"):
                expect_out.append(l.split(":", 1)[1].strip())
            elif l.startswith("# FLAGS:"):
                extra_flags.extend(l.split(":", 1)[1].strip().split())

        out_bin = f"/tmp/f1ux_test_{tf.stem}"
        cmd = [F1UX, "compile", str(tf), "-o", out_bin] + extra_flags
        res = run_cmd(cmd)

        if expect_fail:
            if res.returncode != 0 and expect_fail in res.stdout:
                print(f"[PASS] {tf.name} (expected failure: {expect_fail})")
                passed += 1
            else:
                print(f"[FAIL] {tf.name}: expected failure '{expect_fail}', got rc={res.returncode}\n{res.stdout}")
                failed += 1
            continue

        if res.returncode != 0:
            print(f"[FAIL] {tf.name}: compile failed (rc={res.returncode})\n{res.stdout}")
            failed += 1
            continue

        exe_path = tf.parent / "build" / ("windows-x64" if os.name == "nt" else "linux-x64") / tf.stem
        if os.name == "nt":
            exe_path = exe_path.with_suffix(".exe")
        if "--freestanding" in extra_flags and "-nostdlib" not in extra_flags:
            print(f"[PASS] {tf.name} (freestanding object)")
            passed += 1
            continue

        run_res = run_cmd([str(exe_path)])
        if run_res.returncode != 0:
            print(f"[FAIL] {tf.name}: runtime exited with {run_res.returncode}\n{run_res.stdout}")
            failed += 1
            continue

        ok = True
        for sub in expect_out:
            if sub not in run_res.stdout:
                print(f"[FAIL] {tf.name}: missing '{sub}' in output:\n{run_res.stdout}")
                ok = False
                break
        if ok:
            print(f"[PASS] {tf.name}")
            passed += 1
        else:
            failed += 1

    total = passed + failed
    print(f"\nSummary: {passed} / {total} PASSED")
    return 0 if failed == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
