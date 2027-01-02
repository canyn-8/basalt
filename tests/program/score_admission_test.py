#!/usr/bin/env python3
"""Check score admission, row formats and isolation of the unseen continuation from prompt lookup.

    score_admission_test.py ENGINE MODEL.basalt [ENGINE ARGS...]
"""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def stream(prefix):
    return ",".join(map(str, [prefix] * 65 + [2222] * 63))


def check(proc, rows):
    # Same positions and targets, different prefixes. Neither output format could disambiguate the requests.
    for slots in ((1, 2), (0, 1)):
        for width in (1, 2, 3):
            for top in (0, 1):
                for i, slot in enumerate(slots):
                    proc.stdin.write(f"BGEN {slot} 63 score=64 score_top={top} ppl_t={width} {stream(101 + i)}\n")
                proc.stdin.flush()
                for _ in slots:
                    reply = proc.stdout.readline().strip()
                    if reply != "ERR score: score=N needs a solo request":
                        raise RuntimeError(f"{slots=} {width=} {top=}: {reply!r}")
    if rows.exists() and rows.stat().st_size:
        raise RuntimeError("rejected streams wrote rows")

    # Both solo encodings must still have exactly the original position and target fields.
    start = 0
    for top in (1, 0):
        proc.stdin.write(f"GEN 1 score=64 score_top={top} ppl_t=3 {stream(101)}\n")
        proc.stdin.flush()
        for line in proc.stdout:
            if line.startswith("ERR"):
                raise RuntimeError(line)
            if line.startswith("DONE"):
                break
        else:
            raise RuntimeError("engine exited during solo scoring")
        with rows.open("rb") as f:
            f.seek(start)
            data = f.read()
            start = f.tell()
        if top:
            lines = [line.split() for line in data.splitlines()]
            if any(len(fields) != 5 for fields in lines):
                raise RuntimeError("changed solo text format")
            got = [(int(fields[0]), int(fields[1])) for fields in lines]
        else:
            stride, extra = divmod(len(data), 63)
            if extra or stride <= 12 or stride % 4:
                raise RuntimeError("invalid binary row size")
            got = [struct.unpack_from("=qi", data, i * stride) for i in range(63)]
        if got != [(pos, 2222) for pos in range(64, 127)]:
            raise RuntimeError(f"wrong solo rows for {top=}")


def check_forced_lookup(proc, rows):
    # Every trigram is unique. A lookup can only copy the reply if the unconsumed stream leaked into history.
    prompt = list(range(100, 165))
    reply = [(i * 7919) % 30000 + 500 for i in range(128)]
    size = rows.stat().st_size
    ids = ",".join(map(str, prompt + reply))
    # The gate must still validate the continuation before it leaves the prompt.
    proc.stdin.write(f"GEN 129 score=64 ppl_score=0 {ids},2147483647\n")
    proc.stdin.flush()
    reply_line = next((line.strip() for line in proc.stdout if line.startswith(("ERR", "T ", "DONE"))), "")
    if reply_line != "ERR score: a token outside the vocabulary":
        raise RuntimeError(f"invalid score continuation was not rejected: {reply_line!r}")
    proc.stdin.write(f"GEN 128 score=64 ppl_force=1 ppl_score=0 {ids}\n")
    proc.stdin.flush()
    tokens = []
    for line in proc.stdout:
        if line.startswith("ERR"):
            raise RuntimeError(line)
        if line.startswith("T "):
            tokens.append(int(line.split()[1]))
        if line.startswith("DONE "):
            if tokens != reply or rows.stat().st_size != size:
                raise RuntimeError("forced scoring changed the reference or wrote rows")
            accepted, offered = map(int, line.split()[6:8])
            if offered and accepted == offered:
                raise RuntimeError(f"drafts copied the unseen score stream ({accepted}/{offered})")
            return
    raise RuntimeError("engine exited during forced scoring")


def main(engine, model, *args):
    with tempfile.TemporaryDirectory() as directory:
        rows = Path(directory) / "scores"
        cmd = [engine, "--serve", "--model", model, *args, "--max-running", "3", "--prompt-cache", "0",
               "--suffix-draft", "3", "--ppl-out", str(rows)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
            try:
                for line in proc.stdout:
                    if line.startswith("READY"):
                        break
                else:
                    raise RuntimeError("engine exited before READY")
                check(proc, rows)
                check_forced_lookup(proc, rows)
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                if proc.wait(timeout=60):
                    raise RuntimeError("engine exit failed")
            finally:
                if proc.poll() is None:
                    proc.kill()
    print("score admission and solo rows ok")


if __name__ == "__main__":
    main(*sys.argv[1:])
