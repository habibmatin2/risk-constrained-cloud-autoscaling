#!/usr/bin/env python3
"""apply_patches_v2.py - Rev.4 equal-budget / multi-seed patches (robust edition).

Run from the project ROOT (the folder containing run_all.py):
    python apply_patches_v2.py

v2 locates code by short distinctive substrings, line by line (immune to
trailing spaces / indent / wrapped copy-paste), prints everything it finds
and changes, and skips edits that are already applied. If any step fails,
paste the WHOLE output back to the chat.

Edits:
  run_all.py     R1 --seed argparse; R2/R3 train+ablation pass --seed;
                 R4 benchmarks pass --patience + --seed; R5 summary provenance
  benchmarks.py  B1 --patience/--seed argparse (parser name auto-detected);
                 B2 per-model seeds from --seed (seed=42 = old behavior);
                 B3 early stopping on val RMSE
  run_seeds.py   rewritten (v2 equal-budget driver)

Only ROOT copies are touched. Backups: *_pre_rev4_<timestamp>.py
"""
import py_compile, re, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN_ALL, BENCH, RUN_SEEDS = ROOT / "run_all.py", ROOT / "benchmarks.py", ROOT / "run_seeds.py"
applied, skipped, failed = [], [], []

def read(path):
    raw = None
    for enc in ("utf-8", "utf-8-sig", "cp1252"):
        try:
            with open(path, "r", encoding=enc, newline="") as f:
                raw = f.read()
            break
        except UnicodeDecodeError:
            continue
    if raw is None:
        raise SystemExit(f"[fatal] cannot decode {path.name}")
    crlf = "\r\n" in raw
    return raw.replace("\r\n", "\n"), enc, crlf

def write(path, text, enc, crlf):
    if crlf:
        text = text.replace("\n", "\r\n")
    with open(path, "w", encoding=enc, newline="") as f:
        f.write(text)

def indent_of(line):
    return line[:len(line) - len(line.lstrip())]

def show(tag, lines, lo, hi):
    print(f"  --- {tag}: context ---")
    for i in range(lo, min(hi, len(lines))):
        print(f"  {i+1:4d} | {lines[i]}")

def diag(lines, tokens, max_hits=14):
    print(f"  [diag] lines containing any of {tokens}:")
    hits = 0
    for i, ln in enumerate(lines):
        if any(t in ln for t in tokens):
            print(f"  {i+1:4d} | {ln}")
            hits += 1
            if hits >= max_hits:
                print("  [diag] ... truncated")
                break
    if hits == 0:
        print("  [diag] (none found)")

def find_block(lines, must_all, start=0):
    for i in range(start, len(lines)):
        if all(s in lines[i] for s in must_all):
            return i
    return -1

def block_end(lines, i, sentinel="manifest"):
    for j in range(i, min(i + 12, len(lines))):
        if sentinel in lines[j]:
            return j
    return min(i + 8, len(lines) - 1)

def patch_r1(lines):
    tag = "R1 run_all: --seed argparse"
    for ln in lines:
        if 'add_argument("--seed"' in ln:
            skipped.append(tag + " (already applied)")
            return lines, True
    i = find_block(lines, ['add_argument("--nhead"'])
    if i < 0:
        failed.append(tag + ": --nhead argparse line not found")
        diag(lines, ["add_argument", "nhead"])
        return lines, False
    m = re.search(r"(\w+)\.add_argument", lines[i])
    var = m.group(1) if m else "p"
    ind = indent_of(lines[i])
    ins = [f'{ind}{var}.add_argument("--seed", type=int, default=42,',
           f'{ind}               help="global seed passed to train/ablation/benchmarks (Rev.4 multi-seed)")']
    lines[i+1:i+1] = ins
    applied.append(tag)
    show(tag, lines, i, i + 4)
    return lines, True

def patch_calls(lines, tag, locator, after_token, items):
    """items: list of (presence_token, line_to_insert) - inserts missing ones
    after the after_token line, inside EVERY call block matching locator."""
    total = 0
    start = 0
    while True:
        i = find_block(lines, locator, start)
        if i < 0:
            break
        end = block_end(lines, i)
        ind = indent_of(lines[i])
        ins = [ind + ln for tok, ln in items
               if not any(tok in lines[k] for k in range(i, end + 1))]
        if not ins:
            skipped.append(f"{tag} (block at line {i+1}: already patched)")
            total += 1
            start = end + 1
            continue
        j = next((k for k in range(i, end + 1) if after_token in lines[k]), None)
        if j is None:
            failed.append(f"{tag}: '{after_token}' not found in block at line {i+1}")
            show(tag, lines, i, end + 2)
            start = end + 1
            continue
        lines[j+1:j+1] = ins
        applied.append(f"{tag} (block at line {i+1})")
        show(tag, lines, i, end + 2 + len(ins))
        total += 1
        start = end + 1 + len(ins)
    if total == 0:
        failed.append(f"{tag}: no call block matched locator {locator}")
        diag(lines, list(locator) + [after_token])
    return lines

def patch_r5(lines):
    tag = "R5 run_all: summary provenance"
    i = find_block(lines, ["summary = ", '"quick"'])
    if i < 0:
        failed.append(tag + ": summary line not found")
        diag(lines, ["summary"])
        return lines
    if '"seed"' in lines[i]:
        skipped.append(tag + " (already applied)")
        return lines
    ind = indent_of(lines[i])
    lines[i] = (ind + 'summary = {"quick": args.quick, "source": args.source, "k": args.k,'
                + '\n' + ind + '               "seed": args.seed, "epochs": args.epochs,'
                + '\n' + ind + '               "bench_epochs": args.bench_epochs, "patience": args.patience}')
    applied.append(tag)
    show(tag, lines, i, i + 3)
    return lines

def patch_b1(lines):
    tag = "B1 benchmarks: --patience/--seed argparse"
    for ln in lines:
        if 'add_argument("--patience"' in ln:
            skipped.append(tag + " (already applied)")
            return lines, True
    for i, ln in enumerate(lines):
        m = re.match(r"^([ \t]*)args\s*=\s*(\w+)\.parse_(?:known_)?args\(\)", ln)
        if m:
            ind, var = m.group(1), m.group(2)
            ins = [f'{ind}{var}.add_argument("--patience", type=int, default=0,',
                   f'{ind}                  help="early stopping on val RMSE; 0 = off (Rev.4 equal-budget)")',
                   f'{ind}{var}.add_argument("--seed", type=int, default=42,',
                   f'{ind}                  help="base seed; per-model seed = seed + (MODEL_SEEDS[name]-42)")']
            lines[i:i] = ins
            applied.append(tag + f" (parser var: {var})")
            show(tag, lines, i, i + 6)
            return lines, True
    failed.append(tag + ": 'args = <var>.parse_args()' line not found")
    diag(lines, ["parse_args", "add_argument"])
    return lines, False

def patch_b2(lines):
    tag = "B2 benchmarks: per-model seeds"
    i = find_block(lines, ["torch.manual_seed(MODEL_SEEDS"])
    if i < 0:
        failed.append(tag + ": torch.manual_seed(MODEL_SEEDS...) not found")
        diag(lines, ["manual_seed"])
        return lines
    if "args.seed" in lines[i]:
        skipped.append(tag + " (already applied)")
        return lines
    ind = indent_of(lines[i])
    lines[i] = ind + "torch.manual_seed(args.seed + MODEL_SEEDS.get(name, 42) - 42)"
    applied.append(tag)
    print(f"  --- {tag}: now -> {lines[i].strip()}")
    return lines

def patch_b3a(lines):
    tag = "B3a benchmarks: init best_epoch"
    i = find_block(lines, ['best_rmse, best_state = float("inf"), None'])
    if i < 0:
        failed.append(tag + ": init line not found")
        diag(lines, ["best_rmse"])
        return lines
    if "best_epoch" in lines[i]:
        skipped.append(tag + " (already applied)")
        return lines
    ind = indent_of(lines[i])
    lines[i] = ind + 'best_rmse, best_state, best_epoch = float("inf"), None, 0'
    applied.append(tag)
    return lines

def patch_b3b(lines):
    tag = "B3b benchmarks: track best_epoch"
    j = find_block(lines, ['best_rmse, best_state = val["RMSE"]'])
    if j < 1:
        failed.append(tag + ": best-val assignment not found")
        diag(lines, ["best_rmse, best_state"])
        return lines
    if "best_epoch = epoch" in lines[j] or "best_epoch = epoch" in lines[j - 1]:
        skipped.append(tag + " (already applied)")
        return lines
    if 'if val["RMSE"]' not in lines[j - 1]:
        failed.append(tag + f": line above {j+1} is not the if-statement")
        show(tag, lines, j - 3, j + 3)
        return lines
    ind = indent_of(lines[j])
    lines.insert(j, ind + "best_epoch = epoch")
    applied.append(tag)
    show(tag, lines, j - 2, j + 4)
    return lines

def patch_b3c(lines):
    tag = "B3c benchmarks: early-stop break"
    j = find_block(lines, ["MAPE={val['MAPE_%']"])
    if j < 0:
        failed.append(tag + ": per-epoch metric print not found")
        diag(lines, ["MAPE=", "val RMSE="])
        return lines
    if any("early-stop" in lines[k] for k in range(max(0, j - 1), min(j + 4, len(lines)))):
        skipped.append(tag + " (already applied)")
        return lines
    i = j
    while i > 0 and "print(" not in lines[i] and (j - i) < 4:
        i -= 1
    if "print(" not in lines[i]:
        failed.append(tag + ": start of the print statement not found")
        show(tag, lines, j - 3, j + 2)
        return lines
    ind_body = indent_of(lines[i])
    lines[j+1:j+1] = [ind_body + "if args.patience > 0 and epoch - best_epoch >= args.patience:",
                      ind_body + '    print(f"  [{name}] early-stop after {args.patience} epochs without val-RMSE gain")',
                      ind_body + "    break"]
    applied.append(tag)
    show(tag, lines, i, j + 5)
    return lines

SEEDS_SRC = r'''#!/usr/bin/env python3
"""run_seeds.py v2 - equal-budget multi-seed reruns (Rev.4 acceptance condition 2).

Calls run_all.py once per seed with a FRESH --out-root (no stale checkpoints),
equal epoch caps for the main model and every baseline, and ONE unified
early-stopping patience on val RMSE:
    --seed S --out-root outputs_seedS --epochs 300 --bench-epochs 300 --patience 10

Usage (PowerShell, from the project root):
    python run_seeds.py --seeds 42 123 777
Then paste seeds_summary.csv back to the chat.
"""
import argparse, json, shutil, statistics, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def run_seed(seed: int, args) -> int:
    out_root = ROOT / f"outputs_seed{seed}"
    if out_root.exists():
        print(f"[run_seeds] removing stale {out_root.name} for a clean seed run")
        shutil.rmtree(out_root)
    cmd = [sys.executable, str(ROOT / "run_all.py"),
           "--seed", str(seed), "--out-root", str(out_root),
           "--epochs", str(args.epochs), "--bench-epochs", str(args.bench_epochs),
           "--patience", str(args.patience),
           "--source", args.source]
    if args.data_dir:
        cmd += ["--data-dir", args.data_dir]
    print(f"\n{'='*72}\n>>> SEED {seed}\n>>> {' '.join(cmd)}\n{'='*72}")
    proc = subprocess.run(cmd)
    print(f"[run_seeds] seed {seed} exit={proc.returncode}")
    return proc.returncode

def aggregate(seeds):
    rows = {}
    for s in seeds:
        d = ROOT / f"outputs_seed{s}"
        if not d.exists():
            print(f"[run_seeds] {d} missing - seed {s} skipped in aggregation")
            continue
        for jf in d.rglob("*.json"):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            flat = {}
            def walk(prefix, obj):
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        walk(f"{prefix}{k}.", v)
                elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
                    flat[prefix[:-1]] = obj
            walk("", data)
            for k, v in flat.items():
                rows.setdefault(k, {})[s] = v
    lines = ["metric," + ",".join(f"seed{s}" for s in seeds) + ",mean,std"]
    for k in sorted(rows):
        vals = [rows[k][s] for s in seeds if s in rows[k]]
        if len(vals) >= 2:
            m, sd = statistics.mean(vals), statistics.stdev(vals)
            lines.append(f"{k}," + ",".join(str(rows[k].get(s, "")) for s in seeds)
                         + f",{m:.6g},{sd:.6g}")
    (ROOT / "seeds_summary.csv").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[run_seeds] wrote seeds_summary.csv ({len(lines)-1} scalar metrics)")
    for ln in lines[:60]:
        print("   ", ln)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777])
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--bench-epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--source", default="demo")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()
    for s in args.seeds:
        rc = run_seed(s, args)
        if rc != 0:
            print(f"[run_seeds] seed {s} FAILED - fix the error, then rerun the same command.")
            sys.exit(rc)
    aggregate(args.seeds)

if __name__ == "__main__":
    main()
'''

def main():
    print(f"[info] project root = {ROOT}")
    if not RUN_ALL.exists() or not BENCH.exists():
        raise SystemExit("[fatal] run_all.py / benchmarks.py not found next to this script - "
                         "save it in E:\\vscode\\cloude and run it THERE")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for p in (RUN_ALL, BENCH):
        bak = p.with_name(p.stem + f"_pre_rev4_{stamp}.py")
        shutil.copy2(p, bak)
        print(f"[backup] {p.name} -> {bak.name}")

    ra_text, enc_a, crlf_a = read(RUN_ALL); ORIG_A = (ra_text, enc_a, crlf_a)
    be_text, enc_b, crlf_b = read(BENCH);   ORIG_B = (be_text, enc_b, crlf_b)

    # ---- run_all.py ----
    lines = ra_text.split("\n")
    lines, r1ok = patch_r1(lines)
    if r1ok:
        lines = patch_calls(lines, "R2 run_all: train --seed",
                            ["train_wgangp.py", "train_dir"],
                            '"--patience"', [('"--seed"', '"--seed", str(args.seed),')])
        lines = patch_calls(lines, "R3 run_all: ablation --seed",
                            ["train_wgangp.py", "abl_dir"],
                            '"--patience"', [('"--seed"', '"--seed", str(args.seed),')])
        lines = patch_calls(lines, "R4 run_all: benchmarks --patience/--seed",
                            ['"benchmarks.py"'],
                            "str(args.bench_epochs)",
                            [('"--patience"', '"--patience", str(args.patience),'),
                             ('"--seed"', '"--seed", str(args.seed),')])
        lines = patch_r5(lines)
    else:
        failed.append("R2-R5 skipped: run_all.py --seed argparse (R1) missing")
    ra2 = "\n".join(lines)

    # ---- benchmarks.py ----
    lines = be_text.split("\n")
    lines, b1ok = patch_b1(lines)
    if b1ok:
        lines = patch_b2(lines)
    else:
        failed.append("B2 skipped: B1 (argparse) failed")
    lines = patch_b3a(lines)
    lines = patch_b3b(lines)
    if b1ok:
        lines = patch_b3c(lines)
    else:
        failed.append("B3c skipped: B1 (argparse) failed")
    be2 = "\n".join(lines)

    write(RUN_ALL, ra2, enc_a, crlf_a)
    write(BENCH, be2, enc_b, crlf_b)

    try:
        py_compile.compile(str(RUN_ALL), doraise=True)
        py_compile.compile(str(BENCH), doraise=True)
    except py_compile.PyCompileError as e:
        write(RUN_ALL, *ORIG_A); write(BENCH, *ORIG_B)
        print("\n[fatal] syntax error after patching -> BOTH FILES RESTORED. Error:")
        print(str(e))
        print("Paste this whole output back to the chat.")
        sys.exit(1)

    print(f"[verify] run_all.py --seed passthroughs = {ra2.count(chr(34)+'--seed'+chr(34)+', str(args.seed)')} (>=3 expected)")
    print(f"[verify] benchmarks.py has args.patience: {'args.patience' in be2} | best_epoch: {'best_epoch' in be2}")

    try:
        compile(SEEDS_SRC, "run_seeds.py", "exec")
        RUN_SEEDS.write_text(SEEDS_SRC, encoding="utf-8")
        applied.append("run_seeds.py written (v2 driver)")
    except SyntaxError as e:
        failed.append(f"run_seeds.py internal error: {e}")

    print("\n" + "=" * 72)
    for a in applied:
        print(f"  [applied] {a}")
    for s in skipped:
        print(f"  [skipped] {s}")
    for x in failed:
        print(f"  [FAILED ] {x}")
    print("=" * 72)
    if failed:
        print("[result] SOME STEPS FAILED - paste this WHOLE output back to the chat.")
        sys.exit(1)
    print("[result] ALL PATCHES OK. Next steps:")
    print("  1) python run_all.py --quick --out-root outputs_smoketest")
    print("     -> if clean: Remove-Item -Recurse -Force outputs_smoketest")
    print("  2) python run_seeds.py --seeds 42 123 777")
    print("     -> paste seeds_summary.csv back to the chat")
    print("  3) Bitbrains (second PowerShell window):")
    print("       python download_data.py")
    print("       Get-ChildItem .\\data")
    print("       python run_all.py --source bitbrains --data-dir data\\Bitbrains-fastStorage 2>&1 | Tee-Object -FilePath bitbrains_run.log")

if __name__ == "__main__":
    main()