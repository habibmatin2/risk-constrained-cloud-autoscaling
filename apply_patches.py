#!/usr/bin/env python3
"""apply_patches.py - Rev.4 equal-budget / multi-seed patches, one shot.

Run from the project ROOT (the folder containing run_all.py, i.e. E:\\vscode\\cloude):
    python apply_patches.py

Steps:
  1. snapshots run_all.py / benchmarks.py in memory + .bak files on disk
  2. patches run_all.py    R1..R5: --seed argparse, pass-through to
       train_wgangp.py (train + ablation) and benchmarks.py (+ --patience),
       summary provenance
  3. patches benchmarks.py B1..B3: --patience/--seed argparse (parser name
       auto-detected), per-model seeds derived from --seed, early stopping
       on val RMSE (same rule as train_wgangp.py)
  4. writes run_seeds.py (v2 equal-budget multi-seed driver)
  5. py_compile check; auto-restores run_all.py / benchmarks.py on failure

Only ROOT copies are touched - duplicates in cloude\\cloude\\ and
cloud-forecast-wgan\\ are NOT modified. Safe to re-run (applied patches skip).
"""
import py_compile, re, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN_ALL, BENCH, RUN_SEEDS = ROOT / "run_all.py", ROOT / "benchmarks.py", ROOT / "run_seeds.py"
applied, skipped, failed = [], [], []
FILES, ORIG = {}, {}   # path -> (text, enc, crlf)

def load(path):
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

def save(path, bundle):
    text, enc, crlf = bundle
    if crlf:
        text = text.replace("\n", "\r\n")
    with open(path, "w", encoding=enc, newline="") as f:
        f.write(text)

def patch(path, tag, find, repl):
    text, enc, crlf = FILES[path]
    if find not in text:
        if repl in text:
            skipped.append(f"{path.name}:{tag} (already applied)")
            return
        failed.append(f"{path.name}:{tag}: anchor NOT found - NOT patched")
        return
    n = text.count(find)
    if n != 1:
        failed.append(f"{path.name}:{tag}: anchor found {n}x (need exactly 1) - NOT patched")
        return
    FILES[path] = (text.replace(find, repl), enc, crlf)
    applied.append(f"{path.name}:{tag}")

def patch_b1():
    text, enc, crlf = FILES[BENCH]
    marker = 'help="early stopping on val RMSE; 0 = off (Rev.4 equal-budget)"'
    if marker in text:
        skipped.append("benchmarks.py:B1 (already applied)")
        return
    m = re.search(r"^(?P<ind>[ \t]*)args\s*=\s*(?P<var>\w+)\.parse_(?:known_)?args\(\)[ \t]*$",
                  text, re.M)
    if not m:
        failed.append("benchmarks.py:B1: 'args = <var>.parse_args()' line not found - NOT patched")
        return
    var, ind = m.group("var"), m.group("ind")
    ins = (f'{ind}{var}.add_argument("--patience", type=int, default=0,\n'
           f'{ind}                  help="early stopping on val RMSE; 0 = off (Rev.4 equal-budget)")\n'
           f'{ind}{var}.add_argument("--seed", type=int, default=42,\n'
           f'{ind}                  help="base seed; per-model seed = seed + (MODEL_SEEDS[name]-42)")\n')
    FILES[BENCH] = (text[:m.start()] + ins + text[m.start():], enc, crlf)
    applied.append(f"benchmarks.py:B1 (parser var: {var})")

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
    if not RUN_ALL.exists() or not BENCH.exists():
        raise SystemExit("[fatal] run_all.py / benchmarks.py not found next to apply_patches.py\n"
                         "        put this script in the project ROOT (E:\\vscode\\cloude) and re-run")
    if not (ROOT / "train_wgangp.py").exists():
        print("[warn] train_wgangp.py not found here - are you sure this is the project root?")
    print(f"[info] patching ONLY these root copies:\n       {RUN_ALL}\n       {BENCH}")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    for p in (RUN_ALL, BENCH):
        bak = p.with_name(p.stem + f"_pre_rev4_{stamp}{p.suffix}")
        shutil.copy2(p, bak)
        print(f"[backup] {p.name} -> {bak.name}")

    FILES[RUN_ALL] = load(RUN_ALL); ORIG[RUN_ALL] = FILES[RUN_ALL]
    FILES[BENCH] = load(BENCH);     ORIG[BENCH] = FILES[BENCH]

    # ---- run_all.py ------------------------------------------------------
    patch(RUN_ALL, "R1:argparse --seed",
          'p.add_argument("--nhead", type=int, default=8, choices=[4, 8])',
          'p.add_argument("--nhead", type=int, default=8, choices=[4, 8])\n'
          '    p.add_argument("--seed", type=int, default=42,\n'
          '                   help="global seed passed to train/ablation/benchmarks (Rev.4 multi-seed)")')
    patch(RUN_ALL, "R2:train --seed",
          'run([PY, "train_wgangp.py", "--data-dir", data_dir, "--out-dir", train_dir,\n'
          '             "--epochs", str(args.epochs), "--patience", str(args.patience),\n'
          '             "--device", args.device,',
          'run([PY, "train_wgangp.py", "--data-dir", data_dir, "--out-dir", train_dir,\n'
          '             "--epochs", str(args.epochs), "--patience", str(args.patience),\n'
          '             "--seed", str(args.seed), "--device", args.device,')
    patch(RUN_ALL, "R3:ablation --seed",
          'run([PY, "train_wgangp.py", "--data-dir", data_dir, "--out-dir", abl_dir,\n'
          '             "--epochs", str(args.epochs), "--patience", str(args.patience),\n'
          '             "--device", args.device,',
          'run([PY, "train_wgangp.py", "--data-dir", data_dir, "--out-dir", abl_dir,\n'
          '             "--epochs", str(args.epochs), "--patience", str(args.patience),\n'
          '             "--seed", str(args.seed), "--device", args.device,')
    patch(RUN_ALL, "R4:benchmarks --patience/--seed",
          '"--epochs", str(args.bench_epochs), "--device", args.device,',
          '"--epochs", str(args.bench_epochs), "--patience", str(args.patience),\n'
          '             "--seed", str(args.seed), "--device", args.device,')
    patch(RUN_ALL, "R5:summary provenance",
          'summary = {"quick": args.quick, "source": args.source, "k": args.k}',
          'summary = {"quick": args.quick, "source": args.source, "k": args.k, "seed": args.seed,\n'
          '               "epochs": args.epochs, "bench_epochs": args.bench_epochs,\n'
          '               "patience": args.patience}')

    # ---- benchmarks.py ---------------------------------------------------
    patch_b1()
    patch(BENCH, "B2:per-model seeds",
          'torch.manual_seed(MODEL_SEEDS.get(name, 42))',
          'torch.manual_seed(args.seed + MODEL_SEEDS.get(name, 42) - 42)')
    patch(BENCH, "B3a:init best_epoch",
          'best_rmse, best_state = float("inf"), None',
          'best_rmse, best_state, best_epoch = float("inf"), None, 0')
    patch(BENCH, "B3b:track best_epoch",
          'if val["RMSE"] < best_rmse:\n'
          '                best_rmse, best_state = val["RMSE"], {k: v.detach().cpu().clone()',
          'if val["RMSE"] < best_rmse:\n'
          '                best_epoch = epoch\n'
          '                best_rmse, best_state = val["RMSE"], {k: v.detach().cpu().clone()')
    patch(BENCH, "B3c:early-stop break",
          'print(f"  [{name} epoch {epoch:3d}] loss={tot/max(nb,1):8.5f} | "\n'
          '                  f"val RMSE={val[\'RMSE\']:8.4f} MAPE={val[\'MAPE_%\']:6.2f}%{mark}")',
          'print(f"  [{name} epoch {epoch:3d}] loss={tot/max(nb,1):8.5f} | "\n'
          '                  f"val RMSE={val[\'RMSE\']:8.4f} MAPE={val[\'MAPE_%\']:6.2f}%{mark}")\n'
          '            if args.patience > 0 and epoch - best_epoch >= args.patience:\n'
          '                print(f"  [{name}] early-stop after {args.patience} epochs without val-RMSE gain")\n'
          '                break')

    save(RUN_ALL, FILES[RUN_ALL]); save(BENCH, FILES[BENCH])

    try:
        py_compile.compile(str(RUN_ALL), doraise=True)
        py_compile.compile(str(BENCH), doraise=True)
    except py_compile.PyCompileError as e:
        save(RUN_ALL, ORIG[RUN_ALL]); save(BENCH, ORIG[BENCH])
        print("\n[fatal] syntax error after patching - BOTH FILES RESTORED from originals")
        print(str(e))
        print("Paste this whole output back to the chat.")
        sys.exit(1)

    try:
        compile(SEEDS_SRC, "run_seeds.py", "exec")
        RUN_SEEDS.write_text(SEEDS_SRC, encoding="utf-8")
        applied.append("run_seeds.py:written (v2)")
    except SyntaxError as e:
        failed.append(f"run_seeds.py: internal syntax bug: {e}")

    print("\n" + "=" * 70)
    for a in applied:
        print(f"  [applied] {a}")
    for s in skipped:
        print(f"  [skipped] {s}")
    for x in failed:
        print(f"  [FAILED ] {x}")
    print("=" * 70)
    if failed:
        print("[result] SOME PATCHES FAILED - paste this whole output back to the chat.")
        sys.exit(1)
    print("[result] ALL PATCHES OK. Next steps:")
    print("  1) python run_all.py --quick --out-root outputs_smoketest   (few minutes, wiring test)")
    print("     -> if it finishes cleanly: Remove-Item -Recurse -Force outputs_smoketest")
    print("  2) python run_seeds.py --seeds 42 123 777                   (equal-budget, takes hours)")
    print("     -> paste seeds_summary.csv back to the chat")
    print("  3) Bitbrains in a second PowerShell window:")
    print("       python download_data.py")
    print("       Get-ChildItem .\\data")
    print("       python run_all.py --source bitbrains --data-dir data\\Bitbrains-fastStorage 2>&1 | Tee-Object -FilePath bitbrains_run.log")

if __name__ == "__main__":
    main()