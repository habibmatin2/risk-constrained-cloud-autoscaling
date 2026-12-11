# -*- coding: utf-8 -*-
"""Stage 0 - environment check.

Verifies Python version, required packages, CPU/CPU+GPU torch and creates the
outputs/ directory skeleton. Safe to run any number of times.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import force_utf8, project_root, ensure_dirs, resolve_device  # noqa: E402

force_utf8()

OK = "[OK]"
FAIL = "[FAIL]"

checks = []


def check(name, fn):
    try:
        msg = fn()
        checks.append((name, True, msg or ""))
    except Exception as e:
        checks.append((name, False, f"{e}"))


def py_version():
    assert sys.version_info >= (3, 9), "Python 3.9+ required, found " + sys.version.split()[0]
    return sys.version.split()[0]


def _pkg(mod, minver=None):
    def run():
        m = __import__(mod)
        v = getattr(m, "__version__", "?")
        if minver:
            parts = (v.split(".")[: len(minver.split("."))])
            have = int(parts[0] or 0), int(parts[1] if len(parts) > 1 else 0)
            want = tuple(int(x) for x in minver.split("."))
            assert have >= want, f"{mod}>={minver} required, found {v}"
        return v
    return run


def torch_ok():
    import torch

    dev = resolve_device("auto")
    x = torch.randn(8, 8, device=dev)
    assert float((x @ x).sum()) == float((x @ x).sum())  # sanity: no NaN
    return f"{torch.__version__} (device={dev})"


def dirs_ok():
    out = ensure_dirs(project_root() / "outputs")
    return str(out)


def main():
    print("=" * 62)
    print("بررسی محیط اجرا — پروژه مقاله درس رایانش ابری")
    print("(WGAN-GP Transformer + Autoscaling)")
    print("=" * 62)
    check("Python >= 3.9", py_version)
    check("numpy", _pkg("numpy", "1.24"))
    check("pandas", _pkg("pandas", "1.5"))
    check("matplotlib", _pkg("matplotlib", "3.7"))
    check("torch (CPU/CUDA)", torch_ok)
    check("outputs/ directories", dirs_ok)

    all_ok = True
    for name, ok, msg in checks:
        tag = OK if ok else FAIL
        print(f" {tag} {name:<24} {msg}")
        all_ok = all_ok and ok

    print("-" * 62)
    if all_ok:
        print("محیط آماده است. اجرای سریع:  python run_all.py --quick")
        print("اجرای کامل:                  python run_all.py --epochs 300")
        return 0
    print("برخی موارد ناقص است. نمونه نصب:")
    print("   pip install numpy pandas matplotlib torch")
    return 1


if __name__ == "__main__":
    sys.exit(main())
