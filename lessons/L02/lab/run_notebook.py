"""Runs a notebook's code cells in order in one namespace, like 'Restart & run all'. No Jupyter needed.

  python run_notebook.py lab-solution.ipynb              # CI: every model reply comes from the recordings
  LAB_RECORD=1 python run_notebook.py lab-solution.ipynb # make the recordings (real model, inside Docker)
  python run_notebook.py lab-starter.ipynb --until-todo  # the starter must run cleanly up to its first TODO

Exit code 0 only if every cell ran (or, with --until-todo, if the first failing cell is a TODO cell).
"""
import ast
import json
import os
import sys
import time
import types


def main():
    path = sys.argv[1]
    until_todo = "--until-todo" in sys.argv
    os.chdir(os.path.dirname(os.path.abspath(path)) or ".")
    sys.path.insert(0, os.getcwd())
    nb = json.load(open(os.path.basename(path), encoding="utf-8"))
    main_mod = types.ModuleType("__main__")
    sys.modules["__main__"] = main_mod
    ns = main_mod.__dict__
    n = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        n += 1
        src = "".join(cell["source"])
        print(f"\n===== cell {n} " + "=" * 50)
        print("\n".join("  >>> " + ln for ln in src.splitlines()[:3]) + ("\n  >>> ..." if src.count("\n") > 2 else ""))
        print("-" * 60)
        t0 = time.time()
        try:
            tree = ast.parse(src)
            last = tree.body[-1] if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            if last is not None:
                tree.body = tree.body[:-1]
            exec(compile(tree, f"<cell {n}>", "exec"), ns)
            if last is not None:
                value = eval(compile(ast.Expression(last.value), f"<cell {n}>", "eval"), ns)
                if value is not None:
                    print(repr(value))
        except Exception as exc:
            print(f"!! cell {n} raised {type(exc).__name__}: {exc}")
            if until_todo and "TODO" in src:
                print(f"\nOK: the starter runs cleanly up to its first TODO (cell {n}).")
                return 0
            import traceback
            traceback.print_exc()
            return 1
        print(f"({time.time() - t0:.1f} s)")
    if os.environ.get("LAB_RECORD"):
        import helpers
        helpers.save_recordings()
    if until_todo:
        print("!! the starter ran to the end without stopping at a TODO")
        return 1
    print(f"\nOK: all {n} code cells ran.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
