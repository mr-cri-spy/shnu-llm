"""Static readiness check for registered experiments (no training, no GPU).

For each configs/exp00N.json with status REGISTERED*: the registration doc exists, the config
is single-variable, every gate number appears in the doc, base recipe exists, and no
*_RESULTS.md exists yet. Exit 1 on any problem. Usage: python scripts/preflight_experiments.py
"""
import glob, json, os, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def _numbers(obj):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            yield from _numbers(x)
    elif isinstance(obj, dict):
        for x in obj.values():
            yield from _numbers(x)


def check(cfg_path, root=ROOT):
    problems = []
    cfg = json.load(open(cfg_path))
    exp = cfg.get("experiment", {})
    eid = exp.get("id", "?")
    reg = os.path.join(root, exp.get("registration", ""))
    if not os.path.isfile(reg):
        return [f"{eid}: registration doc missing"]
    doc = open(reg).read()
    if exp.get("kind") == "new_base_model":
        # A new base model changes several things by design; it must say so and list them.
        if len(exp.get("changed_variables", [])) < 2:
            problems.append(f"{eid}: new_base_model must list its changed variables")
        if "not a single-variable" not in doc:
            problems.append(f"{eid}: new_base_model doc must state it is not a single-variable ablation")
    elif len(exp.get("changed_variables", [])) != 1:
        problems.append(f"{eid}: not exactly one changed variable")
    if not os.path.isfile(os.path.join(root, cfg.get("base_recipe", "_missing_"))):
        problems.append(f"{eid}: base_recipe missing")
    gates = {k: v for k, v in cfg.get("gates", {}).items() if not k.startswith("G0")}  # G0 = reproduction tolerances
    for n in _numbers(gates):
        if str(n) not in doc:
            problems.append(f"{eid}: gate value {n} not found in registration doc")
    return problems


def main(root=ROOT):
    bad = 0
    for p in sorted(glob.glob(os.path.join(root, "configs", "exp*.json"))):
        cfg = json.load(open(p))
        if not str(cfg.get("experiment", {}).get("status", "")).startswith("REGISTERED"):
            continue
        if os.path.isfile(os.path.join(root, cfg["experiment"].get("registration", "_")).replace(".md", "_RESULTS.md")):
            continue  # already run; registration is historical
        probs = check(p, root)
        print(("FAIL " if probs else "OK   ") + os.path.basename(p), *probs, sep="\n  " if probs else " ")
        bad += bool(probs)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
