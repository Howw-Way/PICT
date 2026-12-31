"""Which cases fulfil COMPARISON_RULE.md? python3 lib/check_rule.py   (reads files only; the layout and the looks of videos and figures still have to be checked by eye)"""
import glob, json, os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cases"); ok = lambda f: os.path.exists(f) and os.path.getsize(f) > 0; total = done = 0
for d in sorted(os.listdir(ROOT)):
    p = os.path.join(ROOT, d); g = lambda s: glob.glob(os.path.join(p, "*" + s))
    names = sorted({os.path.basename(f)[:-len(s)] for s in ("_compare.mp4", "_alignment.json") for f in g(s)}) or [d]
    for n in names:
        f = os.path.join(p, n); miss = [t for t, e in (("animation", "_compare.mp4"), ("metrics figure", "_alignment.png"), ("statistical check", "_alignment.json")) if not ok(f + e)]; v = ""
        if ok(f + "_alignment.json"):
            j = json.load(open(f + "_alignment.json")); miss += j["rule_violations"]; v = "; ".join("%s: %s (%s)" % (k, o["verdict"], o["decided_by"]) for k, o in j["overall"].items())
            new = os.path.getmtime(f + "_alignment.json"); old = [x for x in glob.glob(p + "/pict*/*%s*.npz" % n) if os.path.getmtime(x) > new]; miss += ["check is older than " + os.path.basename(x) for x in old[:1]]
        if not any(ok(x) for x in g("_validation.png")): miss.append("independent reference figure")
        if not ok(os.path.join(p, "RESULTS.md")): miss.append("RESULTS.md")
        elif v and "ALIGNED" not in open(os.path.join(p, "RESULTS.md")).read(): miss.append("alignment table in RESULTS.md")
        total += 1; done += not miss; print("%-22s %-9s %s" % (n, "complete" if not miss else "OPEN", v) + ("\n" + 33*" " + "missing: " + ", ".join(miss) if miss else ""))
print("%d of %d complete" % (done, total))
