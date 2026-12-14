"""read-only version of euler_h1.validate_runs: same checks, nothing moved. -> invalid list per batch."""
import csv, glob, json, os, sys, zipfile
for root in sys.argv[1:]:
    bad, n = [], 0
    for d in sorted(glob.glob(os.path.join(root, "*", "s*"))):
        n += 1
        try:
            sm = json.load(open(os.path.join(d, "summary.json")))
            rc = json.load(open(os.path.join(d, "run_config.json")))
            k = sum(1 for _ in csv.DictReader(open(os.path.join(d, "attempts.csv"))))
            assert k == sm["n_attempts"] == rc["n_attempts"] == len(sm["results"]), "attempt count"
            assert zipfile.ZipFile(os.path.join(d, "traj.npz")).testzip() is None, "traj.npz"
        except Exception as e:  # noqa: BLE001
            bad.append((d, repr(e)[:120]))
    print(f"{root}: {n} runs, {len(bad)} invalid")
    for d, w in bad: print("  INVALID", d, w)
