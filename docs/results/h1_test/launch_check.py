"""ALERT lines for ended launches (logs/*.node with an 'end' line, Euler or local) whose runs lack summary.json, and
for logs with CUDA 'busy or unavailable' / Traceback. Prints each finding; the caller de-duplicates."""
import glob, json, os, re, sys
B = sys.argv[1]
P = json.load(open(os.path.join(B, "plan.json")))
for nf in glob.glob(os.path.join(B, "logs", "L*.node")) + glob.glob(os.path.join(B, "logs_local", "L*.node")):
    t = open(nf).read()
    if not re.search(r"^end ", t, re.M):
        continue
    i = int(re.search(r"L(\d+)", os.path.basename(nf)).group(1))
    js = P["launches"][i]["jobs"]
    miss = [j for j in js if not os.path.exists(os.path.join(B, "runs", j["config"], f"s{j['seed']}", "summary.json"))]
    host = re.search(r"host (\S+)", t).group(1)
    if miss:
        print(f"ALERT launch L{i:03d} ended on {host} with {len(miss)}/{len(js)} runs missing ({js[0]['config']})")
for lf in glob.glob(os.path.join(B, "logs", "L*p*.log")):
    s = open(lf, errors="ignore").read()
    if "busy or unavailable" in s or re.search(r"^Traceback \(most recent call last\)", s, re.M):
        print(f"ALERT {os.path.basename(lf)}: {'CUDA device busy/unavailable' if 'busy or unavailable' in s else 'Traceback'}")
