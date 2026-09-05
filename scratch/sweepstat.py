import re, glob, pathlib, collections
tot = collections.defaultdict(lambda: [0, 0])
for p in glob.glob("scratch/stageb/*-*.out.txt"):
    shape = pathlib.Path(p).name.split("-")[0]
    lines = [x for x in pathlib.Path(p).read_text().splitlines() if "stage B" in x]
    if not lines:
        continue
    m = re.search(r"(\d+)/\d+, (\d+) solved", lines[-1])
    if m:
        tot[shape][0] += int(m.group(1))
        tot[shape][1] += int(m.group(2))
for shape, (done, solved) in sorted(tot.items(), key=lambda kv: -kv[1][0]):
    print(f"  {shape}: {done}/5040  {solved} solved ({solved/done:.4f})")
