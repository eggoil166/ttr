"""Read probe_any_residue's log and split the second PC every way that matters.

Three populations, kept apart on purpose: block landings, PCO landings, and the
blended rate weighted by how often each family actually lands. A blended number
alone would hide the effect; a block number alone would overstate what shipping
it is worth.

And one split found rather than looked for: a block landing can carry TWO Ts --
the one the block withheld, plus bag 2's, if that fell in the tail -- which a
PCO landing never can, because the PCO residue must place its T. Whether two is
better than one is a different question from whether one is better than none.
"""
import collections
import re
import sys


def main():
    paths = sys.argv[1:] or [
        "scratch/blocklanding.out.txt", "scratch/blocklanding2.out.txt"
    ]
    line = re.compile(
        r"^\[(\d+)/\d+\] (\S+) leftovers=(\S+) \((\S+)\) plans=(\d+) "
        r"cleared=(True|False)"
    )
    rows = []
    for path in paths:
        try:
            handle = open(path, encoding="utf-8")
        except OSError:
            continue
        with handle:
            for text in handle:
                match = line.match(text)
                if match:
                    _i, combination, leftovers, _b, _p, cleared = match.groups()
                    rows.append((combination, leftovers, cleared == "True"))
    if not rows:
        print("no landings yet")
        return 0

    def rate(subset):
        if not subset:
            return "     -    "
        hits = sum(1 for _c, _l, ok in subset if ok)
        return f"{hits:3d}/{len(subset):-3d} = {hits / len(subset):.3f}"

    block = [r for r in rows if r[0] == "block"]
    pco = [r for r in rows if r[0] != "block"]
    print(f"landings {len(rows)}  (block {len(block)}, pco {len(pco)})")
    if block and pco:
        import math

        b = sum(1 for r in block if r[2]) / len(block)
        p_ = sum(1 for r in pco if r[2]) / len(pco)
        se = math.sqrt(b * (1 - b) / len(block) + p_ * (1 - p_) / len(pco))
        print(f"  block - pco = {b - p_:+.3f}, SE {se:.3f}, "
              f"z {(b - p_) / se if se else 0:+.2f}")
    print(f"  block landings : {rate(block)}")
    print(f"  pco landings   : {rate(pco)}")
    print(f"  blended sample : {rate(rows)}")
    # Weighted by how often each family actually lands, which is what a build
    # decision turns on: attributed orderings times that family's stage-2 rate.
    share = 1160 * 0.8857 / (5040 * 0.690618858654573)
    if block and pco:
        b = sum(1 for r in block if r[2]) / len(block)
        p = sum(1 for r in pco if r[2]) / len(pco)
        print(f"  blended (weighted, block lands {share:.3f} of the time): "
              f"{share * b + (1 - share) * p:.3f}")

    # leftovers[0] is the landing hold: the probe builds the string as
    # hold + current + preview[:2].
    print("")
    print("what is in the buffer at the landing:")
    for family, subset in (("block", block), ("pco", pco)):
        holds = collections.Counter(row[1][0] for row in subset)
        total = sum(holds.values()) or 1
        print(f"  {family:5s} " + "  ".join(
            f"{piece} {count / total:.2f}"
            for piece, count in holds.most_common()
        ))
    print("  (the PCO families withhold an I, Z, S or O and often still hold "
          "it at the landing; the block withholds a T and mostly spends it)")

    print("")
    print("exactly one T is the useful case; two is not twice as good:")
    for family, subset in (("block", block), ("pco", pco)):
        one = [r for r in subset if r[1].count('T') == 1]
        rest = [r for r in subset if r[1].count('T') != 1]
        n = len(subset) or 1
        print(f"  {family:5s} exactly one T on {len(one) / n:.2f} of landings: {rate(one)}")
        print(f"        none or two          {len(rest) / n:.2f}: {rate(rest)}")

    print("\nby how many Ts the four leftovers carry:")
    for family, subset in (("block", block), ("pco", pco)):
        counts = collections.defaultdict(list)
        for row in subset:
            counts[row[1].count("T")].append(row)
        for ts in sorted(counts):
            print(f"  {family:5s} {ts} T: {rate(counts[ts])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
