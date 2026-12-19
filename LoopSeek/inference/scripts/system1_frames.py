"""Frames System I explores on LVBench, from a finished run.

System I's exploration is cost.encoder_frames in results.jsonl: the distinct frames OneJev encoded during the search
of one question (overview grid + every window it opened). Also reported: evidence_frames (the frames it kept) and
answer_frames (the frames handed to System II). The run's manifest gives each video's duration, for frames per minute.

If the run covers only part of LVBench (1,549 questions), the table also gives an estimate for all of LVBench:
the run's mean per question times 1,549.

usage: python scripts/system1_frames.py runs/<run> [--manifest <jsonl>] [--full-n 1549]"""
import argparse
import json
import statistics
from pathlib import Path

LVBENCH_N = 1549


def jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def manifest_path(run):
    """The manifest a run used, from its summary.json (manifest dir + file under data/manifests); a merged shard run has
    no summary.json: then the LVBench manifest, if it is there."""
    man = Path(__file__).resolve().parents[1] / "data" / "manifests"
    if (run / "summary.json").is_file():
        s = json.loads((run / "summary.json").read_text())
        p = man / s.get("manifest", "") / s.get("file", "")
    else:
        p = man / "lvbench" / "lvbench.jsonl"
    return p if p.is_file() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--full-n", type=int, default=LVBENCH_N)
    a = ap.parse_args()

    rows = [r for r in jsonl(a.run / "results.jsonl")
            if r.get("status") == "ok" and str(r["sample_id"]).startswith("lvbench:")]
    if not rows:
        raise SystemExit(f"no finished LVBench questions in {a.run}/results.jsonl")
    mpath = a.manifest or manifest_path(a.run)
    dur = {m["sample_id"]: m["duration"] for m in jsonl(mpath)} if mpath else {}

    enc = [r["cost"]["encoder_frames"] for r in rows]
    evid = [r["cost"].get("evidence_frames", 0) for r in rows]
    ans = [r["cost"].get("answer_frames", r.get("n_answer_frames", 0)) for r in rows]
    per_min = [r["cost"]["encoder_frames"] / (dur[r["sample_id"]] / 60) for r in rows if dur.get(r["sample_id"])]
    videos = {r.get("group_key") for r in rows}

    def stat_row(name, xs):
        return (name, f"{sum(xs):,}", f"{statistics.mean(xs):.1f}", f"{statistics.median(xs):.0f}",
                f"{min(xs)}", f"{max(xs)}")

    table = [("", "total", "mean/q", "median/q", "min", "max"),
             stat_row("explored (encoded) frames", enc),
             stat_row("evidence frames kept", evid),
             stat_row("answer frames (System II)", ans)]
    if per_min:
        table.append(("explored frames / video min", "", f"{statistics.mean(per_min):.1f}",
                      f"{statistics.median(per_min):.1f}", f"{min(per_min):.1f}", f"{max(per_min):.1f}"))
    w = [max(len(r[i]) for r in table) for i in range(len(table[0]))]
    line = lambda r: "| " + " | ".join(c.ljust(w[i]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(r)) + " |"

    print(f"System I exploration on LVBench -- run {a.run.name}: {len(rows):,} questions, {len(videos)} videos")
    print(line(table[0]))
    print("|" + "|".join("-" * (x + 2) for x in w) + "|")
    for r in table[1:]:
        print(line(r))
    if len(rows) < a.full_n:
        print(f"\nThe run covers {len(rows):,} of {a.full_n:,} LVBench questions. Estimate for all of LVBench "
              f"(mean x {a.full_n:,}): ~{statistics.mean(enc) * a.full_n:,.0f} explored frames.")


if __name__ == "__main__":
    main()
