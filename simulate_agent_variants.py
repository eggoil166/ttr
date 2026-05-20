from __future__ import annotations

import argparse

from ttr.agent.experiment import default_variants, run_variants


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare quad-stack agent variants.")
    parser.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--max-pieces", type=int, default=180)
    parser.add_argument("--queue-len", type=int, default=260)
    args = parser.parse_args()

    trials, summaries = run_variants(
        default_variants(),
        args.seeds,
        queue_len=args.queue_len,
        max_pieces=args.max_pieces,
    )

    print("variant,seed,completed,lines,pieces,kappa,frames,quads")
    for trial in trials:
        print(
            f"{trial.variant},{trial.seed},{int(trial.completed)},"
            f"{trial.lines},{trial.pieces},{trial.kappa},{trial.frames},{trial.quads}"
        )

    print()
    print("summary,completed/trials,avg_lines,avg_pieces,avg_kappa,avg_frames,completed_avg_pieces,completed_avg_kappa,completed_avg_frames")
    for summary in summaries:
        cap = "" if summary.completed_avg_pieces is None else f"{summary.completed_avg_pieces:.1f}"
        cak = "" if summary.completed_avg_kappa is None else f"{summary.completed_avg_kappa:.1f}"
        caf = "" if summary.completed_avg_frames is None else f"{summary.completed_avg_frames:.1f}"
        print(
            f"{summary.variant},{summary.completed}/{summary.trials},"
            f"{summary.avg_lines:.1f},{summary.avg_pieces:.1f},"
            f"{summary.avg_kappa:.1f},{summary.avg_frames:.1f},"
            f"{cap},{cak},{caf}"
        )


if __name__ == "__main__":
    main()
