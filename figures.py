"""Figure for the README, drawn from the timings that timings.py writes.

timings   (a) wall time against the number of calls, for one server and for eight,
              with a line of constant time per call
          (b) speed-up over one server against the number of servers, for each
              matrix size, with the ideal line where n servers are n times as fast

Reads  results/timings.csv
Writes figures/timings.pdf and figures/timings.png
Run:   python figures.py
"""
import csv
from pathlib import Path

import numpy as np

import figstyle as fs

HERE = Path(__file__).resolve().parent
RESULTS, OUT = HERE / "results", HERE / "figures"
C_ONE, C_EIGHT = fs.INK, fs.ORANGE
SHAPES = ("o", "s", "^", "D")


def load():
    """seconds[size][servers] and calls[size] from the CSV."""
    seconds, calls = {}, {}
    with open(RESULTS / "timings.csv", newline="") as file:
        for row in csv.DictReader(file):
            size = int(row["size"])
            calls[size] = int(row["calls"])
            seconds.setdefault(size, {})[int(row["servers"])] = float(row["seconds"])
    return seconds, calls


def main():
    seconds, calls = load()
    sizes = sorted(seconds)
    servers = sorted(seconds[sizes[0]])
    n_calls = np.array([calls[size] for size in sizes])
    one = np.array([seconds[size][1] for size in sizes])
    eight = np.array([seconds[size][8] for size in sizes])
    per_call = float(np.median(np.concatenate([one, eight]) / np.tile(n_calls, 2)))

    fs.style()
    fig, (a, b) = fs.figure(fs.TEXT_WIDTH_MM, 58, ncols=2)

    line = np.array([6, 16000])
    a.plot(line, per_call * line, color=fs.RULE, lw=0.9, zorder=1)
    # The two series fall on top of each other, so the second is a cross drawn over the dot.
    a.plot(n_calls, one, ls="none", markersize=6.5, label="1 server", **fs.marker(C_ONE, "o"))
    a.plot(n_calls, eight, ls="none", marker="x", color=C_EIGHT, markersize=4.2,
           markeredgewidth=1.3, label="8 servers")
    a.text(1500, per_call * 1500 / 3.2, f"{per_call * 1e3:.2f} ms per call", fontsize=8.5,
           color=fs.MUTED, ha="left")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(6, 16000)
    a.set_ylim(0.003, 6)
    a.set_xticks([10, 100, 1000, 10000])
    fs.plain_log_axis(a.yaxis, [0.01, 0.1, 1])
    a.set_xlabel("Calls to the servers")
    a.set_ylabel("Wall time (s)")
    fs.legend(a, loc="upper left")

    b.plot([1, 8], [1, 8], color=fs.RULE, lw=0.9, ls="--", zorder=1)
    b.text(5.6, 7.0, "Ideal", fontsize=8.5, color=fs.MUTED, ha="right")
    for size, colour, shape in zip(sizes, fs.ordered(len(sizes)), SHAPES):
        speed_up = [seconds[size][1] / seconds[size][count] for count in servers]
        b.plot(servers, speed_up, lw=0.7, label=f"{size} × {size}",
               **fs.marker(colour, shape, filled=False))
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlim(0.85, 9.5)
    b.set_ylim(0.6, 9.5)
    fs.plain_log_axis(b.xaxis, servers)
    fs.plain_log_axis(b.yaxis, [1, 2, 4, 8])
    b.set_xlabel("Servers")
    b.set_ylabel("Speed-up over one server")
    fs.legend(b, loc="upper left", title="Matrix size", title_fontsize=8.5)

    fs.letters((a, b))
    fig.tight_layout(pad=0.4, w_pad=1.4)
    fs.save(fig, OUT / "timings")

    best = max(seconds[size][1] / seconds[size][count] for size in sizes for count in servers)
    print(f"timings: {per_call * 1e3:.2f} ms per call (median), largest speed-up {best:.2f}")


if __name__ == "__main__":
    main()
