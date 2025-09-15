import argparse
import os
import json
import numpy as np

import config as C
from rules import relax_positions
from report import save_report
from engine import field_grid   # brukes i print_full_report


def parse_args():
    p = argparse.ArgumentParser(description="Pips grid simulation (modular) with viz and tracing")
    p.add_argument('--rows', type=int, default=C.ROWS)
    p.add_argument('--cols', type=int, default=C.COLS)
    p.add_argument('--N', type=int, default=C.N_DROPS)
    p.add_argument('--epsilon', type=float, default=C.EPSILON_STAY)
    p.add_argument('--steps', type=int, default=C.MAX_STEPS)
    p.add_argument('--async', dest='async_update', action='store_true', default=C.ASYNC)
    p.add_argument('--seed', type=int, default=C.SEED)
    p.add_argument('--fmt', type=str, default=C.FMT)
    p.add_argument('--threshold', type=float, default=C.THRESHOLD)

    # Visualisering: lag GIF i out/
    p.add_argument('--viz', action='store_true',
                   help='Generate an animation (simulation.gif) from the simulation history')

    # Tracing: lag JSON med alle vurderinger/valg i out/
    p.add_argument('--trace', type=str, default=None,
                   help='Write JSON trace of all pip decisions (e.g. decisions_n5.json)')

    # Droppe-strategi
    p.add_argument('--drop-all-first', action='store_true',
                   help='Drop all pips at the center before relaxing.')
    return p.parse_args()


def center_for(rows, cols):
    return (rows // 2, cols // 2)


def print_full_report(rows, cols, positions, base, kernel):
    """
    Skriver ut ASCII-grid, FieldGrid, Kernel og BaseGrid til terminalen.
    """
    # ASCII-grid
    grid = [["." for _ in range(cols)] for _ in range(rows)]
    for r, c in positions:
        grid[r][c] = "O"
    print("\nASCII-grid:")
    for r in range(rows):
        print(f"{r:2d}: {' '.join(grid[r])}")

    # FieldGrid
    fg = field_grid(base, positions, kernel, rows, cols)
    print("\nFieldGrid (base + påvirkning):")
    for r in range(rows):
        line = " ".join(f"{fg[r,c]:6.1f}" for c in range(cols))
        print(f"{r:2d}: {line}")

    # Kernel
    print("\nKernel brukt i denne kjøringen:")
    for row in kernel:
        print("   ", [f"{val:4.2f}" for val in row])

    # BaseGrid
    print("\nBaseGrid brukt i denne kjøringen:")
    for r in range(base.shape[0]):
        print("   ", [f"{val:4.1f}" for val in base[r]])


def main():
    args = parse_args()

    # I/O
    outdir = os.path.join(os.getcwd(), 'out')
    os.makedirs(outdir, exist_ok=True)

    # Grunnlag
    rows, cols = args.rows, args.cols
    base = C.BASE_GRID.copy()
    if base.shape != (rows, cols):
        # Generer en enkel diamant-base hvis dimensjoner ikke matcher config
        base = np.zeros((rows, cols), dtype=float)
        for i in range(rows):
            for j in range(cols):
                base[i, j] = -abs(i - rows // 2) - abs(j - cols // 2)
    kernel = C.KERNEL.copy()
    center = C.CENTER if (rows, cols) == (7, 3) else center_for(rows, cols)

    # Historikk og sporingsbeholder
    history = [] if args.viz else None
    trace = [] if args.trace else None

    # Kjøring
    if args.drop_all_first:
        # Slipp alle pips i sentrum, og relakser én gang
        positions = [center] * args.N
        positions = relax_positions(
            positions,
            N=args.N,
            base=base,
            kernel=kernel,
            rows=rows,
            cols=cols,
            epsilon=args.epsilon,
            max_steps=args.steps,
            async_update=args.async_update,
            seed=args.seed,
            history=history,
            trace=trace,
        )
    else:
        # Sekvensielt: slipp én pip av gangen i sentrum og relakser
        positions = []
        for k in range(args.N):
            positions.append(center)
            positions = relax_positions(
                positions,
                N=len(positions),
                base=base,
                kernel=kernel,
                rows=rows,
                cols=cols,
                epsilon=args.epsilon,
                max_steps=args.steps,
                async_update=args.async_update,
                seed=args.seed,
                history=history,   # behold samme historikk for GIF
                trace=trace,       # samle alle beslutninger fortløpende
            )

    # Rapporter
    pdf_path = save_report(outdir, base, kernel, rows, cols, positions,
                           fmt=args.fmt, threshold=args.threshold)
    idx = [r * cols + c for (r, c) in positions]
    print("Final positions (r,c):", positions)
    print("Linear indices:", sorted(idx))
    print("PDF:", pdf_path)

    # GIF om ønsket
    if args.viz:
        from visualization import create_animation
        gif_path = create_animation(history, rows, cols, outdir)
        print("GIF:", gif_path)

    # TRACE om ønsket
    if args.trace:
        # Hvis brukeren ga filnavn uten .json, legg det gjerne til
        fname = os.path.basename(args.trace)
        if not fname.lower().endswith(".json"):
            fname += ".json"
        trace_path = os.path.join(outdir, fname)
        with open(trace_path, "w", encoding="utf-8") as f:
            json.dump(trace, f, ensure_ascii=False, indent=2)
        print("TRACE:", trace_path)

    # Terminal-rapport
    print_full_report(rows, cols, positions, base, kernel)


if __name__ == '__main__':
    main()
