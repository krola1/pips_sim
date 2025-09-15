import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from engine import pip_grid, field_grid

def _heat(ax, arr, title, fmt):
    im = ax.imshow(arr, origin='upper')
    ax.set_title(title)
    ax.set_xticks(range(arr.shape[1]))
    ax.set_yticks(range(arr.shape[0]))
    ax.grid(which='both', linestyle=':', linewidth=0.5)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, format(arr[i, j], fmt), ha='center', va='center')
    return im

def _overlay_pips(ax, pips):
    if not pips: return
    ys = [r for r, _ in pips]
    xs = [c for _, c in pips]
    ax.scatter(xs, ys, s=120, marker='o', facecolors='none', edgecolors='k', linewidths=2)

def save_report(outdir, base, kernel, rows, cols, pips, fmt, threshold):
    os.makedirs(outdir, exist_ok=True)
    fg = field_grid(base, pips, kernel, rows, cols)
    mask = (fg > threshold).astype(float)
    pdf_path = os.path.join(outdir, 'report.pdf')
    with PdfPages(pdf_path) as pdf:
        fig1, ax1 = plt.subplots(figsize=(6, 6))
        _heat(ax1, pip_grid(pips, rows, cols), "Pip weights", fmt)
        _overlay_pips(ax1, pips)
        pdf.savefig(fig1); plt.close(fig1)
        fig2, ax2 = plt.subplots(figsize=(6, 6))
        _heat(ax2, fg, "Field (kernel ⨂ pips) + base", fmt)
        _overlay_pips(ax2, pips)
        pdf.savefig(fig2); plt.close(fig2)
        fig3, ax3 = plt.subplots(figsize=(6, 6))
        _heat(ax3, mask, f"Verdikart (field > {threshold})", ".0f")
        _overlay_pips(ax3, pips)
        pdf.savefig(fig3); plt.close(fig3)
    return pdf_path
