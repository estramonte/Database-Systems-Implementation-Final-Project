#!/usr/bin/env python3
"""Generates report/architecture.png: the actual implemented pipeline
(not the PDF's generic suggested architecture), traced from mmdb/engine.py
and mmdb/query/*.py."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

BOX_STYLE = dict(boxstyle="round,pad=0.4", linewidth=1.3)
COLORS = {
    "client": "#e8eef7", "query": "#fdf2e3", "catalog": "#e9f7ef", "storage": "#f3e9f7",
}


def box(ax, xy, w, h, text, color, fontsize=9.5, weight="normal"):
    x, y = xy
    patch = mpatches.FancyBboxPatch((x, y), w, h, facecolor=color, edgecolor="#333333", **BOX_STYLE)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, weight=weight,
             wrap=True)


def arrow(ax, p1, p2, label=None, style="-|>"):
    ax.annotate("", xy=p2, xytext=p1,
                arrowprops=dict(arrowstyle=style, color="#333333", lw=1.2))
    if label:
        mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
        ax.text(mx + 0.15, my, label, fontsize=7.5, color="#444444", style="italic")


def main() -> None:
    fig, ax = plt.subplots(figsize=(8.5, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 15.5)
    ax.axis("off")

    # Client
    box(ax, (3, 14.3), 4, 0.9, "python -m mmdb  (CLI / REPL)", COLORS["client"], weight="bold")

    # Lexer/Parser
    box(ax, (2.5, 12.7), 5, 0.9, "Lexer + Parser\nmmdb/query/{lexer,parser}.py -> AST", COLORS["query"])
    arrow(ax, (5, 14.3), (5, 13.6))

    # Planner
    box(ax, (2.5, 11.1), 5, 0.9,
        "Planner\nmmdb/query/planner.py\nauto-selects: scan | index | exact | ann |\nfilter_first | vector_first",
        COLORS["query"], fontsize=8.5)
    arrow(ax, (5, 12.7), (5, 12.0))

    # Executor
    box(ax, (2.5, 9.5), 5, 0.9, "Executor\nmmdb/query/executor.py", COLORS["query"])
    arrow(ax, (5, 11.1), (5, 10.4))

    # Split into metadata path and vector path
    box(ax, (0.3, 7.6), 4, 1.3,
               "Metadata path\nB+ trees (mmdb/btree/)\nobject_id  |  (taxon_group, timestamp)",
               COLORS["catalog"], fontsize=8.5)
    box(ax, (5.7, 7.6), 4, 1.3,
              "Vector path\nVectorStore (mmap f32) + exact cosine scan\nhnswlib ANN, configs A / B (mmdb/vectorsearch/)",
              COLORS["catalog"], fontsize=8.5)
    arrow(ax, (3.5, 9.5), (2.3, 8.9))
    arrow(ax, (6.5, 9.5), (7.7, 8.9))

    # Catalog
    box(ax, (2.5, 5.9), 5, 1.0, "Catalog\nmmdb/catalog.py\n(object_id <-> RID, value_counts, vector_slot bridge)",
              COLORS["catalog"], fontsize=8.5)
    arrow(ax, (2.3, 7.6), (4.3, 6.9))
    arrow(ax, (7.7, 7.6), (5.7, 6.9))

    # Buffer pool + heap file
    box(ax, (2.5, 4.1), 5, 1.1,
                  "Buffer Pool + Heap File\nmmdb/storage/{buffer_pool,heap_file,page}.py\n4KB slotted pages, LRU, write-back",
                  COLORS["storage"], fontsize=8.5)
    arrow(ax, (5, 5.9), (5, 5.2))

    # Disk
    box(ax, (0.3, 1.6), 9.4, 1.6,
               "Disk (data/)\ncatalog.heap  |  image.vec, audio.vec  |  object_id.btree, taxon_group_timestamp.btree\n"
               "ann_image_{A,B}.hnsw, ann_audio_{A,B}.hnsw  |  media/image/*.jpg, media/audio/*.{mp3,wav}",
               "#f6f6f6", fontsize=8)
    arrow(ax, (5, 4.1), (5, 3.2))
    # ANN indexes bypass the buffer pool entirely (hnswlib owns its own memory)
    arrow(ax, (7.7, 7.6), (8.5, 3.2), label="hnswlib ANN:\nbypasses buffer pool", style="-|>")

    ax.text(5, 0.6, "Embeddings and ANN graphs are hnswlib/numpy structures outside the buffer pool;\n"
                     "every other arrow in this diagram is a page request the buffer pool instruments.",
            ha="center", fontsize=8, style="italic", color="#555555")

    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "architecture.png"), dpi=200)
    print("wrote report/architecture.png")


if __name__ == "__main__":
    main()
