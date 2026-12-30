"""Leader lines and open triangle pointers for figure-coordinate callouts.

Coordinates are supplied in physical inches from the lower-left of the
figure.  Lines are added as figure artists so they survive tight-bbox export.
This is the compact registered-template surface used by preview figures.
"""
from __future__ import annotations

import math

from matplotlib.lines import Line2D


def leader_line(fig, start, end, *, color='black', linewidth=0.8, alpha=1.0,
                rad=0.0, arrow=False, start_dot=0.0, end_dot=0.0,
                zorder=30, start_arrow=False, start_arrow_length=0.10,
                start_arrow_halfheight=0.055, start_arrow_linewidth=0.9,
                start_arrow_angle=180.0, start_arrow_base=True, **kwargs):
    """Draw a straight leader from ``start`` to ``end`` in figure inches.

    With ``start_arrow=True`` an open triangular arrowhead sits at ``start``
    and points in ``start_arrow_angle``; the shaft begins at its tip.  The
    caller may suppress the base when an existing axis spine forms that side.
    """
    width, height = fig.get_size_inches()
    sx, sy = float(start[0]), float(start[1])
    ex, ey = float(end[0]), float(end[1])

    def xy(x, y):
        return x / float(width), y / float(height)

    artists = []
    if start_arrow:
        theta = math.radians(float(start_arrow_angle))
        ux, uy = math.cos(theta), math.sin(theta)
        length = float(start_arrow_length)
        half = float(start_arrow_halfheight)
        tip = (sx + length * ux, sy + length * uy)
        px, py = -uy, ux
        b1 = (sx + half * px, sy + half * py)
        b2 = (sx - half * px, sy - half * py)
        outline = Line2D([xy(*b1)[0], xy(*tip)[0], xy(*b2)[0]],
                         [xy(*b1)[1], xy(*tip)[1], xy(*b2)[1]],
                         transform=fig.transFigure, color=color,
                         linewidth=start_arrow_linewidth, alpha=alpha,
                         solid_capstyle='round', solid_joinstyle='miter',
                         zorder=zorder, clip_on=False)
        if start_arrow_base:
            outline.set_xdata(outline.get_xdata() + [xy(*b1)[0]])
            outline.set_ydata(outline.get_ydata() + [xy(*b1)[1]])
        fig.add_artist(outline)
        artists.append(outline)
        sx, sy = tip

    shaft = Line2D([xy(sx, sy)[0], xy(ex, ey)[0]],
                   [xy(sx, sy)[1], xy(ex, ey)[1]],
                   transform=fig.transFigure, color=color, linewidth=linewidth,
                   alpha=alpha, solid_capstyle='round', zorder=zorder,
                   clip_on=False)
    fig.add_artist(shaft)
    artists.append(shaft)
    return artists[0] if len(artists) == 1 else artists
