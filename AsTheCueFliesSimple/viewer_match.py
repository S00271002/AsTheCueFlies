"""viewer_match.py - top-down (2D) matplotlib view of a fly-vs-fly 8-ball game.

Left: the table, all 16 balls (solids plain, stripes with a white band,
numbers on every ball), the aim line and the called pocket (red ring).

Right: the scoreboard, what just happened, and a bar chart of the active
fly's brain response to each option it was shown (downstream spikes; a
star marks any option that made MN9 fire). The option it took is the
highlighted bar.

Like viewer2d.py, the window is opened once and reused, and ball paths
come from pt.continuize() (only done when watching).
"""

import matplotlib.pyplot as plt
import numpy as np
import pooltool as pt
from matplotlib.patches import Circle, Rectangle

import scenario as sc

CLOTH, CUSHION = "#2e7d4f", "#6b3e1f"
FRAME_DT = 0.01
COLOURS = {"1": "#f2c200", "2": "#1f4fbf", "3": "#d22020", "4": "#5b2a86", "5": "#f07b14",
           "6": "#1d7a3a", "7": "#7a1f1f", "8": "#111111"}
for n in range(9, 16):
    COLOURS[str(n)] = COLOURS[str(n - 8)]
COLOURS["cue"] = "#f8f8f0"
FLY_COLOURS = {"Fly A": "#c0392b", "Fly B": "#2471a3"}


class MatchView2D:
    def __init__(self, speed=1.5):
        self.speed = max(speed, 0.1)
        self.closed = False
        plt.ion()
        self.fig = plt.figure(figsize=(12, 9.5))
        self.fig.canvas.manager.set_window_title("AsTheCueFlies - Fly vs Fly 8-ball")
        self.fig.canvas.mpl_connect("close_event", lambda e: setattr(self, "closed", True))

        # Table on the left, side panel on the right.
        self.ax = self.fig.add_axes([0.01, 0.02, 0.46, 0.96])
        self.panel = self.fig.add_axes([0.5, 0.52, 0.48, 0.46])
        self.bars = self.fig.add_axes([0.58, 0.06, 0.38, 0.40])
        self.panel.axis("off")

        ax, rail = self.ax, 0.06
        ax.add_patch(Rectangle((-rail, -rail), sc.WIDTH + 2 * rail, sc.LENGTH + 2 * rail,
                               color=CUSHION, zorder=0))
        ax.add_patch(Rectangle((0, 0), sc.WIDTH, sc.LENGTH, color=CLOTH, zorder=1))
        ax.plot([0, sc.WIDTH], [sc.LENGTH / 4] * 2, color="white", alpha=0.25, lw=1, zorder=2)
        for pocket in sc.TABLE.pockets.values():
            ax.add_patch(Circle(pocket.center[:2], pocket.radius, color="black", zorder=2))

        # Each ball: base disc, stripe band (stripes only), white number disc, number.
        self.parts = {}
        for bid, colour in COLOURS.items():
            striped = bid.isdigit() and int(bid) >= 9
            base = ax.add_patch(Circle((0, 0), sc.R, facecolor="white" if striped else colour,
                                       edgecolor="black", lw=0.6, zorder=5))
            band = None
            if striped:
                band = ax.add_patch(Rectangle((0, 0), 2 * sc.R, 1.2 * sc.R, facecolor=colour,
                                              lw=0, zorder=6))
                band.set_clip_path(base)
            dot = text = None
            if bid != "cue":
                dot = ax.add_patch(Circle((0, 0), 0.45 * sc.R, facecolor="white", lw=0, zorder=7))
                text = ax.text(0, 0, bid, ha="center", va="center", fontsize=5.5,
                               fontweight="bold", zorder=8)
            trail = ax.plot([], [], color=colour if bid != "8" else "#999999",
                            alpha=0.35, lw=1.2, zorder=3)[0]
            self.parts[bid] = (base, band, dot, text, trail)

        self.aim = ax.plot([], [], "--", color="white", alpha=0.75, lw=1, zorder=4)[0]
        self.called = ax.add_patch(Circle((0, 0), 0.075, fill=False, edgecolor="red", lw=2,
                                          zorder=4, visible=False))
        ax.set_aspect("equal")
        ax.set_xlim(-rail - 0.1, sc.WIDTH + rail + 0.1)
        ax.set_ylim(-rail - 0.05, sc.LENGTH + rail + 0.05)
        ax.axis("off")
        self.text = self.panel.text(0, 1, "", va="top", ha="left", fontsize=10,
                                    family="monospace", transform=self.panel.transAxes)
        self.banner = self.fig.text(0.24, 0.5, "", ha="center", va="center", fontsize=26,
                                    fontweight="bold", color="white", zorder=20,
                                    bbox=dict(facecolor="black", alpha=0.7, lw=0))
        self._pause(0.1)

    # -- window helpers ------------------------------------------------------
    def is_open(self):
        return not self.closed and plt.fignum_exists(self.fig.number)

    def _pause(self, s):
        if self.is_open():
            plt.pause(max(s, 0.001))

    def hold(self):
        """Keep the window up at the end until the user closes it."""
        plt.ioff()
        if self.is_open():
            plt.show()

    # -- drawing -------------------------------------------------------------
    def _place(self, bid, xy, visible):
        base, band, dot, text, _ = self.parts[bid]
        base.center = xy
        base.set_visible(visible)
        if band is not None:
            band.set_xy((xy[0] - sc.R, xy[1] - 0.6 * sc.R))
            band.set_clip_path(base)   # re-clip: matplotlib keeps the old circle position otherwise
            band.set_visible(visible)
        if dot is not None:
            dot.center = xy
            dot.set_visible(visible)
            text.set_position(xy)
            text.set_visible(visible)

    def _panel(self, d):
        names = d["names"]
        lines = [f"GAME {d['game']}   shot {d['shot']}", ""]
        for n in names:
            marker = ">" if n == d["fly"] else " "
            lines.append(f"{marker} {n:<6} {d['groups'][n]:<11} potted {d['score'].get(n, 0)}")
        lines += ["", f"{d['fly']}: {d['label']}"]
        if d["chosen"] is not None:
            lines.append(f"  shown {len(d['options'])} options, took the one its brain")
            lines.append(f"  fired hardest for: MN9 {d['mn9'][d['chosen']]}, "
                         f"downstream {d['downstream'][d['chosen']]} spikes")
        lines += [f"  speed {d['plan']['V0']:.1f} m/s", "",
                  f"Potted: {', '.join(d['potted']) or 'nothing'}", f"Result: {d['result']}"]
        self.text.set_text("\n".join(lines))
        self.text.set_color(FLY_COLOURS.get(d["fly"], "black"))

    def _bars(self, d):
        ax = self.bars
        ax.clear()
        if d["chosen"] is None:
            ax.set_title("The break (fixed shot, no brain decision)", fontsize=9)
            ax.axis("off")
            return
        ax.axis("on")
        labels = [("safety " if o["safety"] else "") + f"{o['ball']}->{o['pocket']}"
                  for o in d["options"]]
        y = np.arange(len(labels))
        colours = ["#bbbbbb"] * len(labels)
        colours[d["chosen"]] = FLY_COLOURS.get(d["fly"], "orange")
        ax.barh(y, d["downstream"], color=colours)
        for i, m in enumerate(d["mn9"]):
            if m > 0:
                ax.text(d["downstream"][i], i, f"  * MN9 {m}", va="center", fontsize=7)
        ax.set_yticks(y, labels, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("downstream spikes in 100 ms (excludes the stimulated water GRNs)",
                      fontsize=8)
        ax.set_title(f"{d['fly']}'s brain response to each option", fontsize=9)
        ax.tick_params(axis="x", labelsize=7)

    def show_shot(self, system, d):
        if not self.is_open():
            return
        self.banner.set_text("")
        self._panel(d)
        self._bars(d)

        cue = d["start_positions"][sc.CUE]
        plan = d["plan"]
        if plan["pocket"] is not None and plan["target"] in d["start_positions"]:
            ghost = sc.ghost_ball(d["start_positions"][plan["target"]], sc.POCKETS[plan["pocket"]])
            self.aim.set_data([cue[0], ghost[0]], [cue[1], ghost[1]])
            self.called.center = sc.POCKETS[plan["pocket"]]
            self.called.set_visible(True)
        else:
            self.aim.set_data([], [])
            self.called.set_visible(False)

        pt.continuize(system, dt=FRAME_DT, inplace=True)
        paths, states = {}, {}
        for bid, ball in system.balls.items():
            rvw, s, _ = ball.history_cts.vectorize()
            paths[bid], states[bid] = rvw[:, 0, :2], s
        n = min(len(p) for p in paths.values())
        for bid in self.parts:
            self.parts[bid][4].set_data([], [])

        step = max(1, int(round(self.speed / (30 * FRAME_DT))))
        for i in list(range(0, n, step)) + [n - 1]:
            if not self.is_open():
                return
            for bid in paths:
                self._place(bid, paths[bid][i], states[bid][i] != pt.constants.pocketed)
                # Trails only for balls that moved this shot.
                p = paths[bid][: i + 1]
                if np.ptp(p, axis=0).max() > 1e-4:
                    self.parts[bid][4].set_data(p[:, 0], p[:, 1])
            self._pause(step * FRAME_DT / self.speed)

        if d["game_over"]:
            self.banner.set_text(f"{d['winner'] or 'Nobody'} wins game {d['game']}!")
            self._pause(3.0)
        else:
            self._pause(0.8 / self.speed)
