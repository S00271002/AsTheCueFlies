"""viewer2d.py - a simple top-down (2D) view of each shot, drawn with matplotlib.

This is the default viewer for `python run.py --watch`. (Add `--3d` to use
pooltool's 3D viewer instead.)

WHAT YOU SEE
    * The table from above: green cloth, brown cushions, black pockets.
    * The cue ball (white), ball 1 (yellow) and ball 2 (blue), moving.
    * A dashed line from the cue ball to the "ghost ball": where the cue
      ball is aimed.
    * The called pocket, ringed in red.
    * A faint trail behind every ball.
    * Text above the table: the shot number, which ball the fly chose and
      how sure it was, what happened, the reward, and the success rate.

WHY IT IS QUICK TO DRAW
    The window is opened once and reused for every shot; only the ball
    positions and the text change between frames. Matplotlib's interactive
    mode (plt.ion) lets the training loop keep running while the window
    stays open.

WHERE THE BALL PATHS COME FROM
    pooltool only stores ball positions at "events" (collisions etc.). For
    smooth animation we call pt.continuize(), which adds a position every
    0.01 s of game time to each ball's `history_cts`. That is slow-ish, so
    it is only done when watching, never in fast training.
"""

import matplotlib.pyplot as plt
import numpy as np
import pooltool as pt
from matplotlib.patches import Circle, Rectangle

import scenario as sc

# Colours for each ball, by pooltool ball id.
BALL_COLOURS = {"cue": "white", "1": "gold", "2": "#1f5fbf"}

CLOTH = "#2e7d4f"       # table felt
CUSHION = "#6b3e1f"     # wooden rail around the table
POCKETED = 4            # pooltool's motion-state number for "in a pocket"
FRAME_DT = 0.01         # seconds of game time between continuized positions


class TableView2D:
    def __init__(self, speed=1.0):
        """Open the window and draw the parts of the table that never change.

        speed: playback speed. 1 = real time, 2 = twice as fast, etc.
        """
        self.speed = max(speed, 0.1)        # never 0, or nothing would move
        self.closed = False                 # becomes True when the user closes the window

        plt.ion()                           # interactive mode: drawing doesn't block the program
        self.fig, self.ax = plt.subplots(figsize=(6, 10))
        self.fig.canvas.manager.set_window_title("AsTheCueFlies - 2D view")
        # When the window is closed, remember it so run.py can stop.
        self.fig.canvas.mpl_connect("close_event", lambda event: setattr(self, "closed", True))

        ax = self.ax
        rail = 0.06                          # width of the drawn wooden rail, in metres
        # Wooden rail: a brown rectangle slightly bigger than the playing area.
        ax.add_patch(Rectangle((-rail, -rail), sc.WIDTH + 2 * rail, sc.LENGTH + 2 * rail,
                               color=CUSHION, zorder=0))
        # Cloth: the playing area itself, 0..WIDTH by 0..LENGTH.
        ax.add_patch(Rectangle((0, 0), sc.WIDTH, sc.LENGTH, color=CLOTH, zorder=1))
        # Head string: the line the cue ball is placed on (a quarter of the way up).
        ax.plot([0, sc.WIDTH], [sc.LENGTH / 4] * 2, color="white", alpha=0.25, lw=1, zorder=2)

        # Pockets: black circles at pooltool's pocket centres, with pooltool's radius.
        for pid, pocket in sc.TABLE.pockets.items():
            ax.add_patch(Circle(pocket.center[:2], pocket.radius, color="black", zorder=2))

        # Things that change every shot. Created once, then moved or re-filled.
        self.balls = {}                      # ball id -> Circle patch
        self.trails = {}                     # ball id -> Line2D showing the path so far
        for bid, colour in BALL_COLOURS.items():
            self.trails[bid] = ax.plot([], [], color=colour, alpha=0.35, lw=1.5, zorder=3)[0]
            self.balls[bid] = ax.add_patch(Circle((0, 0), sc.R, facecolor=colour,
                                                  edgecolor="black", lw=0.8, zorder=5))
        self.aim_line = ax.plot([], [], "--", color="white", alpha=0.7, lw=1, zorder=4)[0]
        self.called = ax.add_patch(Circle((0, 0), 0.07, fill=False, edgecolor="red",
                                          lw=2, zorder=4))
        # Text block at the top of the window (figure coordinates: 0..1 across and up).
        self.text = self.fig.text(0.03, 0.985, "", va="top", ha="left",
                                  fontsize=9, family="monospace")

        ax.set_aspect("equal")               # 1 m across = 1 m along, so the table isn't squashed
        ax.set_xlim(-rail - 0.08, sc.WIDTH + rail + 0.08)   # a little room round the rail
        ax.set_ylim(-rail - 0.08, sc.LENGTH + rail + 0.08)
        ax.axis("off")                       # hide the axis ticks; this is a picture, not a graph
        # Leave the top 9% of the window for the text, and use the rest for the table.
        self.fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.91)
        self._pause(0.1)                     # let the window appear

    def is_open(self):
        """True while the window has not been closed."""
        return not self.closed and plt.fignum_exists(self.fig.number)

    def _pause(self, seconds):
        """Redraw and wait. plt.pause is what keeps the window responsive."""
        if self.is_open():
            plt.pause(max(seconds, 0.001))

    def show_shot(self, system, plan, positions, row):
        """Animate one shot that has already been simulated.

        system:    the simulated pooltool System
        plan:      the dict from scenario.plan_shot (target, pocket, phi, V0)
        positions: the starting ball positions (to draw the aim line)
        row:       the log row from run.py (for the text above the table)
        """
        if not self.is_open():
            return

        # Add evenly spaced positions every FRAME_DT seconds (see the module docstring).
        pt.continuize(system, dt=FRAME_DT, inplace=True)

        # For each ball: xy positions over time and its motion state at each time.
        # All balls share the same timepoints after continuize().
        paths, states = {}, {}
        for bid, ball in system.balls.items():
            rvw, s, _t = ball.history_cts.vectorize()   # rvw[i, 0] is the position at step i
            paths[bid] = rvw[:, 0, :2]                  # keep x and y, drop z
            states[bid] = s
        n_frames = min(len(p) for p in paths.values())

        # Aim line: from the cue ball to the ghost ball for the called pocket.
        ghost = sc.ghost_ball(positions[plan["target"]], sc.POCKETS[plan["pocket"]])
        cue = positions[sc.CUE]
        self.aim_line.set_data([cue[0], ghost[0]], [cue[1], ghost[1]])
        # Red ring round the pocket the shot is aimed at.
        self.called.center = sc.POCKETS[plan["pocket"]]

        # Text above the table.
        self.text.set_text(
            f"Shot {row['shot']}   fly chose ball {row['chosen_ball']}   "
            f"p(ball 1)={row['p_ball_1']:.2f}  p(ball 2)={row['p_ball_2']:.2f}\n"
            f"Result: {row['reason']}   reward {row['reward']:+.1f}\n"
            f"Pots in the last 50 shots: {row['success_rate_last_50']:.0%}")

        # Draw roughly 30 frames per second of real time. At speed 1 that
        # means skipping ahead about 3 stored positions (3 x 0.01 s) per frame.
        step = max(1, int(round(self.speed / (30 * FRAME_DT))))
        for i in list(range(0, n_frames, step)) + [n_frames - 1]:
            if not self.is_open():
                return
            for bid in paths:
                in_pocket = states[bid][i] == POCKETED
                self.balls[bid].set_visible(not in_pocket)    # potted balls disappear
                self.balls[bid].center = paths[bid][i]
                self.trails[bid].set_data(paths[bid][: i + 1, 0], paths[bid][: i + 1, 1])
            self._pause(step * FRAME_DT / self.speed)

        self._pause(0.8 / self.speed)        # hold the final position briefly

    def close(self):
        """Close the window at the end of a run."""
        plt.ioff()
        if self.is_open():
            plt.close(self.fig)
