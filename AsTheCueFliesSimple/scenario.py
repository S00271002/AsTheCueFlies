"""scenario.py - the pool table: the layout, what the fly is shown, the shot
and the reward.

THE TASK ("choose the best shot")
    The cue ball sits in the middle of the head string. Two object balls,
    1 and 2, are put somewhere random on the table, new places every shot.
    The fly's only job is to choose WHICH ball to go for. Everything else
    (which pocket, where to aim, how hard to hit) is worked out here
    automatically. So the only thing that can improve with learning is the
    choice of ball: a fly that learns to pick the easier ball pots more.

    Each shot:
      1. random_layout()   places the balls.
      2. ball_features()   describes how each ball lies, as 3 numbers in 0..1.
      3. look_rates()      turns those numbers into firing rates for the
                           fly's 9 input neurons.
      4. plan_shot()       picks the pocket, the aim and the speed for the
                           ball the fly chose.
      5. simulate()        runs the shot in pooltool.
      6. score_shot()      reads what happened from pooltool's events.
      7. reward_for()      turns the outcome into a number the fly learns from.

UNITS
    pooltool works in metres, seconds and degrees. x runs across the table
    (0..width), y along it (0..length). An aim angle phi of 0 deg points
    along +x and 90 deg along +y.
"""

import math

import numpy as np
import pooltool as pt

CUE = "cue"               # pooltool's id for the cue ball
BALLS = ("1", "2")        # the two balls the fly chooses between

# Reward values (the "taste" of the result).
SUGAR = 1.0               # called ball potted in the called pocket
BITTER = -0.3             # scratch, missed the ball, or the ball got nowhere
NOTHING = 0.0             # something happened, but not a clean pot

FAR = 0.30                # m. Ball never got this close to a pocket -> bitter
MAX_CUT_DEG = 70.0        # thinner cuts than this are treated as unplayable

# Firing rates the fly is shown: 20 Hz for "bad" up to 200 Hz for "good".
LOW_HZ, HIGH_HZ = 20.0, 200.0

# Table geometry, read once from pooltool's default pool table (7-foot).
TABLE = pt.Table.default()
WIDTH, LENGTH = TABLE.w, TABLE.l                # about 0.99 m by 1.98 m
# Pocket centres as 2D points, e.g. {"lb": array([x, y]), ...}.
# pooltool stores centres as (x, y, z); [:2] keeps x and y.
POCKETS = {pid: np.array(p.center[:2], dtype=float) for pid, p in TABLE.pockets.items()}
# Ball radius in metres (the same for every ball), read from a throwaway ball.
R = pt.Ball.create(CUE, xy=(0.1, 0.1)).params.R


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def unit(v):
    """The direction of vector v, with length 1."""
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)          # divide by its length


def ghost_ball(ball_xy, pocket_xy):
    """Where the cue ball must be at the moment of impact to pot the ball.

    To send the object ball towards the pocket, the cue ball has to hit it
    on the line through the ball's centre and the pocket. At contact the two
    centres are 2R apart, so the cue ball's centre must be at
    ball - 2R * (direction ball -> pocket). This imaginary cue-ball position
    is called the "ghost ball".
    """
    towards_pocket = unit(np.asarray(pocket_xy) - ball_xy)   # direction ball -> pocket
    return np.asarray(ball_xy) - 2 * R * towards_pocket      # step back 2R from the ball


def cut_angle(cue_xy, ball_xy, pocket_xy):
    """Angle in degrees between the cue ball's path and the object ball's
    path. 0 = dead straight (easy); near 90 = a very thin cut (hard)."""
    a = unit(ghost_ball(ball_xy, pocket_xy) - cue_xy)   # cue ball's direction of travel
    b = unit(np.asarray(pocket_xy) - ball_xy)           # object ball's direction of travel
    # For unit vectors, a . b = cos(angle between them). clip guards against
    # rounding errors giving 1.0000001, which acos can't take.
    return math.degrees(math.acos(float(np.clip(a @ b, -1.0, 1.0))))


def distance_to_segment(p, a, b):
    """Shortest distance from point p to the straight line segment a-b."""
    p, a, b = (np.asarray(v, dtype=float) for v in (p, a, b))
    ab = b - a
    if not ab.any():                       # a and b are the same point
        return float(np.linalg.norm(p - a))
    # t is how far along a->b the closest point is: 0 = at a, 1 = at b.
    # Projecting p onto the line gives t; clipping keeps it on the segment.
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


# ---------------------------------------------------------------------------
# 1. Layout
# ---------------------------------------------------------------------------
def best_pocket(positions, ball_id):
    """The easiest pocket for a ball, or None if no pocket is playable.

    A pocket is skipped if the cut is thinner than MAX_CUT_DEG, or if another
    ball blocks the cue ball's path to the ghost ball or the object ball's
    path to the pocket. Among the rest, the cost is

        (cue -> ghost distance + ball -> pocket distance) / cos(cut)^2

    so long shots and thin cuts both cost more. Lowest cost wins.
    """
    cue, ball = positions[CUE], positions[ball_id]
    # Every ball except the cue ball and this one could be in the way.
    others = [xy for k, xy in positions.items() if k not in (CUE, ball_id)]
    best, best_cost = None, math.inf
    for pid, pocket in POCKETS.items():
        cut = cut_angle(cue, ball, pocket)
        if cut > MAX_CUT_DEG:
            continue                       # too thin to be realistic
        ghost = ghost_ball(ball, pocket)
        # Blocked if another ball's centre is within 2R (one ball width) of
        # either path. Then the two balls would touch on the way.
        blocked = any(distance_to_segment(o, cue, ghost) < 2 * R or
                      distance_to_segment(o, ball, pocket) < 2 * R for o in others)
        if blocked:
            continue
        cost = ((np.linalg.norm(ghost - cue) + np.linalg.norm(pocket - ball))
                / math.cos(math.radians(cut)) ** 2)
        if cost < best_cost:               # keep the cheapest so far
            best, best_cost = pid, cost
    return best


def random_layout(rng):
    """Cue ball on the head string; balls 1 and 2 at random places.

    A layout is rejected and redrawn if any two balls are closer than 4R
    (two ball widths), or if either object ball has no playable pocket.
    """
    cue = np.array([WIDTH / 2, LENGTH / 4])    # middle of the head string
    margin = R + 0.03                          # keep balls 3 cm off the cushions
    for _ in range(1000):                      # 1,000 tries is far more than ever needed
        positions = {CUE: cue}
        for bid in BALLS:
            # Uniformly random anywhere inside the margins.
            positions[bid] = np.array([rng.uniform(margin, WIDTH - margin),
                                       rng.uniform(margin, LENGTH - margin)])
        # Smallest distance between any two of the three balls.
        points = list(positions.values())
        too_close = min(np.linalg.norm(a - b) for i, a in enumerate(points)
                        for b in points[i + 1:]) < 4 * R
        if too_close:
            continue
        # Both balls must have at least one playable pocket.
        if all(best_pocket(positions, bid) is not None for bid in BALLS):
            return positions
    raise RuntimeError("Could not find a playable layout")


# ---------------------------------------------------------------------------
# 2-3. What the fly is shown
# ---------------------------------------------------------------------------
def ball_features(positions, ball_id):
    """How a ball lies, as three numbers from 0 (bad) to 1 (good).

    near_pocket: 1 when the ball sits on its best pocket, 0 at 1 m or more.
    straight:    cos(cut angle): 1 for a straight pot, 0 for a 90 deg cut.
    near_cue:    1 when touching the cue ball, 0 at 2 m or more.
    """
    cue, ball = positions[CUE], positions[ball_id]
    pocket = POCKETS[best_pocket(positions, ball_id)]
    return {
        # np.clip keeps each value inside 0..1.
        "near_pocket": float(np.clip(1 - np.linalg.norm(pocket - ball) / 1.0, 0, 1)),
        "straight": float(math.cos(math.radians(cut_angle(cue, ball, pocket)))),
        "near_cue": float(np.clip(1 - np.linalg.norm(ball - cue) / 2.0, 0, 1)),
    }


def look_rates(features):
    """Firing rates for the 9 input neurons when the fly looks at one ball.

    3 neurons per feature, in the order near_pocket, straight, near_cue.
    A feature of 0 gives 20 Hz; a feature of 1 gives 200 Hz. This is "rate
    coding": the information is in how fast the neurons fire.
    """
    rates = []
    for name in ("near_pocket", "straight", "near_cue"):
        rate = LOW_HZ + (HIGH_HZ - LOW_HZ) * features[name]   # 0..1 -> 20..200 Hz
        rates += [rate] * 3                                   # same rate for all 3 neurons
    return rates


# ---------------------------------------------------------------------------
# 4-5. Planning and simulating the shot
# ---------------------------------------------------------------------------
def plan_shot(positions, ball_id):
    """Pocket, aim and speed for potting `ball_id`.

    phi (aim): the direction from the cue ball to the ghost ball.

    V0 (speed, m/s): a rule of thumb, not physics. A base of 0.9 m/s, plus
    more for a longer cue-ball run and much more for a longer object-ball
    run. The object-ball part is divided by cos(cut) (but never by less than
    0.35), because a cut passes on less of the cue ball's speed. Capped at
    4.5 m/s.
    """
    pocket = best_pocket(positions, ball_id)
    cue, ball, pocket_xy = positions[CUE], positions[ball_id], POCKETS[pocket]

    # Aim: angle of the line cue -> ghost ball. atan2(dy, dx) gives the angle
    # from the +x axis; % 360 keeps it in 0..360 as pooltool expects.
    ghost = ghost_ball(ball, pocket_xy)
    phi = math.degrees(math.atan2(ghost[1] - cue[1], ghost[0] - cue[0])) % 360

    # Speed rule of thumb (see the docstring).
    transfer = max(math.cos(math.radians(cut_angle(cue, ball, pocket_xy))), 0.35)
    speed = (0.9
             + 0.5 * np.linalg.norm(ball - cue)                # cue ball's run
             + 1.3 * np.linalg.norm(pocket_xy - ball) / transfer)  # object ball's run
    return {"target": ball_id, "pocket": pocket, "phi": phi, "V0": float(min(speed, 4.5))}


def simulate(positions, plan):
    """Build a pooltool System, strike the cue ball and simulate the shot.

    pooltool is event-based: it jumps from one event (a collision, a ball
    starting to roll, a ball dropping into a pocket) straight to the next,
    solving the motion in between exactly, instead of stepping through time.
    The cue strikes the centre of the cue ball (a = b = 0, no spin) with a
    level cue (theta = 0).
    """
    # One pooltool Ball per position.
    balls = {bid: pt.Ball.create(bid, xy=tuple(xy)) for bid, xy in positions.items()}
    # A System is the table + the balls + the cue stick.
    system = pt.System(table=pt.Table.default(), balls=balls,
                       cue=pt.Cue(cue_ball_id=CUE))
    # V0 = speed (m/s), phi = aim (deg), theta = cue elevation (deg),
    # a/b = where the cue hits the ball (side spin / top or back spin).
    system.strike(V0=plan["V0"], phi=plan["phi"], theta=0.0, a=0.0, b=0.0)
    pt.simulate(system, inplace=True)      # run until every ball has stopped
    return system


# ---------------------------------------------------------------------------
# 6-7. What happened, and how it tastes
# ---------------------------------------------------------------------------
def score_shot(system, plan):
    """Read the outcome from pooltool's event list.

    pocketed:      {ball id: pocket id} from BALL_POCKET events. pooltool
                   lists the agents of that event as (ball, pocket).
    first_hit:     the first ball the cue ball touched (BALL_BALL events).
    closest_m:     the closest the target ball came to any pocket centre.
                   pooltool stores each ball's state at every event. Between
                   events an object ball moves in a straight line (or very
                   nearly, after a cushion), so the path is joined up as
                   straight segments. This avoids pt.continuize(), which
                   is slow and only needed for smooth replays.
    """
    pocketed, first_hit = {}, None
    for event in sorted(system.events, key=lambda e: e.time):   # in time order
        if event.event_type == pt.EventType.BALL_POCKET:
            pocketed[event.ids[0]] = event.ids[1]               # ball -> pocket
        elif (event.event_type == pt.EventType.BALL_BALL and first_hit is None
              and CUE in event.ids):
            # The first collision involving the cue ball: the other id is
            # the ball it hit first.
            first_hit = next(i for i in event.ids if i != CUE)

    target = plan["target"]
    # Target ball's (x, y) at every event, in order.
    path = [state.rvw[0][:2] for state in system.balls[target].history.states]
    if len(path) < 2:
        path = path * 2                    # a single point becomes a zero-length segment
    # Closest distance from any pocket centre to any segment of the path.
    closest = min(distance_to_segment(pocket, a, b)
                  for pocket in POCKETS.values()
                  for a, b in zip(path[:-1], path[1:]))

    return {"pocketed": pocketed, "first_hit": first_hit,
            "closest_m": 0.0 if target in pocketed else closest}


def reward_for(outcome, plan):
    """Turn the outcome into the learning signal (and a short reason).

    Checked in this order:
      scratch (cue ball potted)               -> BITTER
      called ball in the called pocket        -> SUGAR
      called ball in another pocket           -> NOTHING
      the other ball went in instead          -> NOTHING
      cue ball hit the other ball first,
        or nothing at all                     -> BITTER
      called ball never within FAR of a pocket -> BITTER
      close, but not potted                   -> NOTHING
    """
    pocketed, target = outcome["pocketed"], plan["target"]
    if CUE in pocketed:
        return BITTER, "scratch"
    if pocketed.get(target) == plan["pocket"]:
        return SUGAR, f"potted ball {target} in {plan['pocket']}"
    if target in pocketed:
        return NOTHING, f"ball {target} went in the wrong pocket"
    if pocketed:                           # something went in, but not the target
        return NOTHING, "the other ball went in"
    if outcome["first_hit"] != target:     # hit the wrong ball, or nothing
        return BITTER, "missed the ball"
    if outcome["closest_m"] > FAR:
        return BITTER, "ball never got near a pocket"
    return NOTHING, "close, but not potted"
