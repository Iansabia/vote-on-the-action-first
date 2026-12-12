"""Rule-based CONTENT parser for chain-of-causation sentences: sentence -> (action, object, side).
Vocabulary found from aggregate word / bigram counts over the model's own val + test samples (no labels).
  action : first action phrase at the sentence start (steer_left, decel_maintain, stop, yield, ...)
  object : the cause / object mentioned first after the action (lead_vehicle, pedestrian, tl_red, ...)
  side   : direction of a lateral action, else the first left/right mentioned after the action
Each fine label also has a coarse group (ACOARSE / OCOARSE). CPU, instant; imported by build_kmbr.py.
uv run python content_parse.py <lingo pkl>     (prints coverage + label counts, no sentences)"""
import re
import sys

# (fine label, regex matched at the sentence start); first match wins, so specific phrases go first
ACTIONS = [
    ("lane_change_left", r"(?:change(?:\s+lanes?)?|lane\s+change|merge)\s+(?:to\s+the\s+|into\s+the\s+)?left"),
    ("lane_change_right", r"(?:change(?:\s+lanes?)?|lane\s+change|merge)\s+(?:to\s+the\s+|into\s+the\s+)?right"),
    ("steer_left", r"(?:steer|nudge|veer|shift|swerve|move|slightly\s+shift)\s+(?:slightly\s+|gently\s+)?(?:to\s+the\s+)?left"),
    ("steer_right", r"(?:steer|nudge|veer|shift|swerve|move|slightly\s+shift)\s+(?:slightly\s+|gently\s+)?(?:to\s+the\s+)?right"),
    ("turn_left", r"(?:turn|make\s+a)\s+left|left\s+turn"),
    ("turn_right", r"(?:turn|make\s+a)\s+right|right\s+turn"),
    ("go_straight", r"go\s+straight|continue\s+straight|proceed\b|(?:maintain|keep)\s+(?:in\s+)?lane|lane\s+keep"),
    ("decel_maintain", r"decelerate\s+to\s+(?:maintain|keep)|(?:keep|maintain)\s+(?:a\s+)?(?:safe\s+)?distance"),
    ("gentle_decel", r"gentle\s+deceleration|gently\s+(?:decelerate|slow|brake)"),
    ("strong_decel", r"strong\s+deceleration|strongly\s+(?:decelerate|brake)|(?:brake|decelerate)\s+(?:hard|firmly|sharply)"),
    ("adapt_speed", r"(?:adapt|adjust|reduce)\s+speed"),
    ("decel", r"decelerat\w*|slow\s+down|brake"),
    ("maintain_speed", r"(?:maintain|keep)\s+(?:current\s+|constant\s+|a\s+steady\s+)?speed|cruise"),
    ("resume_speed", r"resume\s+speed"),
    ("gentle_accel", r"gentle\s+acceleration|gently\s+accelerate"),
    ("strong_accel", r"strong\s+acceleration|strongly\s+accelerate"),
    ("accel", r"accelerat\w*|speed\s+up"),
    ("stop", r"stop\b|come\s+to\s+a\s+(?:complete\s+)?stop|remain\s+stopped|wait\b"),
    ("yield", r"yield"),
    ("reverse", r"reverse|back\s+up"),
]
ACOARSE = {"lane_change_left": "lat_left", "steer_left": "lat_left", "turn_left": "lat_left",
           "lane_change_right": "lat_right", "steer_right": "lat_right", "turn_right": "lat_right",
           "go_straight": "straight", "decel_maintain": "decel", "gentle_decel": "decel",
           "strong_decel": "decel", "adapt_speed": "decel", "decel": "decel",
           "maintain_speed": "keep", "resume_speed": "accel", "gentle_accel": "accel",
           "strong_accel": "accel", "accel": "accel", "stop": "stop", "yield": "yield", "reverse": "reverse"}

V = r"(?:vehicle|car|truck|bus|van|suv|motorcycle|tram|streetcar|trailer|tractor|tow\s+truck|rail\s+vehicle)s?"
# (fine label, regex) searched anywhere after the action phrase; the earliest match wins, ties -> longest
OBJECTS = [
    ("tl_red", r"red\s+(?:traffic\s+)?(?:light|signal)s?|(?:traffic\s+)?(?:light|signal)s?\s+(?:is\s+|turns?\s+|turning\s+)?red"),
    ("tl_green", r"green\s+(?:traffic\s+)?(?:light|signal)s?|(?:traffic\s+)?(?:light|signal)s?\s+(?:is\s+|turns?\s+|turning\s+)?green"),
    ("tl_yellow", r"(?:yellow|amber)\s+(?:traffic\s+)?(?:light|signal)s?|(?:traffic\s+)?(?:light|signal)s?\s+(?:is\s+|turns?\s+|turning\s+)?(?:yellow|amber)"),
    ("tl", r"traffic\s+(?:light|signal)s?"),
    ("stop_sign", r"(?:stop|yield)\s+(?:sign|line)s?|all-way\s+stop"),
    ("lead_vehicle", r"lead\s+(?:\w+\s+)?" + V + r"|" + V + r"\s+(?:ahead|in\s+front)"
     r"|preceding\s+" + V + r"|slow\s+traffic|traffic\s+ahead"),
    ("parked_vehicle", r"parked\s+(?:\w+\s+)?" + V + r"|" + V + r"\s+(?:parked|occupying|blocking|stopped|double-parked)"
     r"|stopped\s+" + V + r"|double-parked"),
    ("oncoming", r"oncoming(?:\s+(?:\w+\s+)?" + V + r"|\s+traffic)?"),
    ("cut_in", r"cut-in(?:\s+" + V + r")?|cutting\s+in\w*|merging\s+(?:" + V + r"|traffic)"
     r"|" + V + r"\s+(?:merging|cutting\s+in\w*|that\s+(?:merges|cuts))"),
    ("cross_traffic", r"cross-traffic(?:\s+" + V + r")?|cross\s+traffic|crossing\s+(?:" + V + r"|traffic)|" + V
     + r"\s+(?:turning|crossing)"),
    ("pedestrian", r"pedestrians?|persons?|people|crosswalk|jaywalk\w*|child(?:ren)?|kids?"),
    ("cyclist", r"(?:bi)?cyclists?|bicycles?|bikes?|scooters?|motorcyclists?"),
    ("workzone", r"construction(?:\s+(?:zone|site|area|vehicle|worker)s?)?|(?:traffic\s+|construction\s+)?(?:cones?|delineators?|barrels?)"
     r"|work\s+zone|road\s*work|workers?|temporary\s+(?:lane|traffic)\w*(?:\s+\w+)?|(?:road\s+|lane\s+)?closure|barricades?"),
    ("barrier", r"(?:traffic\s+|concrete\s+|jersey\s+)?barriers?"),
    ("intersection", r"(?:t-)?intersection|junction"),
    ("roundabout", r"roundabout"),
    ("curve", r"(?:road\s+)?curv\w*|bend"),
    ("speed_bump", r"speed\s+(?:bump|hump)s?|bumps?"),
    ("animal", r"animals?|dogs?|deer|cats?|horses?|cows?|birds?|geese|ducks?"),
    ("obstacle", r"debris|puddle|water|snow(?:\s+pile)?|pothole|obstacle|curb|dead-end|road\s+end|object|door"),
    ("road_feature", r"toll\s+(?:booth|plaza|gate)s?|gates?|parking\s+(?:lot|garage|space|area)s?|fork|main\s+road"
     r"|on-ramp|off-ramp|ramp|lane\s+markings?|speed\s+limit|tunnel|bridge|narrow\s+road"),
    ("emergency", r"emergency\s+" + V + r"|police\s+(?:car|vehicle)s?|ambulance|fire\s+truck"),
    ("controller", r"(?:traffic|police)\s+(?:officer|controller|control\s+worker)s?|flagger|guidance|police\s+officer"),
    ("vehicle", V + r"|traffic"),
]
OCOARSE = {"tl_red": "light", "tl_green": "light", "tl_yellow": "light", "tl": "light", "stop_sign": "sign",
           "lead_vehicle": "lead", "parked_vehicle": "static_vehicle", "oncoming": "other_vehicle",
           "cut_in": "other_vehicle", "cross_traffic": "other_vehicle", "emergency": "other_vehicle",
           "vehicle": "other_vehicle", "pedestrian": "vru", "cyclist": "vru", "animal": "vru",
           "workzone": "workzone", "barrier": "workzone", "intersection": "junction", "roundabout": "junction",
           "curve": "road", "speed_bump": "road", "road_feature": "road", "obstacle": "obstacle",
           "controller": "controller"}
NO_OBJECT = re.compile(r"\b(?:route|driving\s+lane|along\s+the\s+road|lane\s+to\s+proceed|clear\s+road)\b")

_A = [(a, re.compile(r"\s*(?:" + p + r")", re.I)) for a, p in ACTIONS]
_O = [(o, re.compile(r"\b(?:" + p + r")\b", re.I)) for o, p in OBJECTS]
_SIDE = re.compile(r"\b(left|right)\b", re.I)


def parse(s):
    """-> dict(a, ac, o, oc, side, objs). Unknown fields are None; objs = all object labels in order."""
    s = s.strip()
    a, end = None, 0
    for lab, pat in _A:
        m = pat.match(s)
        if m:
            a, end = lab, m.end()
            break
    rest = s[end:]
    hits = []
    for lab, pat in _O:
        for m in pat.finditer(rest):
            hits.append((m.start(), -(m.end() - m.start()), lab))
    hits.sort()
    objs, last = [], -1
    for st, neg, lab in hits:  # keep non-overlapping matches, earliest / longest first
        if st >= last:
            objs.append(lab)
            last = st - neg
    o = objs[0] if objs else ("none" if NO_OBJECT.search(rest) else None)
    side = None
    if a and a.endswith(("_left", "_right")):
        side = a.rsplit("_", 1)[1]
    else:
        m = _SIDE.search(rest)
        side = m.group(1).lower() if m else None
    return {"a": a, "ac": ACOARSE.get(a), "o": o, "oc": OCOARSE.get(o, o), "side": side,
            "objs": tuple(dict.fromkeys(objs))}


if __name__ == "__main__":
    import collections
    import pickle

    d = pickle.load(open(sys.argv[1], "rb"))
    P = [parse(s) for e in d.values() for s in e["samples"]]
    n = len(P)
    a_ok = sum(p["a"] is not None for p in P)
    o_ok = sum(p["o"] not in (None, "none") for p in P)
    o_none = sum(p["o"] == "none" for p in P)
    both = sum(p["a"] is not None and p["o"] not in (None,) for p in P)
    print(f"{len(d)} events, {n} samples")
    print(f"  action parsed {a_ok / n:.1%} | object found {o_ok / n:.1%} (+ explicit no-object {o_none / n:.1%}) "
          f"| action and (object or no-object) {both / n:.1%} | side set {sum(p['side'] is not None for p in P) / n:.1%}")
    for f in ("a", "ac", "o", "oc", "side"):
        c = collections.Counter(p[f] for p in P)
        print(f"  {f:5s}: " + ", ".join(f"{k}:{v}" for k, v in c.most_common()))
