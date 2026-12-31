"""Make index.html: you push a ball, and the "3DBall" agent of Unity ML-Agents balances it. All in CSS.

    python examples/ball/build.py

The game loop
-------------
CSS has no variables that change with time, and a property cannot use its own old value. This page
stores each number of the game (a "state") as the position of an element, the probe:

    1. An animation on a view timeline changes the position of the probe back to a number.
       timeline-scope puts this number on an ancestor of the probe.
    2. The descendants calculate the next number from it, for example x + speed * time.
    3. The probe moves to the position for the next number. The browser reads the timeline again
       for the next frame, so the loop continues.

A normal animation is the clock. Each step uses the time since the last step, so the speed of the
game does not depend on the number of frames.

The elements, from the outside to the inside:

    .game    the scope of all timelines
    .seen    what the agent sees. It changes 10 times a second, as in the original.
    .model   the network. It is outside .state, so the browser calculates it only 10 times a second.
    .state   the position of the ball, the angles, the time, the score ...
    .next    the next value of each state, and the probes
"""
import hashlib
import math
import pathlib
import urllib.request

from model2css import compile_model

HERE = pathlib.Path(__file__).parent
URL = ("https://raw.githubusercontent.com/Unity-Technologies/ml-agents/4649106d09088a6135397e0f8ed7015ec600834a/"
       "Project/Assets/ML-Agents/Examples/3DBall/TFModels/3DBall.onnx")
SHA256 = "496dc01d14506b635268fc62ff0d58a16be71fe3a83e47c1ac72984ce69a1864"
TILT = 2 * math.asin(.25)  # the largest angle in the original game
SPEED = math.radians(100)  # 2 degrees for each step of 0.02 seconds
ROLL = 9.81 * 5 / 7        # a solid ball that rolls on a slope

EDGE = 2.5                 # half of the width of the head. page.html draws the head with this size.


def step(x):
    """1 if x is more than 0, else 0"""
    return f"max(0,sign({x}))"


def limit(low, x, high):
    return f"max({low},min({high},{x}))"


# name: (lowest value, highest value, value at the start, next value). $a is the value of state a now,
# and @a is its next value. Angles are in radians, and lengths are in the units of the original game.
STATE = {
    "clock": (0, 10, 0, "var(--clock-hand)"),
    "tilt-z": (-.6, .6, 0, limit(-TILT, f"$tilt-z*(1 - 4*$over*var(--dt)) + {SPEED}*var(--y0)*var(--go)", TILT)),
    "tilt-x": (-.6, .6, 0, limit(-TILT, f"$tilt-x*(1 - 4*$over*var(--dt)) + {SPEED}*var(--y1)*var(--go)", TILT)),
    "vx": (-15, 15, 0, f"$vx + (var(--push-x)*var(--blow)*var(--on) - {ROLL}*sin($tilt-z)*cos($tilt-z))*var(--go)"),
    "vz": (-15, 15, 0, f"$vz + (var(--push-z)*var(--blow)*var(--on) + {ROLL}*sin($tilt-x)*cos($tilt-x))*var(--go)"),
    "x": (-20, 20, .8, "$x + @vx*var(--roll)"),
    "z": (-20, 20, -.6, "$z + @vz*var(--roll)"),
    "over": (0, 1, 0, f"max($over,{step(f'max(var(--plate-x),-1*var(--plate-x),var(--plate-z),-1*var(--plate-z)) - {EDGE}')})"),
    "fall": (-.5, 1.5, -.5, "min(1.5*$over,$fall + var(--dt))"),
    "air": (0, 1, 1, "max(0,min(1,$air + (.7*(1 - var(--hold)) - var(--on))*var(--dt)/.7))"),
    "time": (0, 60, 0, "min(60,$time + var(--started)*var(--dt))"),
    "score": (0, 100, 0, "round($score + max(0,@over - $over)*(1 - var(--ended)),1)"),
    "wait": (0, .2, .1, "$wait + var(--go) - .1*var(--look)"),
}
# The next ball starts with these values. The position is different for each ball.
BALL = {"vx": 0, "vz": 0, "x": "1.1*sin(2.4*$score + .8)", "z": "1.1*cos(2.4*$score + .8)", "over": 0, "fall": -.5}
# These two do not start again with a new game.
KEEP = {
    "best": (0, 100, 0, "round(max($best,$score),1)"),
    "round": (0, 1, 0, "var(--round-now)"),
}
SEEN = {f"seen-{n}": (*STATE[n][:3], f"$seen-{n} + var(--look)*(${n} - $seen-{n})")
        for n in ("tilt-z", "tilt-x", "x", "z", "vx", "vz")}


def text(expression):
    out = ""
    for part in expression.replace("@", "\0@").replace("$", "\0$").split("\0"):
        if part[:1] in ("@", "$"):
            n = len(part[1:]) - len(part[1:].lstrip("abcdefghijklmnopqrstuvwxyz-"))
            name = part[1:n + 1].rstrip("-")
            out += f"var(--{'next-' if part[0] == '@' else ''}{name})" + part[len(name) + 1:]
        else:
            out += part
    return out


def loop():
    every = {**STATE, **KEEP, **SEEN}
    css, probes = [], ""
    for name, (low, high, start, expression) in every.items():
        # Chrome can miss a change that starts at the end of a timeline, so a value must not be there.
        edge = (high - low)/50
        low, high = low - edge, high + edge
        if name in BALL:
            expression = f"var(--next-ball)*({BALL[name]}) + (1 - var(--next-ball))*({expression})"
        value = f"calc({text(expression)})"
        if name not in KEEP and name != "clock":
            value = f"calc(var(--new)*{start} + (1 - var(--new))*({text(expression)}))"
        css += [f'@property --{name} {{ syntax: "<number>"; inherits: true; initial-value: {start} }}',
                f'@property --next-{name} {{ syntax: "<number>"; inherits: true; initial-value: {start} }}',
                f"@keyframes {name} {{ from {{ --{name}: {high:.6g} }} to {{ --{name}: {low:.6g} }} }}",
                f".next {{ --next-{name}: {value} }}",
                f"#probe-{name} {{ view-timeline: --t-{name} inline; left: calc({limit(0, f'(var(--next-{name}) - {low:.6g})/{high - low:.6g}', 1)}*(100% - 10px)) }}"]
        probes += f'<i id="probe-{name}"></i>'
    css.append(f".game {{ timeline-scope: {', '.join(f'--t-{n}' for n in every)} }}")
    for place, names, clock in ((".seen", SEEN, False), (".state", [*STATE, *KEEP], True)):
        css.append(f"{place} {{ animation: {', '.join([f'{n} 1ms linear both' for n in names] + ['clock-hand 10s linear infinite'] * clock)};\n"
                   f"  animation-timeline: {', '.join([f'--t-{n}' for n in names] + ['auto'] * clock)};\n"
                   f"  animation-range: {', '.join(['entry 100% exit 0%'] * len(names) + ['normal'] * clock)} }}")
    return "\n".join(css), probes


path = HERE / "models" / "ball.onnx"
if not path.exists():
    path.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve(URL, path)
if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
    raise SystemExit(f"{path} has the wrong SHA-256. Delete it and try again.")
names = ["tilt z", "tilt x", "ball x", "ball y", "ball z", "speed x", "speed y", "speed z"]
compiled = compile_model(path, output="deterministic_continuous_actions", regression=True, features=names, digits=5)
css, probes = loop()
parts = {
    "LOOP": css,
    "MODEL": "/* The network is from Unity ML-Agents, copyright 2017 Unity Technologies, Apache License 2.0.\n"
             "   model2css changed its format and rounded its weights. */\n" + compiled.css(),
    "PROBES": probes,
}
page = (HERE / "page.html").read_text(encoding="utf-8")
for name, value in parts.items():
    page = page.replace(name, value, 1)
(HERE / "index.html").write_text(page, encoding="utf-8")
print(f"index.html: {len(page) / 1000:.0f} kB, {compiled.multiplications} multiplications")
