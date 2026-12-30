"""Make a page with a form for the inputs of a model. It has no JavaScript.

CSS cannot read the value of a slider. But it can read the position of the slider thumb:
the thumb is a view timeline, and an animation on that timeline changes --x0 from the
maximum to the minimum. The position is relative to the nearest element with overflow: hidden.
This is the slider itself in Chrome and WebKit, and in Firefox it is the box around it
(class "track"), which has the same size. Then round() gives the exact step of the slider.
"""
import math
from html import escape

from .graph import Category, Unsupported


def decimals(step):
    s = f"{step:.10f}".rstrip("0")
    return len(s.split(".")[1])


def limits(inputs, data):
    """Set the limits, the step and the first value of each Number from example rows.
    Named columns also give the names of the inputs, if the model has no names."""
    import numpy as np
    if hasattr(data, "columns") and len(data.columns) == len(inputs):
        if [s.name for s in inputs] == [f"x{i}" for i in range(len(inputs))]:
            for s, c in zip(inputs, data.columns):
                s.name = str(c)
        elif [s.name for s in inputs] != [str(c) for c in data.columns]:
            raise Unsupported("The columns of the data must have the names and the sequence of the model inputs: "
                              + ", ".join(s.name for s in inputs))
    columns = [data[c] for c in data.columns] if hasattr(data, "columns") else np.asarray(data).T
    if len(columns) != len(inputs):
        raise Unsupported(f"The model has {len(inputs)} inputs, but the data has {len(columns)} columns.")
    for s, c in zip(inputs, columns):
        if isinstance(s, Category):
            continue
        c = np.asarray(c, float)
        c = c[np.isfinite(c)]
        low, high = float(c.min()), float(c.max())
        if low == high:
            low, high = low - 1, high + 1
        # The largest step of 1, .1, .01 ... that gives 50 or more positions.
        step = 10.0 ** math.floor(math.log10((high - low) / 50))
        # But not smaller than the last digit of the data.
        step = next((10.0 ** -d for d in range(10) if (c == np.round(c, d)).all() and 10.0 ** -d > step), step)
        s.min, s.max, s.step = math.floor(low / step) * step, math.ceil(high / step) * step, step
        s.value = float(np.median(c))


STYLE = """
body { font: 16px/1.5 system-ui, sans-serif; max-width: 40rem; margin: 2rem auto; padding: 0 1rem; color: #1b1b1f; background: #fff }
fieldset { border: 0; padding: 0; margin: 0 0 1rem }
legend, .name { font-weight: 600; padding: 0 }
label { margin-right: 1rem }
.name { display: flex; margin: 0; justify-content: space-between }
.name output { font-weight: 400; font-variant-numeric: tabular-nums }
.track, input[type=range] { display: block; width: 100%; height: 24px; overflow: hidden; border-radius: 12px }
input[type=range] { appearance: none; margin: 0; background: #dcdce4 }
input[type=range]::-webkit-slider-thumb { appearance: none; width: 24px; height: 24px; border-radius: 50%; background: #3b5bdb }
input[type=range]::-moz-range-thumb { width: 24px; height: 24px; border: 0; border-radius: 50%; background: #3b5bdb }
.answer { font-size: 2rem; font-weight: 700; margin: 1.5rem 0 .5rem }
.bar { display: grid; grid-template-columns: 9rem 1fr 3rem; gap: .5rem; align-items: center }
.bar i { height: .75rem; border-radius: 6px; background: #3b5bdb; transform-origin: left }
.bar b { font-weight: 400; text-align: right }
.old { display: none; padding: .75rem; border-radius: 8px; background: #ffe8cc }
@supports not (animation-timeline: view()) { .old { display: block } }
@media (prefers-color-scheme: dark) { body { color: #ececf1; background: #17171c } input[type=range] { background: #3a3a45 } .old { color: #1b1b1f } }
""".strip()


def string(text):
    return '"' + "".join(f"\\{ord(c):x} " if c in '"\\<\n' else c for c in str(text)) + '"'


def show(p, name, source, places, helpers):
    """CSS counters show only integers. This shows a number: a sign, an integer, a point, and digits."""
    scale = 10 ** places
    q = f"--{p}{name}-q"
    helpers.append(f'@property {q} {{ syntax: "<integer>"; inherits: false; initial-value: 0 }}')
    size = f"max(var({q}), -1*var({q}))"
    counters = f"s calc((1 - sign(var({q})))/2 - .1) i round(down, {size}/{scale}, 1)"
    content = f"counter(s, {p}sign) counter(i)"
    if places:
        helpers.append(f'@counter-style {p}d{places} {{ system: extends decimal; pad: {places} "0" }}')
        counters += f" f mod({size}, {scale})"
        content += f' "." counter(f, {p}d{places})'
    return f"{{ {q}: calc({source}*{scale}); counter-reset: {counters}; content: {content} }}"


def page(compiled, title):
    g, p = compiled.graph, compiled.prefix
    if g.n_inputs > 50:
        raise Unsupported(f"A form for {g.n_inputs} inputs is not useful. Write your own HTML for this model.")
    if not compiled.selector.startswith(".") or not compiled.selector[1:].replace("-", "").replace("_", "").isalnum():
        raise Unsupported("The page needs a selector that is one class, such as .model")
    form, helpers, rules, ranges = [], [], [], []
    helpers.append(f'@counter-style {p}sign {{ system: fixed 0; symbols: "" "-" }}')
    for i, s in enumerate(g.inputs):
        name, x = escape(s.name), f"--{p}x{i}"
        if isinstance(s, Category):
            rows = "".join(f'<label><input type="radio" name="{p}x{i}" id="{p}x{i}-{k}"'
                           f'{" checked" if k == s.value else ""}> {escape(str(c))}</label>' for k, c in enumerate(s.choices))
            form.append(f"<fieldset><legend>{name}</legend>{rows}</fieldset>")
            rules += [f".form:has(#{p}x{i}-{k}:checked) {{ {x}: {k} }}" for k in range(1, len(s.choices))]
            continue
        n = decimals(s.step)
        value = (s.min + s.max) / 2 if s.value is None else s.value
        value = min(s.max, max(s.min, s.min + round((value - s.min) / s.step) * s.step))
        low, high, step, value = (f"{v:.{n}f}" for v in (s.min, s.max, s.step, value))
        form.append(f'<fieldset><label class="name" for="{p}x{i}">{name}<output class="{p}v{i}"></output></label>'
                    f'<div class="track"><input type="range" id="{p}x{i}" min="{low}" max="{high}" step="{step}" value="{value}"></div></fieldset>')
        ranges.append(i)
        helpers.append(f'@property {x}-raw {{ syntax: "<number>"; inherits: true; initial-value: {value} }}')
        helpers.append(f"@keyframes {p}x{i} {{ from {{ {x}-raw: {high} }} to {{ {x}-raw: {low} }} }}")
        # Count the steps from the minimum, because the minimum is possibly not a multiple of the step.
        rules.append(f".form {{ {x}: calc({low} + round((var({x}-raw) - {low})/{step}, 1)*{step}) }}")
        # Two rules, because a browser ignores the whole rule if it does not know one of the names.
        rules += [f"#{p}x{i}::{thumb} {{ view-timeline: {x}-t inline }}"
                  for thumb in ("-webkit-slider-thumb", "-moz-range-thumb")]
        rules.append(f".{p}v{i}::before {show(p, f'x{i}', f'var({x})', n, helpers)}")
    if ranges:
        rules.append("@supports (animation-timeline: view()) { .form { timeline-scope: "
                     + ", ".join(f"--{p}x{i}-t" for i in ranges) + "; animation: "
                     + ", ".join(f"{p}x{i} 1ms linear both" for i in ranges) + "; animation-timeline: "
                     + ", ".join(f"--{p}x{i}-t" for i in ranges)
                     + "; animation-range: entry 100% exit 0% } }")
    if g.classes:
        symbols = " ".join(string(c) for c in g.classes)
        helpers.append(f"@counter-style {p}classes {{ system: fixed 0; symbols: {symbols} }}")
        rules.append(f".answer::before {{ counter-reset: c var(--{p}class); content: counter(c, {p}classes) }}")
        out = '<div class="answer"></div>'
        for i, c in enumerate(g.classes):
            if f"p{i}" in g.outputs:
                out += f'<div class="bar"><span>{escape(c)}</span><i class="{p}b{i}"></i><b class="{p}t{i}"></b></div>'
                rules.append(f".{p}b{i} {{ transform: scaleX(var(--{p}p{i})) }}")
                rules.append(f".{p}t{i}::before {{ counter-reset: c calc(100*var(--{p}p{i})); content: counter(c) \"%\" }}")
    else:
        out = ""
        for name in g.outputs:
            out += f'<div class="answer"><span class="{p}o-{name}"></span></div>'
            rules.append(f".{p}o-{name}::before {show(p, name, f'var(--{p}{name})', 2, helpers)}")
    # The sign counter and the decimals can repeat, but one definition is sufficient.
    head = "\n".join([compiled.css(), STYLE, *dict.fromkeys(helpers), *rules])
    old = ('<p class="old">The sliders need a browser with scroll-driven animations.</p>\n' if ranges else "")
    return (f'<!DOCTYPE html>\n<html lang="en">\n<meta charset="utf-8">\n'
            f'<meta name="viewport" content="width=device-width">\n<title>{escape(title)}</title>\n'
            f"<style>\n{head}\n</style>\n<h1>{escape(title)}</h1>\n{old}"
            f'<form class="form">\n' + "\n".join(form)
            + f'\n<div class="{compiled.selector[1:]}">{out}</div>\n</form>\n</html>\n')
