"""Methods illustration (inline SVG) for the report: recording structure, the inputs and targets of one decoding sample,
and the pipeline from responses to the metric. Used by src/report_01.py."""
import html

E = html.escape
BLUE, DARK, ORANGE, GRAY, LIGHT = '#2370cd', '#0e3d7e', '#f47230', '#8a8a84', '#6aabf1'


def tx(x, y, s, size=12, anchor='start', fill='var(--text-1)', weight=400, lines=None):
    """text; '\\n' splits lines (15 px apart)."""
    parts = s.split('\n')
    out = f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{fill}" font-weight="{weight}">'
    for i, p in enumerate(parts):
        out += f'<tspan x="{x}" dy="{0 if i == 0 else size + 3}">{E(p)}</tspan>'
    return out + '</text>'


def box(x, y, w, h, fill, stroke='none', rx=4, op=1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" fill-opacity="{op}" stroke="{stroke}"{d}/>'


def panel_a():
    o = [tx(0, 16, 'A. Recording structure: each story is its own fMRI run', 14, weight=600)]
    # sessions
    y = 34
    o.append(tx(0, y + 15, 'sessions', 12, fill='var(--text-2)'))
    x = 90
    for si, (lab, runs) in enumerate([('session 1', 4), ('session 2', 5), ('session 3', 4)]):
        w = runs * 56 + 10
        o.append(box(x, y, w, 26, 'none', 'var(--text-3)'))
        o.append(tx(x + w / 2, y - 4, lab, 11, 'middle', 'var(--text-2)'))
        for r in range(runs):
            o.append(box(x + 6 + r * 56, y + 5, 48, 16, LIGHT if r else GRAY, op=0.9))
        x += w + 14
        if si == 2:
            break
    o.append(tx(x + 4, y + 17, '... x16', 12, fill='var(--text-2)'))
    o.append(tx(90, y + 42, '16 sessions (15 for UTS02) of 5 to 8 runs with pauses between runs. Blue: one run per story, 84 stories; gray: wheretheressmoke, repeated in every session', 11, fill='var(--text-3)'))
    # one run expanded
    y = 100
    x0, x1 = 90, 950
    o.append(tx(0, y + 18, 'one story', 12, fill='var(--text-2)'))
    trim = 26
    segs = [(x0, x0 + trim, GRAY, 'trim 10 TRs'), (x0 + trim, x0 + trim + 190, '#c9d9ee', 'rows 0 to 89: past only\n(no "now" here)'),
            (x0 + trim + 190, x1 - trim - 40, LIGHT, '"now" = row t, t ≥ 90 rows (180 s; 60 rows for 6 s chunk targets)'),
            (x1 - trim - 40, x1 - trim, '#c9d9ee', 'last rows\n(t+4 ≤ end)'), (x1 - trim, x1, GRAY, 'trim')]
    for a, b, c, lab in segs:
        o.append(box(a, y, b - a, 28, c, rx=2))
    o.append(tx(x0 + trim + 95, y + 46, segs[1][3], 11, 'middle', 'var(--text-2)'))
    o.append(tx((segs[2][0] + segs[2][1]) / 2, y + 18, segs[2][3], 12, 'middle', 'var(--text-1)'))
    o.append(tx(x0 + 13, y + 46, 'trim\n10 TRs', 10, 'middle', 'var(--text-3)'))
    o.append(tx(x1 - 13, y + 46, 'trim\n10 TRs', 10, 'middle', 'var(--text-3)'))
    o.append(tx(x0, y + 80, '157 to 521 rows of 2 s per story (5 to 17 min); row i is paired with the story audio at [2i+10, 2i+12) s (TextGrid time).\n'
                'Drift filter, trimming and z-scoring are done per run, so no step mixes two stories. Inputs, targets and the "past" all come from\n'
                'the same story: decoding never reaches into the previous story or session. Cross-validation splits stories (not rows) into 5 folds;\n'
                'the mismatched null pairs one story\'s text and targets with another story\'s brain from the same split.', 11, fill='var(--text-2)'))
    return ''.join(o), 262


def panel_b(y0):
    o = [tx(0, y0 + 16, 'B. One decoding sample: inputs and targets around "now" (row t), shown for 24 s of text (C = 4)', 14, weight=600)]
    L, R0, R1, px = 200, -75, 25, 7.45  # rows t-75 .. t+25 visible
    X = lambda r: L + (r - R0) * px
    y = y0 + 34
    # axis
    for s in range(-150, 51, 25):
        r = s / 2
        o.append(f'<line x1="{X(r)}" y1="{y}" x2="{X(r)}" y2="{y + 268}" stroke="var(--track)"/>')
        o.append(tx(X(r), y + 284, f'{s:+d} s' if s else 'now', 11, 'middle', 'var(--text-3)' if s else 'var(--text-1)', 600 if s == 0 else 400))
    o.append(f'<line x1="{X(0.5)}" y1="{y - 4}" x2="{X(0.5)}" y2="{y + 270}" stroke="var(--text-1)" stroke-dasharray="3 3"/>')
    lanes = [('story text (6 s chunks)', 0), ('text input', 40), ('brain input', 80), ('targets (past)', 130), ('target (future, Sec. 3.2)', 205), ('drift filter', 240)]
    for lab, dy in lanes:
        o.append(tx(L - 10, y + dy + 16, lab, 12, 'end', 'var(--text-2)'))
    # chunks
    for r in range(R0, R1, 3):
        o.append(box(X(r) + 0.5, y + 4, 3 * px - 1, 18, 'var(--track)', rx=2))
    # text input: rows t-8 .. t+3
    o.append(box(X(-8), y + 44, X(4) - X(-8), 22, BLUE, rx=3))
    o.append(tx(X(-8) - 6, y + 52, 'C most recent chunks, rows t-3C+4..t+3 (12, 24 or 48 s): mpnet embeddings', 11, 'end', 'var(--text-1)'))
    o.append(tx(X(-8) - 6, y + 66, '(+ their 40 QA answers when the targets are QA windows)', 11, 'end', 'var(--text-2)'))
    # brain rows t+1..t+4
    o.append(box(X(1), y + 84, X(5) - X(1), 22, ORANGE, rx=3))
    o.append(tx(X(1) - 6, y + 92, 'BOLD rows t+1..t+4, 2 to 8 s after now (hemodynamic lag); 10k voxels, PCA 1024 per row,', 11, 'end', 'var(--text-1)'))
    o.append(tx(X(1) - 6, y + 106, 'optionally minus the response predicted from text rows t-5..t+3 (residual brain)', 11, 'end', 'var(--text-2)'))
    # targets: 6 s chunk at d = 30 rows (60 s) and 30 s window ending d = 12 rows (24 s)
    d1 = 30
    o.append(box(X(-d1 - 2), y + 134, 3 * px, 18, DARK, rx=2))
    o.append(tx(X(-d1 - 2) - 6, y + 147, '6 s chunk E(t-d), d = 60 s', 11, 'end', 'var(--text-1)'))
    d2, W = 12, 15
    o.append(box(X(-d2 - W + 1), y + 158, W * px, 18, DARK, rx=2, op=0.55))
    o.append(tx(X(-d2 - W + 1) - 6, y + 171, 'mean over a W = 30 s window ending d = 24 s ago', 11, 'end', 'var(--text-1)'))
    o.append(tx(X(-d2 - W + 1) - 6, y + 186, '(QA answers or embeddings; W = 6, 30, 60 s; d = 0 to 120 s)', 10, 'end', 'var(--text-3)'))
    # future target: window rows t+6..t+20 (ends 40 s ahead)
    o.append(box(X(6), y + 209, X(21) - X(6), 18, 'none', DARK, rx=2, dash='4 3'))
    o.append(tx(X(6) - 6, y + 222, 'window ending 40 to 120 s ahead', 11, 'end', 'var(--text-1)'))
    # filter span around the brain rows: rows t+1-60 .. t+4+60, clipped
    a, b = max(R0, 1 - 60), min(R1, 4 + 60)
    o.append(f'<line x1="{X(a)}" y1="{y + 252}" x2="{X(b)}" y2="{y + 252}" stroke="{ORANGE}" stroke-width="2"/>')
    o.append(f'<path d="M{X(a) + 8},{y + 246} L{X(a)},{y + 252} L{X(a) + 8},{y + 258} M{X(b) - 8},{y + 246} L{X(b)},{y + 252} L{X(b) - 8},{y + 258}" fill="none" stroke="{ORANGE}" stroke-width="2"/>')
    o.append(tx(X(a) + 14, y + 246, "released responses: each row minus a quadratic fit to its BOLD ±120 s around it, mixing in past and future BOLD", 11, 'start', 'var(--text-1)'))
    return ''.join(o), y0 + 34 + 300


def panel_c(y0):
    o = [tx(0, y0 + 16, 'C. Pipeline and metric', 14, weight=600)]
    y = y0 + 30
    cols = [('1. responses (per run)', ORANGE,
             'released: motion correction,\n2nd-order Savitzky-Golay\nfilter over 240 s subtracted,\ntrim 10 TRs, z-score\n\nreprocessed (Sec. 3.1): same\nwith the 240 s filter or a\nlinear detrend instead'),
            ('2. features', BLUE,
             'text: mpnet PCA 256 per chunk\n(+ QA answers)\nbrain: top 10k voxels by\ntext-encoding r, [minus text-\nevoked response], PCA 1024\nfit on training stories or on\n16 held-out stories (Sec. 3.5.5)'),
            ('3. ridge decoders', DARK,
             'text only\nbrain + text\nnull brain + text: brain\nrolled by half the story, or\nanother story\'s brain\nα and brain weight chosen on\n20% of training stories'),
            ('4. metric', GRAY,
             'identification: correlate the\nprediction with every target of\nthe same story (overlapping ones\nexcluded); percentile rank of\nthe true one x100, chance 50\ngain = brain + text minus null,\nper story; sign-flip test')]
    w, gap = 222, 18
    for i, (t, c, body) in enumerate(cols):
        x = i * (w + gap) + 10
        o.append(box(x, y, w, 26, c, rx=4))
        o.append(tx(x + 10, y + 18, t, 12, fill='white', weight=600))
        o.append(box(x, y + 26, w, 128, 'none', 'var(--text-3)', rx=4))
        o.append(tx(x + 10, y + 44, body, 11, fill='var(--text-1)'))
        if i < 3:
            o.append(f'<path d="M{x + w + 3},{y + 13} L{x + w + gap - 3},{y + 13} M{x + w + gap - 9},{y + 8} L{x + w + gap - 3},{y + 13} L{x + w + gap - 9},{y + 18}" stroke="var(--text-2)" fill="none" stroke-width="1.5"/>')
    return ''.join(o), y + 160


def methods_svg():
    a, h1 = panel_a()
    b, h2 = panel_b(h1)
    c, h3 = panel_c(h2 + 6)
    return (f'<svg viewBox="-8 0 978 {h3 + 4}" width="100%" role="img" aria-label="Methods: recording structure, inputs and targets, pipeline" '
            f'style="font-family:system-ui,sans-serif">{a}{b}{c}</svg>')
