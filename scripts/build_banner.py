#!/usr/bin/env python3
"""
Animated terminal banner for the GitHub profile README  ->  assets/dark.svg + assets/light.svg

    python scripts/build_banner.py                           # supplied cat art (default)
    python scripts/build_banner.py --photo me.jpg            # any photo instead

Pipeline
  portrait : crop head+shoulders -> 300x340 -> autocontrast(1) -> contrast 1.3 -> UnsharpMask(3,140)
             -> background segmentation (GrabCut) -> 1-bit Floyd-Steinberg (serpentine)
             -> <path> runs, shape-rendering=crispEdges  (~16k dots, auto-tuned with --target)
  shapes   : the supplied Tux outline, a ">" (monospace glyph) and a SQL database icon.  750
             points per shape are placed by k-means (even coverage).
  travellers: 750 dots, matched logo-to-logo with optimal transport (scipy linear_sum_assignment).
  timing   : intro 3.2 s once, then a 14.2 s loop: portrait 3.0 | 1.3 | logo 2.0 | 1.3 | logo 2.0 |
             1.3 | logo 2.0 | 1.3 -> back to the portrait.  Pure CSS animation, no scripts.
"""
import argparse
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

# ---------------------------------------------------------------- geometry & timing
W, H = 1180, 610
GW, GH = 300, 340            # portrait dot grid
P = 1.5                      # dot pitch in px  -> portrait is 450 x 510
PX, PY = 27, 76              # portrait origin inside the window
CENTER = (PX + GW * P / 2, PY + GH * P / 2)
LOOP, INTRO = 14.2, 3.2
SEG = [3.0, 1.3, 2.0, 1.3, 2.0, 1.3, 2.0, 1.3]      # sums to LOOP
N_BANDS, N_GROUPS, N_TRAV, BLOCK = 94, 60, 750, 3
LOGO_BOX = {"penguin": 310, "angle": 250, "db": 300}

THEMES = {
    "dark": dict(bg="#0A101F", bar="#101B31", chrome="#22D3EE", portrait="#A78BFA", hi="#C4B5FD",
                 accent="#10B981", fg="#E2E8F0", dim="#8FA0B8", tone_invert=False),
    "light": dict(bg="#FFFFFF", bar="#E6EDF5", chrome="#0891B2", portrait="#7C3AED", hi="#6D28D9",
                  accent="#059669", fg="#0F172A", dim="#5B6B80", tone_invert=True),
}

PROFILE = dict(
    name="John Henri Claudino dos Santos",
    role="Data Analyst &amp; Software Developer",
    where="São Paulo, Brasil · Tecnologia em Banco de Dados",
    status="Building + Insights+ Development",
    stack=[
        ("toolchain", "VS Code · Git · Docker · Windows 11 · Antigravity"),
        ("languages", "TypeScript · JavaScript · Python · SQL · Java"),
        ("frontend", "HTML5 · CSS3"),
        ("backend", "Node.js · REST APIs · JSON"),
        ("database", "PostgreSQL · SAP HANA · SQL Server"),
        ("infra", "Docker · Supabase · Vercel · GitHub Actions CI/CD"),
    ],
    linkedin="linkedin.com/in/johnhenri2007",
    email="js_claudino@hotmail.com",
)


# ---------------------------------------------------------------- portrait
def make_cat():
    """Read the supplied black cat art and turn its bright contour into a dot mask."""
    ref = Path(__file__).parent.parent / "assets" / "reference_cat.png"
    if not ref.exists():
        raise FileNotFoundError(f"Missing cat reference: {ref}")
    src = ImageOps.exif_transpose(Image.open(ref)).convert("RGB")
    # The source is a tall black-on-black illustration; crop away the empty upper area.
    src = src.crop((0, int(src.height * .27), src.width, src.height))
    src = ImageOps.fit(src, (GW, GH), method=Image.Resampling.LANCZOS, centering=(.58, .48))
    gray = ImageOps.autocontrast(ImageOps.grayscale(src), cutoff=1)
    edges = gray.filter(ImageFilter.FIND_EDGES)
    # Keep the contour and whiskers visible while excluding the black background.
    mask = edges.point(lambda v: 255 if v >= 24 else 0).filter(ImageFilter.MaxFilter(3))
    art = ImageOps.autocontrast(gray, cutoff=1)
    return art.convert("RGB"), mask


def crop_head_shoulders(im, crop):
    if crop:
        return im.crop(crop)
    try:
        import cv2
        g = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
        cas = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cas.detectMultiScale(g, 1.1, 5, minSize=(80, 80))
        if len(faces):
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            bw = min(fw * 3.4, im.width)               # wide enough for shoulders, not a tight face crop
            bh = bw * GH / GW
            if bh > im.height:
                bh, bw = im.height, im.height * GW / GH
            x0 = min(max(fx + fw / 2 - bw / 2, 0), im.width - bw)
            y0 = min(max(fy + fh / 2 - bh * 0.38, 0), im.height - bh)
            return im.crop((int(x0), int(y0), int(x0 + bw), int(y0 + bh)))
    except Exception as e:                                # noqa: BLE001
        print("face detection unavailable:", e, file=sys.stderr)
    bw = im.width
    bh = bw * GH / GW
    if bh > im.height:
        bh, bw = im.height, im.height * GW / GH
    x0, y0 = (im.width - bw) / 2, (im.height - bh) * 0.1
    return im.crop((int(x0), int(y0), int(x0 + bw), int(y0 + bh)))


def segment(im):
    """Subject mask (True = person) via GrabCut; largest blob only."""
    try:
        import cv2
        a = np.asarray(im)[..., ::-1].copy()
        m = np.full((GH, GW), cv2.GC_PR_BGD, np.uint8)
        m[int(GH * .03):, int(GW * .05):int(GW * .95)] = cv2.GC_PR_FGD
        m[int(GH * .22):, int(GW * .3):int(GW * .7)] = cv2.GC_FGD
        m[:4, :] = m[:, :3] = m[:, -3:] = cv2.GC_BGD
        bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
        cv2.grabCut(a, m, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
        fg = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(fg)
        if n > 1:
            fg = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
        return fg.astype(bool)
    except Exception as e:                                # noqa: BLE001
        print("segmentation failed, keeping the whole frame:", e, file=sys.stderr)
        return np.ones((GH, GW), bool)


def fs_dither(a):
    """1-bit Floyd-Steinberg, serpentine scan. a: float 0..1 (1 = dot)."""
    a = a.astype(float).copy()
    h, w = a.shape
    out = np.zeros((h, w), bool)
    for y in range(h):
        xs, d = (range(w), 1) if y % 2 == 0 else (range(w - 1, -1, -1), -1)
        for x in xs:
            old = a[y, x]
            new = 1.0 if old > 0.5 else 0.0
            out[y, x] = new > 0
            e = old - new
            nx = x + d
            if 0 <= nx < w:
                a[y, nx] += e * 7 / 16
            if y + 1 < h:
                if 0 <= x - d < w:
                    a[y + 1, x - d] += e * 3 / 16
                a[y + 1, x] += e * 5 / 16
                if 0 <= nx < w:
                    a[y + 1, nx] += e * 1 / 16
    return out


def tone_map(im):
    g = ImageOps.grayscale(im)
    g = ImageOps.autocontrast(g, cutoff=1)
    g = ImageEnhance.Contrast(g).enhance(1.3)
    g = g.filter(ImageFilter.UnsharpMask(radius=3, percent=140, threshold=0))
    return np.asarray(g, float) / 255


def portrait_bits(tone, mask, invert, target):
    """Dither; the gamma is searched so the dot count lands near `target`."""
    a0 = (1 - tone) if invert else tone
    lo, hi, best = 0.3, 14.0, None
    for _ in range(9):
        g = (lo * hi) ** 0.5
        bits = fs_dither((a0 ** g) * mask) & mask         # background hard-cleared
        best = bits
        if bits.sum() > target:
            lo = g
        else:
            hi = g
    return best


# ---------------------------------------------------------------- logos (traced, not drawn)
def _mono_bold(size):
    fonts = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
             "C:/Windows/Fonts/consolab.ttf", "/System/Library/Fonts/Menlo.ttc"]
    path = next((f for f in fonts if Path(f).exists()), None)
    if path is None:
        raise SystemExit("no monospace bold font found")
    return ImageFont.truetype(path, size)


def mask_from_glyph(ch=">", size=600):
    im = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(im)
    f = _mono_bold(int(size * 0.9))
    b = d.textbbox((0, 0), ch, font=f)
    d.text(((size - (b[2] - b[0])) / 2 - b[0], (size - (b[3] - b[1])) / 2 - b[1]), ch, fill=255, font=f)
    return np.asarray(im) > 128


def penguin_mask(size=600):
    """Use the actual Tux reference as a line mask for the animated penguin dots."""
    ref = Path(__file__).parent.parent / "assets" / "reference_tux.png"
    if not ref.exists():
        raise FileNotFoundError(f"Missing Tux raster reference: {ref}")
    im = ImageOps.fit(Image.open(ref).convert("RGB"), (size, size),
                      method=Image.Resampling.LANCZOS, centering=(.5, .5))
    gray = ImageOps.grayscale(im)
    # The supplied SVG is black line art on white. Keep its contours and facial details.
    lines = gray.point(lambda v: 255 if v < 205 else 0).filter(ImageFilter.MaxFilter(3))
    return np.asarray(lines) > 127


def db_mask(size=600):
    """Generic SQL database symbol: three stacked tiers + the letters SQL."""
    m = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(m)
    cx, rx, ry, w, top, bot = 300, 175, 48, 18, 70, 380
    d.ellipse([cx - rx, top - ry, cx + rx, top + ry], outline=255, width=w)
    for x in (cx - rx, cx + rx):
        d.line([(x, top), (x, bot)], fill=255, width=w)
    for k in (1, 2, 3):
        y = top + (bot - top) * k // 3
        d.arc([cx - rx, y - ry, cx + rx, y + ry], 0, 180, fill=255, width=w)
    f = _mono_bold(150)
    b = d.textbbox((0, 0), "SQL", font=f)
    d.text(((size - (b[2] - b[0])) / 2 - b[0], 470 - b[1]), "SQL", fill=255, font=f)
    return np.asarray(m) > 128


def sample_shape(mask, n, box, seed):
    """n well-spread points inside the traced shape, scaled to `box` px and centred on the portrait."""
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(float)
    rng = np.random.default_rng(seed)
    sub = pts[rng.choice(len(pts), min(len(pts), 40000), replace=False)]
    np.random.seed(seed)
    cent, _ = kmeans2(sub, n, iter=10, minit="++")
    bad = np.isnan(cent).any(1)
    cent[bad] = sub[rng.choice(len(sub), bad.sum())]
    cent = pts[cKDTree(pts).query(cent)[1]]               # snap back onto the shape
    c = np.array([(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2])
    s = box / max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
    return (cent - c) * s + np.array(CENTER)


def plan_travellers(bits, logos, seed=7):
    """Positions per stage for every dot: portrait -> logo1 -> logo2 -> logo3 -> portrait (OT matched)."""
    ys, xs = np.nonzero(bits)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(xs), min(N_TRAV, len(xs)), replace=False)
    p0 = np.column_stack([PX + (xs[pick] + .5) * P, PY + (ys[pick] + .5) * P])
    cur, stages = p0, [p0]
    for tgt in logos + [p0]:
        cost = ((cur[:, None, :] - tgt[None, :, :]) ** 2).sum(-1)
        _, col = linear_sum_assignment(cost)
        cur = tgt[col]
        stages.append(cur)
    return stages


# ---------------------------------------------------------------- svg
def runs(row):
    out, i, n = [], 0, len(row)
    while i < n:
        if row[i]:
            j = i
            while j < n and row[j]:
                j += 1
            out.append((i, j - i))
            i = j
        else:
            i += 1
    return out


def f1(v):
    return f"{v:.1f}".rstrip("0").rstrip(".") if v else "0"


def build_svg(theme, bits, stages):
    T = THEMES[theme]
    rnd = random.Random(11)
    ts = [0]
    for s in SEG:
        ts.append(ts[-1] + s)
    pc = [round(t / LOOP * 100, 2) for t in ts]
    a, b, c, d, e, f, g = pc[1], pc[2], pc[3], pc[4], pc[5], pc[6], pc[7]
    dots = int(bits.sum())

    # ---- portrait bands (loop layer)
    bands = []
    for bi in range(N_BANDS):
        r0, r1 = 2 * round(bi * GH / N_BANDS / 2), 2 * round((bi + 1) * GH / N_BANDS / 2)   # even rows -> whole-pixel band edges
        segs = []
        for r in range(r0, r1):
            segs += [f"M{x} {r + .5:g}h{n}" for x, n in runs(bits[r])]
        if segs:
            dx = (rnd.random() * 5 + 2) * (1 if bi % 2 else -1) / P * 1.0
            bands.append(f'<path class="b" style="--x:{dx:.1f}px;--d:{rnd.random() * .5:.2f}s" d="{"".join(segs)}"/>')

    # ---- intro mask: random 3x3 blocks split in ~60 interleaved groups
    bh, bw = -(-GH // BLOCK), -(-GW // BLOCK)
    pad = np.zeros((bh * BLOCK, bw * BLOCK), bool)
    pad[:GH, :GW] = bits
    lit = pad.reshape(bh, BLOCK, bw, BLOCK).any(axis=(1, 3))
    grp = np.random.default_rng(3).integers(0, N_GROUPS, (bh, bw))
    gpaths = [[] for _ in range(N_GROUPS)]
    for by in range(bh):
        bx = 0
        while bx < bw:
            if lit[by, bx]:
                gi, n = grp[by, bx], 1
                while bx + n < bw and lit[by, bx + n] and grp[by, bx + n] == gi:
                    n += 1
                gpaths[gi].append(f"M{bx * BLOCK} {by * BLOCK + BLOCK / 2:g}h{n * BLOCK}")
                bx += n
            else:
                bx += 1
    mask = "".join(
        f'<path class="ig" style="--d:{.15 + i / N_GROUPS * 1.05:.2f}s" d="{"".join(p)}"/>'
        for i, p in enumerate(gpaths) if p)

    # ---- travellers
    p0 = stages[0]
    trav = []
    for i in range(len(p0)):
        o = [stages[k][i] - p0[i] for k in range(1, 5)]
        v = ";".join(f"--{n}:{f1(q[0])}px,{f1(q[1])}px" for n, q in zip("abcd", o))
        trav.append(f'<circle class="t" cx="{f1(p0[i][0])}" cy="{f1(p0[i][1])}" r="1.3" style="{v}"/>')

    # ---- text
    lines, y, k = [], 92, 0

    def ln(y_, inner, cls="ln"):
        nonlocal k
        k += 1
        lines.append(f'<g class="{cls}" style="--d:{.25 + k * .13:.2f}s">{inner}</g>')

    pr = lambda y_, t: ln(y_, f'<text x="520" y="{y_}" class="dm">$ <tspan class="ch">{t}</tspan></text>')
    pr(92, "whoami")
    ln(134, f'<text x="520" y="134" class="nm">{PROFILE["name"]}</text>')
    ln(162, f'<text x="520" y="162" class="rl">{PROFILE["role"]}</text>')
    ln(186, f'<text x="520" y="186" class="dm">{PROFILE["where"]}</text>')
    pr(228, "status")
    ln(252, f'<circle cx="525" cy="247" r="4" class="ac pulse"/><text x="540" y="252" class="fg">{PROFILE["status"]}</text>')
    pr(298, "cat stack.json")
    y = 324
    for lab, val in PROFILE["stack"]:
        ln(y, f'<text x="520" y="{y}" class="ch">{lab}</text><text x="632" y="{y}" class="fg">{val}</text>')
        y += 26
    pr(y + 24, "contact")
    ln(y + 50, f'<text x="520" y="{y + 50}" class="ch">linkedin</text><text x="632" y="{y + 50}" class="fg">{PROFILE["linkedin"]}</text>')
    ln(y + 76, f'<text x="520" y="{y + 76}" class="ch">email</text><text x="632" y="{y + 76}" class="fg">{PROFILE["email"]}</text>')
    ln(y + 116, f'<text x="520" y="{y + 116}" class="dm">$ <tspan class="cur ac">█</tspan></text>')

    css = f"""
text{{font-family:'JetBrains Mono','Fira Code','SF Mono',Consolas,'DejaVu Sans Mono',monospace;font-size:13.5px}}
.fg{{fill:{T['fg']}}}.dm{{fill:{T['dim']}}}.ch{{fill:{T['chrome']}}}.ac{{fill:{T['accent']}}}
.nm{{fill:{T['fg']};font-size:25px;font-weight:700}}.rl{{fill:{T['accent']};font-size:15.5px;font-weight:600}}
.ttl{{fill:{T['dim']};font-size:12.5px}}.lbl{{fill:{T['chrome']};font-size:11px;letter-spacing:.04em}}
.ln{{animation:fi .6s ease-out backwards;animation-delay:var(--d)}}
@keyframes fi{{from{{opacity:0;transform:translateX(-6px)}}}}
.cur{{animation:bl 1.1s steps(1) infinite}}@keyframes bl{{50%{{opacity:0}}}}
.pulse{{animation:pl 2s ease-in-out infinite}}@keyframes pl{{50%{{opacity:.3}}}}
.ig{{animation:ig .9s ease-out backwards;animation-delay:var(--d)}}@keyframes ig{{from{{opacity:0}}}}
.pg{{animation:pf {LOOP}s linear {INTRO}s infinite}}
@keyframes pf{{0%,{a}%{{opacity:1}}{b}%,{g}%{{opacity:.13}}100%{{opacity:1}}}}
.b{{animation:dr {LOOP}s ease-in-out calc({INTRO}s + var(--d)) infinite}}
@keyframes dr{{0%,{a}%{{transform:translate(0,0)}}{b}%{{transform:translate(var(--x),0)}}{round((c + d) / 2, 2)}%{{transform:translate(calc(var(--x) * -.7),0)}}{g}%{{transform:translate(var(--x),0)}}100%{{transform:translate(0,0)}}}}
.tg{{animation:tin {INTRO}s linear 1}}@keyframes tin{{0%,99%{{opacity:0}}100%{{opacity:1}}}}
.t{{fill:{T['hi']};animation:tv {LOOP}s cubic-bezier(.65,0,.35,1) {INTRO}s infinite,tr {LOOP}s linear {INTRO}s infinite}}
@keyframes tv{{0%,{a}%{{transform:translate(0,0)}}{b}%,{c}%{{transform:translate(var(--a))}}{d}%,{e}%{{transform:translate(var(--b))}}{f}%,{g}%{{transform:translate(var(--c))}}100%{{transform:translate(var(--d))}}}}
@keyframes tr{{0%,{a}%{{r:1px}}{b}%,{g}%{{r:1.9px}}100%{{r:1px}}}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}
"""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="profile.sh -live: John Henri, Data Analyst and Software Developer, with an animated cat">
<!-- {dots} portrait dots · {len(p0)} travellers · generated by scripts/build_banner.py ({theme}) -->
<style>{css}</style>
<defs>
<clipPath id="win"><rect width="{W}" height="{H}" rx="14"/></clipPath>
<mask id="reveal" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{H}"><g transform="translate({PX} {PY}) scale({P})" fill="none" stroke="#fff" stroke-width="{BLOCK}" shape-rendering="crispEdges">{mask}</g></mask>
</defs>
<g clip-path="url(#win)">
<rect width="{W}" height="{H}" fill="{T['bg']}"/>
<rect width="{W}" height="38" fill="{T['bar']}"/>
<circle cx="24" cy="19" r="6" fill="#FF5F57"/><circle cx="46" cy="19" r="6" fill="#FEBC2E"/><circle cx="68" cy="19" r="6" fill="#28C840"/>
<text x="{W / 2}" y="23.5" text-anchor="middle" class="ttl">profile.sh -live</text>
<line x1="0" y1="38.5" x2="{W}" y2="38.5" stroke="{T['chrome']}" stroke-opacity=".35"/>
<rect x="18" y="52" width="468" height="544" rx="6" fill="none" stroke="{T['chrome']}" stroke-opacity=".5"/>
<text x="30" y="68" class="lbl">cat.dither</text><text x="474" y="68" text-anchor="end" class="lbl" opacity=".6">{GW}x{GH} · 1-bit</text>
<line x1="504" y1="60" x2="504" y2="590" stroke="{T['chrome']}" stroke-opacity=".18"/>
<g mask="url(#reveal)"><g class="pg" transform="translate({PX} {PY}) scale({P})" fill="none" stroke="{T['portrait']}" stroke-width="1.12" shape-rendering="crispEdges">{"".join(bands)}</g></g>
<g class="tg">{"".join(trav)}</g>
{"".join(lines)}
</g>
<rect x=".5" y=".5" width="{W - 1}" height="{H - 1}" rx="14" fill="none" stroke="{T['chrome']}" stroke-opacity=".5"/>
</svg>
"""


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photo")
    ap.add_argument("--mask", help="optional subject mask (white = person); skips GrabCut")
    ap.add_argument("--crop", help="x0,y0,x1,y1 crop box in the original photo")
    ap.add_argument("--target", type=int, default=16000, help="approx. portrait dot count")
    ap.add_argument("--out", default=str(Path(__file__).parent.parent / "assets"))
    a = ap.parse_args()

    if a.photo:
        im = ImageOps.exif_transpose(Image.open(a.photo)).convert("RGB")
        im = crop_head_shoulders(im, tuple(map(int, a.crop.split(","))) if a.crop else None).resize((GW, GH), Image.LANCZOS)
        mask = (np.asarray(Image.open(a.mask).convert("L").resize((GW, GH))) > 127) if a.mask else segment(im)
    else:
        im, m = make_cat()
        im = im.resize((GW, GH), Image.LANCZOS)
        mask = np.asarray(m.resize((GW, GH), Image.LANCZOS)) > 127

    tone = tone_map(im)
    shapes = [("penguin", penguin_mask()), ("angle", mask_from_glyph(">")), ("db", db_mask())]
    logo_pts = [sample_shape(m_, N_TRAV, LOGO_BOX[n], 5 + i) for i, (n, m_) in enumerate(shapes)]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for theme, T in THEMES.items():
        bits = portrait_bits(tone, mask, T["tone_invert"], a.target)
        svg = build_svg(theme, bits, plan_travellers(bits, logo_pts))
        (out / f"{theme}.svg").write_text(svg, encoding="utf-8")
        print(f"{theme}.svg  {len(svg) / 1024:.0f} KB  {int(bits.sum())} dots")


if __name__ == "__main__":
    main()
