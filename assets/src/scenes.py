"""Manim scenes for the README visuals.

Render everything with:  ./assets/src/render.sh
(needs `pip install manim` and `brew install ffmpeg cairo pango pkg-config`)
"""
from manim import *

# ---------- palette (GitHub-dark friendly) ----------
BG = "#0d1117"
CARD = "#161b22"
BORDER = "#30363d"
FG = "#e6edf3"
MUTED = "#8b949e"
TEAL = "#2dd4bf"
VIOLET = "#a78bfa"
AMBER = "#fbbf24"
PINK = "#f472b6"
BLUE = "#60a5fa"
GREEN = "#4ade80"
ACCENTS = [TEAL, BLUE, VIOLET, PINK, AMBER, GREEN]

SANS = "Avenir Next"
MONO = "Menlo"

config.background_color = BG


class Base(Scene):
    """Keep frame height fixed and derive frame width from the pixel aspect ratio,
    so wide/square renders aren't cropped."""
    FRAME_H = 8.0

    def __init__(self, **kw):
        config.frame_height = self.FRAME_H
        config.frame_width = self.FRAME_H * config.pixel_width / config.pixel_height
        super().__init__(**kw)


def T(s, size=28, color=FG, font=SANS, weight=NORMAL):
    return Text(s, font=font, font_size=size, color=color, weight=weight)


def card(w, h, stroke=BORDER, fill=CARD, r=0.18, sw=2, op=1.0):
    return RoundedRectangle(
        corner_radius=r, width=w, height=h,
        stroke_color=stroke, stroke_width=sw,
        fill_color=fill, fill_opacity=op,
    )


def token_box(s, color, size=30, pad=0.22, h=0.62, font=MONO):
    t = T(s, size=size, color=FG, font=font)
    box = card(max(t.width + pad * 2, h), h, stroke=color, fill=color, r=0.1, op=0.18)
    t.move_to(box)
    return VGroup(box, t)


# =====================================================================
# 1. Hero banner (animated GIF)
# =====================================================================
class Hero(Base):
    def construct(self):
        fw = config.frame_width
        # --- left: title block ---
        title = T("local-llm", size=120, font=MONO, weight=BOLD)
        title.set_color_by_gradient(TEAL, VIOLET)
        sub1 = T("a tiny language model, built from scratch", size=40, color=FG)
        sub2 = T("MacBook Air  ·  M5  ·  16 GB  ·  zero pretrained weights", size=30, color=MUTED)
        pills = VGroup(*[
            token_box(s, c, size=22, h=0.5, font=SANS)
            for s, c in zip(["MLX", "PyTorch", "BPE", "RoPE", "SwiGLU", "KV cache"], ACCENTS)
        ]).arrange(RIGHT, buff=0.18)
        left = VGroup(title, sub1, sub2, pills).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        left.move_to([-fw / 4 - 0.4, 0, 0])

        # --- right: next-token prediction ---
        cx = fw / 4 + 0.6
        words = ["Once", "upon", "a"]
        toks = VGroup(*[token_box(w, ACCENTS[i], size=30) for i, w in enumerate(words)])
        toks.arrange(DOWN, buff=0.28, aligned_edge=LEFT).move_to([cx - 4.3, 0.45, 0])
        slot = toks[-1].get_center() + DOWN * 0.9

        layers = VGroup(*[
            card(0.55, 4.6, stroke=c, fill=c, r=0.12, op=0.12)
            for c in [TEAL, BLUE, VIOLET, PINK]
        ]).arrange(RIGHT, buff=0.22).move_to([cx - 0.4, 0, 0])
        layer_lbl = T("transformer × N", size=22, color=MUTED).next_to(layers, DOWN, buff=0.22)

        wires = VGroup(*[
            Line(t.get_right(), layers[0].get_left() + UP * (0.9 - 0.9 * i),
                 stroke_color=BORDER, stroke_width=2)
            for i, t in enumerate(toks)
        ])

        cands = [("time", 0.82, AMBER), ("day", 0.10, MUTED), ("hill", 0.05, MUTED)]
        bars = VGroup()
        for w, p, c in cands:
            lbl = T(w, size=26, font=MONO, color=FG)
            bar = Rectangle(width=2.6 * p + 0.05, height=0.32, stroke_width=0,
                            fill_color=c, fill_opacity=0.9)
            pct = T(f"{int(p * 100)}%", size=20, color=MUTED)
            row = VGroup(lbl, bar, pct)
            lbl.move_to(ORIGIN, aligned_edge=RIGHT)
            bar.next_to(lbl, RIGHT, buff=0.2, aligned_edge=ORIGIN).align_to(lbl, DOWN).shift(UP * 0.02)
            bar.move_to([lbl.get_right()[0] + 0.2 + bar.width / 2, lbl.get_center()[1], 0])
            pct.next_to(bar, RIGHT, buff=0.12)
            bars.add(row)
        bars.arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([cx + 3.7, 0.3, 0])
        out_lbl = T("next token", size=22, color=MUTED).next_to(bars, UP, buff=0.3)

        self.add(left, toks, layers, layer_lbl, wires)

        # forward pass pulse
        self.wait(0.4)
        for t in toks:
            self.play(Indicate(t, color=FG, scale_factor=1.08), run_time=0.22)
        for L in layers:
            self.play(L.animate.set_fill(opacity=0.65), run_time=0.18)
            self.play(L.animate.set_fill(opacity=0.12), run_time=0.12)
        self.play(FadeIn(out_lbl), LaggedStart(*[GrowFromEdge(b, LEFT) for b in bars], lag_ratio=0.2),
                  run_time=0.8)
        self.play(Indicate(bars[0], color=AMBER, scale_factor=1.1), run_time=0.5)

        # append the predicted token
        new = token_box("time", AMBER, size=30)
        new.move_to(bars[0][0]).align_to(bars[0][0], LEFT)
        self.play(new.animate.move_to(slot).align_to(toks, LEFT), run_time=0.8)
        wire = Line(new.get_right(), layers[0].get_left() + DOWN * 1.8,
                    stroke_color=BORDER, stroke_width=2)
        self.play(Create(wire), run_time=0.3)
        self.wait(1.0)
        # reset for a seamless loop
        self.play(FadeOut(new), FadeOut(wire), FadeOut(bars), FadeOut(out_lbl), run_time=0.5)
        self.wait(0.2)


# =====================================================================
# 2. Pipeline overview (static PNG)
# =====================================================================
class Pipeline(Base):
    def construct(self):
        stages = [
            ("Data", "TinyStories", TEAL),
            ("Tokenizer", "BPE · SentencePiece", BLUE),
            ("Pipeline", "memmap · packing", VIOLET),
            ("Model", "GPT-2 → Llama", PINK),
            ("Training", "MLX · PyTorch", AMBER),
            ("Inference", "KV cache · int4", GREEN),
            ("Eval", "bpb · LLM judge", TEAL),
        ]
        nodes = VGroup()
        for i, (name, tool, c) in enumerate(stages):
            box = card(2.95, 2.2, stroke=c, sw=3)
            num = T(f"{i + 1:02d}", size=26, color=c, font=MONO, weight=BOLD)
            nm = T(name, size=34, weight=BOLD)
            tl = T(tool, size=19, color=MUTED)
            inner = VGroup(num, nm, tl).arrange(DOWN, buff=0.18).move_to(box)
            nodes.add(VGroup(box, inner))
        nodes.arrange(RIGHT, buff=0.55).move_to(UP * 0.9)
        arrows = VGroup(*[
            Arrow(nodes[i].get_right(), nodes[i + 1].get_left(), buff=0.06,
                  stroke_width=4, color=MUTED, max_tip_length_to_length_ratio=0.35)
            for i in range(len(nodes) - 1)
        ])

        journal = card(nodes.width, 1.0, stroke=AMBER, fill=AMBER, op=0.10, sw=2)
        journal.next_to(nodes, DOWN, buff=1.0)
        jt = VGroup(
            T("JOURNAL.md", size=30, font=MONO, color=AMBER, weight=BOLD),
            T("hypothesis  →  one change  →  measure  →  why  →  next question", size=26, color=FG),
        ).arrange(RIGHT, buff=0.6).move_to(journal)
        taps = VGroup(*[
            DashedLine(n.get_bottom(), [n.get_center()[0], journal.get_top()[1], 0],
                       dash_length=0.1, stroke_color=AMBER, stroke_width=2, stroke_opacity=0.7)
            for n in nodes
        ])
        self.add(nodes, arrows, taps, journal, jt)


# =====================================================================
# 4. Tokenization comparison (static PNG)
# =====================================================================
class Tokenization(Base):
    def construct(self):
        sentence = "The dragon was unbelievably sleepy."
        rows = [
            ("characters", [c if c != " " else "␣" for c in sentence], 0.0),
            ("BPE subwords", ["The", "␣dragon", "␣was", "␣un", "believ", "ably", "␣sleep", "y", "."], 0.0),
            ("words", ["The", "dragon", "was", "unbelievably", "sleepy", "."], 0.0),
        ]
        groups = VGroup()
        for r, (name, toks, _) in enumerate(rows):
            small = name == "characters"
            boxes = VGroup(*[
                token_box(t, ACCENTS[i % len(ACCENTS)], size=24 if small else 30,
                          pad=0.08 if small else 0.2, h=0.62)
                for i, t in enumerate(toks)
            ]).arrange(RIGHT, buff=0.06 if small else 0.12)
            head = VGroup(
                T(name, size=30, weight=BOLD),
                T(f"{len(toks)} tokens", size=26, color=ACCENTS[(r * 2) % 6], font=MONO),
            ).arrange(RIGHT, buff=0.4)
            g = VGroup(head, boxes).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
            groups.add(g)
        groups.arrange(DOWN, aligned_edge=LEFT, buff=0.55)
        if groups.width > config.frame_width - 1:
            groups.scale_to_fit_width(config.frame_width - 1)
        groups.move_to(UP * 0.35)
        cap = T("fewer tokens per sentence  ↔  bigger vocabulary  ↔  more embedding parameters"
                "      (illustrative split)", size=22, color=MUTED)
        cap.to_edge(DOWN, buff=0.35)
        self.add(groups, cap)


# =====================================================================
# 5. Architecture evolution (static PNG)
# =====================================================================
class Architecture(Base):
    def construct(self):
        rows = [  # bottom -> top
            ("token emb + learned pos", "token emb  (pos via RoPE)", "1"),
            ("LayerNorm", "RMSNorm", "2"),
            ("Multi-Head Attention", "GQA + RoPE + QK-norm", "1·7·8"),
            ("LayerNorm", "RMSNorm", "2"),
            ("GELU MLP", "SwiGLU MLP", "4"),
            ("LM head  (untied)", "LM head  (tied)", "6"),
        ]
        W, H, gap = 4.6, 0.78, 0.26
        xl, xr = -3.6, 3.6
        left, right, mids = VGroup(), VGroup(), VGroup()
        for i, (a, b, n) in enumerate(rows):
            y = -3.0 + i * (H + gap)
            changed = a != b
            lb = card(W, H, stroke=BORDER, sw=2)
            lt = T(a, size=24, color=MUTED if changed else FG)
            left.add(VGroup(lb, lt.move_to(lb)).move_to([xl, y, 0]))
            c = ACCENTS[i % len(ACCENTS)]
            rb = card(W, H, stroke=c, fill=c, op=0.14, sw=3)
            rt = T(b, size=24, weight=BOLD)
            right.add(VGroup(rb, rt.move_to(rb)).move_to([xr, y, 0]))
            arr = Arrow([xl + W / 2 + 0.1, y, 0], [xr - W / 2 - 0.1, y, 0], buff=0,
                        stroke_width=3, color=c, max_tip_length_to_length_ratio=0.12)
            tag = T(f"#{n}", size=20, color=c, font=MONO).next_to(arr, UP, buff=0.05)
            mids.add(VGroup(arr, tag))

        def bracket(col):
            block = VGroup(*col[1:5])
            br = DashedVMobject(
                RoundedRectangle(corner_radius=0.2, width=W + 0.5,
                                 height=block.height + 0.35, stroke_color=MUTED, stroke_width=2),
                num_dashes=60,
            ).move_to(block)
            return br

        bl, brr = bracket(left), bracket(right)
        nl = T("× N", size=24, color=MUTED, font=MONO).next_to(bl, LEFT, buff=0.15)
        nr = T("× N", size=24, color=MUTED, font=MONO).next_to(brr, RIGHT, buff=0.15)

        hl = T("GPT-2 baseline", size=34, weight=BOLD, color=MUTED).next_to(left, UP, buff=0.4)
        hr = T("Llama-style v2", size=34, weight=BOLD).next_to(right, UP, buff=0.4)
        hr.set_color_by_gradient(TEAL, VIOLET)
        hm = T("ablation #", size=20, color=MUTED).move_to([0, hl.get_center()[1], 0])
        self.add(bl, brr, nl, nr, left, right, mids, hl, hr, hm)


# =====================================================================
# 6. Roadmap (static PNG, gantt-style)
# =====================================================================
class Roadmap(Base):
    def construct(self):
        rows = [
            ("CP 0–2", "Setup, data, tokenizers", "uv · TinyStories · BPE", 1, 1, TEAL),
            ("CP 3–4", "Pipeline, baseline, frameworks", "memmap · MLX vs PyTorch", 2, 2, BLUE),
            ("CP 5", "Training dynamics", "LR · schedules · AdamW vs Muon", 3, 3, VIOLET),
            ("CP 6", "Architecture ablations", "RoPE · RMSNorm · SwiGLU · GQA", 4, 5, PINK),
            ("CP 7–8", "Scaling and inference", "scaling laws · KV cache · int4", 6, 6, AMBER),
            ("CP 9–11", "Eval, instruct, write-up", "bpb · LLM judge · report", 7, 7, GREEN),
        ]
        weeks = 7
        fw = config.frame_width
        gx0, gx1 = -1.9, fw / 2 - 0.6          # grid x-range
        cw = (gx1 - gx0) / weeks
        lx = -fw / 2 + 0.6                     # label column left edge
        top, step, bh = 2.35, 1.05, 0.78

        # week headers + grid lines
        grid = VGroup()
        for w in range(weeks):
            x = gx0 + (w + 0.5) * cw
            grid.add(T(f"W{w + 1}", size=26, color=MUTED, font=MONO).move_to([x, top + 0.95, 0]))
        for w in range(weeks + 1):
            x = gx0 + w * cw
            grid.add(DashedLine([x, top + 0.55, 0], [x, top - (len(rows) - 1) * step - 0.55, 0],
                                dash_length=0.08, stroke_color=BORDER, stroke_width=2))

        bars, labels = VGroup(), VGroup()
        for i, (cp, name, hint, w0, w1, c) in enumerate(rows):
            y = top - i * step
            # label column
            head = VGroup(
                T(cp, size=24, color=c, font=MONO, weight=BOLD),
                T(name, size=28, weight=BOLD),
            ).arrange(RIGHT, buff=0.3)
            sub = T(hint, size=20, color=MUTED)
            lab = VGroup(head, sub).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
            lab.move_to([lx, y, 0], aligned_edge=LEFT)
            labels.add(lab)
            # bar
            x0, x1 = gx0 + (w0 - 1) * cw + 0.08, gx0 + w1 * cw - 0.08
            bar = card(x1 - x0, bh, stroke=c, fill=c, op=0.18, sw=3, r=0.14)
            bar.move_to([(x0 + x1) / 2, y, 0])
            span = w1 - w0 + 1
            txt = T(f"{span} week{'s' if span > 1 else ''}", size=20, color=FG).move_to(bar)
            bars.add(VGroup(bar, txt))

        # highlight the main part
        star = T("★ main part", size=20, color=PINK, weight=BOLD)
        star.next_to(bars[3], RIGHT, buff=0.15)
        if star.get_right()[0] > fw / 2 - 0.1:
            star.next_to(bars[3], DOWN, buff=0.08)

        # "now" marker
        nx = gx0 + 0.02
        now_line = Line([nx, top + 0.55, 0], [nx, top - (len(rows) - 1) * step - 0.55, 0],
                        stroke_color=AMBER, stroke_width=4)
        now_lbl = T("now", size=20, color=AMBER, font=MONO, weight=BOLD).next_to(now_line, UP, buff=0.08)
        now_lbl.shift(LEFT * 0.55 + DOWN * 0.15)

        self.add(grid, bars, labels, now_line, now_lbl, star)
