"""Présentation Manim Slides : la backpropagation d'un neurone linéaire.

Rendu        : manim-slides render -ql backpropagation.py BackpropagationSlides
Présentation : manim-slides present BackpropagationSlides
"""

import manimpango
import numpy as np
from manim import *
from manim_slides import Slide

from train_neuron import train_neuron

# LaTeX léger : amsmath et amssymb suffisent.
LEAN_TEX = TexTemplate()
LEAN_TEX.documentclass = r"\documentclass[preview]{standalone}"
LEAN_TEX.preamble = "\\usepackage{amsmath}\n\\usepackage{amssymb}"
config.tex_template = LEAN_TEX

# Deux couleurs seulement : bleu = passage avant, orange = erreur et gradients.
BG, PANEL, FG, MUTED = "#0E1424", "#161E38", "#F2F5FF", "#8A94B8"
BLUE, ORANGE = "#5AB0FF", "#FF8A5B"

_fonts = manimpango.list_fonts()
FONT = "Ubuntu" if "Ubuntu" in _fonts else "Sans"
MONO = "Source Code Pro" if "Source Code Pro" in _fonts else "Monospace"

# Jeu de données : y ≈ 2x + 1 + bruit.
XS = np.array([-2.3, -1.6, -0.9, -0.3, 0.4, 1.0, 1.7, 2.3])
YS = 2 * XS + 1 + np.array([0.5, -0.6, 0.4, 0.7, -0.5, 0.35, -0.45, 0.3])
LR = 0.08

FULL_CODE = """def train_neuron(features, labels, weights, bias, learning_rate, epochs):
    losses = []
    for _ in range(epochs):
        predictions = features @ weights + bias
        errors = predictions - labels
        losses.append(np.mean(errors ** 2))

        m = len(labels)
        grad_w = (2 / m) * features.T @ errors
        grad_b = (2 / m) * np.sum(errors)

        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b
    return weights, bias, losses"""


# ----------------------------------------------------------------------------- outils
def T(text, size=30, color=FG, **kwargs):
    return Text(text, font=FONT, font_size=size, color=color, **kwargs)


def tex(s, size=40, color=FG):
    return MathTex(s, font_size=size, color=color)


def fr(x):
    """Nombre avec deux décimales."""
    return f"{x:.2f}"


def fit(mob, width):
    if mob.width > width:
        mob.scale_to_fit_width(width)
    return mob


def frame(mob, color=BLUE, buff=0.25):
    """Cadre arrondi pour mettre en valeur un résultat important."""
    return SurroundingRectangle(mob, color=color, buff=buff, corner_radius=0.15, stroke_width=3)


def heading(text):
    title = T(text, 40, weight=BOLD)
    rule = Line(ORIGIN, RIGHT, stroke_width=5, color=BLUE)
    return VGroup(title, rule).arrange(DOWN, aligned_edge=LEFT, buff=0.15).to_corner(UL, buff=0.6)


def code(src, size=22, width=6.6):
    block = Code(
        code_string=src,
        language="python",
        formatter_style="monokai",
        background="window",
        add_line_numbers=False,
        paragraph_config={"font": MONO, "font_size": size, "line_spacing": 0.6},
        background_config={
            "fill_color": ManimColor("#0A0F1F"),
            "stroke_color": ManimColor(MUTED),
            "stroke_width": 1.5,
        },
    )
    return fit(block, width)


def disc(radius, color, label):
    circle = Circle(radius=radius, color=color, stroke_width=3.5, fill_color=BG, fill_opacity=1)
    return VGroup(circle, label)


def edge(a, ra, b, rb, color=MUTED):
    """Flèche entre deux disques de rayons ra et rb."""
    p, q = a.get_center(), b.get_center()
    d = (q - p) / np.linalg.norm(q - p)
    return Arrow(p + d * (ra + 0.05), q - d * (rb + 0.05), buff=0, stroke_width=3.5, tip_length=0.2, color=color)


def flash(arrow, color, reverse=False):
    """Éclair lumineux le long d'une flèche (sens inverse pour la backpropagation)."""
    a, b = arrow.get_start(), arrow.get_end()
    if reverse:
        a, b = b, a
    return ShowPassingFlash(Line(a, b).set_stroke(color, 8), time_width=0.7)


def make_axes(x_range, y_range, width, height, center):
    return Axes(
        x_range=x_range,
        y_range=y_range,
        x_length=width,
        y_length=height,
        axis_config={"color": MUTED, "stroke_width": 2, "include_ticks": False, "tip_width": 0.15, "tip_height": 0.15},
    ).move_to(center)


def data_axes(width, height, center):
    axes = make_axes([-3, 3, 1], [-6, 8, 2], width, height, center)
    dots = VGroup(*[Dot(axes.c2p(x, y), radius=0.09, color=BLUE) for x, y in zip(XS, YS)])
    return axes, dots


def fit_line(axes, w, b):
    """Droite y = w·x + b, rognée au cadre des axes de données (y entre -6 et 8)."""
    lo, hi = -3.0, 3.0
    if abs(w) > 1e-9:
        x_a, x_b = sorted(((-6 - b) / w, (8 - b) / w))
        lo, hi = max(lo, x_a), min(hi, x_b)
    return Line(axes.c2p(lo, w * lo + b), axes.c2p(hi, w * hi + b), color=FG, stroke_width=5)


def mat(rows, color):
    """Matrice de symboles colorés (chaque entrée est un MathTex)."""
    return Matrix(rows, element_to_mobject_config={"color": color}, h_buff=1.2, v_buff=0.85).scale(0.6)


def train(epochs):
    """(w, b, pertes) après `epochs` mises à jour, avec la fonction du dépôt."""
    w, b, losses = train_neuron(XS.reshape(-1, 1), YS, np.array([0.0]), 0.0, LR, epochs)
    return float(w[0]), float(b), losses


def loss_at(w, b=0.0):
    """MSE du jeu de données pour la droite y = w·x + b."""
    return float(np.mean((w * XS + b - YS) ** 2))


def slope_at(w, b=0.0):
    """Dérivée de la MSE par rapport à w."""
    return float(2 * np.mean(XS * (w * XS + b - YS)))


class Neuron(VGroup):
    """Trois entrées, une somme pondérée avec biais, une sortie."""

    def __init__(self):
        super().__init__()
        ys = [1.2, 0, -1.2]
        self.ins = [disc(0.36, BLUE, tex(f"x_{i + 1}", 32)).move_to([-3.2, y, 0]) for i, y in enumerate(ys)]
        self.body = disc(0.75, FG, tex(r"\Sigma", 52))
        self.bias = disc(0.34, MUTED, tex("b", 30)).move_to(UP * 2.1)
        self.out = disc(0.4, BLUE, tex(r"\hat y", 36)).move_to(RIGHT * 3.2)

        self.in_edges = [edge(n, 0.36, self.body, 0.75, BLUE) for n in self.ins]
        self.bias_edge = edge(self.bias, 0.34, self.body, 0.75, MUTED)
        self.out_edge = edge(self.body, 0.75, self.out, 0.4, BLUE)

        self.weights = []
        for i, e in enumerate(self.in_edges):
            d = e.get_end() - e.get_start()
            normal = np.array([-d[1], d[0], 0.0]) / np.linalg.norm(d) * 0.3
            self.weights.append(tex(f"w_{i + 1}", 28, BLUE).move_to(e.get_start() + d * 0.45 + normal))

        self.add(*self.in_edges, self.bias_edge, self.out_edge)
        self.add(*self.ins, self.body, self.bias, self.out, *self.weights)

    def appear(self):
        nodes = self.ins + [self.body, self.bias, self.out]
        edges = self.in_edges + [self.bias_edge, self.out_edge]
        return AnimationGroup(
            LaggedStart(*[GrowFromCenter(n) for n in nodes], lag_ratio=0.12),
            LaggedStart(*[Create(e) for e in edges], lag_ratio=0.12),
            LaggedStart(*[FadeIn(w) for w in self.weights], lag_ratio=0.12),
        )


# ----------------------------------------------------------------------------- slides
class BackpropagationSlides(Slide):
    def construct(self):
        self.camera.background_color = ManimColor(BG)
        self.track = self.fill = None
        slides = (
            self.titre,
            self.objectif,
            self.neurone,
            self.passage_avant,
            self.prediction,
            self.erreur,
            self.paysage,
            self.descente,
            self.regle_chaine,
            self.chaine,
            self.gradients,
            self.mise_a_jour,
            self.epoque_main,
            self.code_complet,
            self.entrainement,
            self.recap,
        )
        self.total = len(slides) - 1
        for self.chapter, slide in enumerate(slides):
            slide()
        self.wait(0.5)

    def stop(self, notes="", loop=False):
        """Arrêt : la présentation attend un clic. `notes` s'affiche côté présentateur."""
        self.next_slide(notes=notes, loop=loop)

    def progress(self):
        """Fine barre de progression en bas de l'écran, qui avance à chaque chapitre."""
        width = config.frame_width

        def fill(fraction):
            return Line(LEFT * width / 2, LEFT * width / 2 + RIGHT * width * max(fraction, 0.01), color=BLUE, stroke_width=5)

        if self.track is None:
            self.track = Line(LEFT * width / 2, RIGHT * width / 2, color=MUTED, stroke_width=5, stroke_opacity=0.25)
            self.fill = fill(0)
            VGroup(self.track, self.fill).to_edge(DOWN, buff=0.06)
            self.add(self.track, self.fill)
        target = fill(self.chapter / self.total).align_to(self.track, LEFT).align_to(self.track, DOWN)
        return Transform(self.fill, target)

    def begin(self, title, notes=""):
        """Arrêt, puis la slide précédente s'efface et le titre apparaît."""
        self.stop(notes)
        for m in list(self.mobjects):
            m.clear_updaters()
            if isinstance(m, ValueTracker):
                self.remove(m)
        keep = (self.track, self.fill)
        self.play(*[FadeOut(m) for m in self.mobjects if m not in keep], run_time=0.4)
        self.play(FadeIn(heading(title), shift=RIGHT * 0.2), self.progress(), run_time=0.6)

    def focus(self, block, lines):
        """Éclaire les lignes `lines` d'un bloc de code, estompe les autres."""
        self.play(
            *[
                line.animate.set_opacity(1 if i in lines else 0.25)
                for i, line in enumerate(block.code_lines)
                if len(line) > 0
            ],
            run_time=0.4,
        )

    def titre(self):
        self.stop("Bienvenue. Aujourd'hui, nous allons ouvrir progressivement la boîte noire d'un neurone linéaire : comment il reçoit les données, calcule une prédiction, mesure son erreur, puis corrige ses paramètres. L'objectif n'est pas seulement de connaître les formules, mais de comprendre le trajet complet de l'information.")
        title = fit(T("Neurone linéaire", 64, weight=BOLD), 11.8).set_color_by_gradient(FG, BLUE)
        title.move_to(UP * 2.0)
        neuron = Neuron().scale(0.8).move_to(DOWN * 1.2)
        self.play(Write(title), run_time=1.2)
        self.play(neuron.appear(), run_time=1.8)

        self.stop("Gardez ces couleurs en tête tout au long de la présentation. Le bleu représente le passage avant : les données traversent le modèle et deviennent une prédiction. L'orange représente le chemin inverse : l'erreur remonte les opérations pour indiquer comment corriger chaque paramètre.", loop=True)
        inputs = neuron.in_edges + [neuron.bias_edge]
        self.play(*[flash(e, BLUE) for e in inputs], run_time=0.8)
        self.play(flash(neuron.out_edge, BLUE), run_time=0.5)
        self.play(flash(neuron.out_edge, ORANGE, True), run_time=0.5)
        self.play(*[flash(e, ORANGE, True) for e in inputs], run_time=0.8)

    def objectif(self):
        self.begin("Objectif", "Nous avons des exemples : des couples (x, y). Nous cherchons une règle qui prédit y à partir de x.")
        axes, dots = data_axes(6.4, 4.4, LEFT * 3.4 + DOWN * 0.4)
        axis_x = tex("x", 32).next_to(axes.c2p(3, 0), DOWN, buff=0.2)
        axis_y = tex("y", 32).next_to(axes.c2p(0, 8), RIGHT, buff=0.2)
        note = T("chaque point est un exemple :\nune entrée x et la valeur y à prédire", 26, MUTED)
        note.move_to(RIGHT * 3.7 + UP * 1.4)
        self.play(Create(axes), FadeIn(axis_x), FadeIn(axis_y), run_time=0.8)
        self.play(LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.1), FadeIn(note))

        self.stop("Notre modèle est volontairement simple : une droite. Cette simplicité est un avantage ici, car elle permet de voir clairement les mécanismes que nous retrouverons ensuite dans des réseaux beaucoup plus grands. La pente w contrôle l'inclinaison de la droite, tandis que b la déplace verticalement. L'apprentissage revient donc à ajuster ces deux nombres.")
        w, b = 0.6, 0.0
        model = tex(r"\hat y = w\,x + b", 44).move_to(RIGHT * 3.7 + UP * 0.1)
        params = T(f"w = {w}    b = {b}", 28, MUTED).move_to(RIGHT * 3.7 + DOWN * 0.8)
        line = fit_line(axes, w, b)
        self.play(Create(line), Write(model), FadeIn(params))
        for w, b in ((-0.8, 1.0), (1.5, -1.0), (0.2, 3.0)):
            self.play(
                Transform(line, fit_line(axes, w, b)),
                Transform(params, T(f"w = {w}    b = {b}", 28, MUTED).move_to(params)),
                run_time=1.0,
            )

        self.stop("Qu'est-ce que cela signifie, concrètement, d'apprendre ? Nous cherchons une paire de paramètres w et b qui rende la droite la plus proche possible de tous les points observés simultanément. Une seule droite ne passera peut-être pas exactement par tous les points : l'objectif sera donc de minimiser l'ensemble des écarts.")
        w, b, _ = train(40)
        goal = T("objectif : trouver les meilleurs w et b", 30, BLUE).move_to(RIGHT * 3.7 + DOWN * 1.9)
        self.play(
            Transform(line, fit_line(axes, w, b)),
            Transform(params, T(f"w = {fr(w)}    b = {fr(b)}", 28, MUTED).move_to(params)),
            FadeIn(goal),
            run_time=1.5,
        )

    def neurone(self):
        self.begin("Le neurone linéaire", "Chaque entrée est multipliée par un poids, puis le biais est ajouté.")
        neuron = Neuron().scale(0.72).move_to(LEFT * 3.8 + UP * 0.45)
        self.play(neuron.appear(), run_time=1.8)

        self.stop("Dans un neurone linéaire, chaque entrée a un poids. Une entrée importante peut avoir un poids plus grand, tandis qu'une entrée peu pertinente peut avoir un poids plus faible. Le neurone combine toutes ces contributions, puis ajoute un biais, afin de pouvoir déplacer la sortie sans modifier les entrées elles-mêmes.")
        formula = tex(r"\hat y = x\,w + b", 38).move_to(RIGHT * 3.4 + UP * 2.35)
        row = mat([["x_1", "x_2", "x_3"]], BLUE)
        col = mat([["w_1"], ["w_2"], ["w_3"]], BLUE)
        b_term = tex("b", 34, MUTED)
        y_term = tex(r"\hat y", 34)
        ops = [tex(r"\cdot", 32), tex("+", 32), tex("=", 32)]
        layout = VGroup(row, ops[0], col, ops[1], b_term, ops[2], y_term).arrange(RIGHT, buff=0.3)
        fit(layout, 6.3).move_to(RIGHT * 3.4 + UP * 0.45)
        xs, ws = row.get_entries(), col.get_entries()

        def from_graph(label, target):
            """Met l'étiquette du graphe en évidence et en fait voler une copie vers la formule."""
            return AnimationGroup(Indicate(label, scale_factor=1.6, color=FG), TransformFromCopy(label, target))

        self.play(Write(formula), FadeIn(row.get_brackets()), FadeIn(col.get_brackets()), *[FadeIn(o) for o in ops])
        self.play(LaggedStart(*[from_graph(neuron.ins[i][1], xs[i]) for i in range(3)], lag_ratio=0.4), run_time=2.0)
        self.play(LaggedStart(*[from_graph(neuron.weights[i], ws[i]) for i in range(3)], lag_ratio=0.4), run_time=2.0)
        self.play(from_graph(neuron.bias[1], b_term), run_time=1.0)
        self.add(row, col)
        self.play(*[flash(e, BLUE) for e in neuron.in_edges + [neuron.bias_edge]], FadeIn(y_term), run_time=1.0)
        self.play(flash(neuron.out_edge, BLUE), run_time=0.5)

        self.stop("Passons maintenant aux données réelles. Avec plusieurs exemples, nous organisons les observations dans une matrice X : chaque ligne correspond à un exemple et chaque colonne à une caractéristique. Grâce à une seule multiplication matricielle, nous pouvons obtenir toutes les prédictions en même temps au lieu de les calculer une par une.")
        formula_all = tex(r"\hat y = Xw + b", 38).move_to(formula)
        big = mat(
            [
                [r"x_1^{(1)}", r"x_2^{(1)}", r"x_3^{(1)}"],
                [r"x_1^{(2)}", r"x_2^{(2)}", r"x_3^{(2)}"],
                [r"\vdots", r"\vdots", r"\vdots"],
            ],
            BLUE,
        )
        y_col = mat([[r"\hat y^{(1)}"], [r"\hat y^{(2)}"], [r"\vdots"]], FG)
        col_all, b_all = col.copy(), b_term.copy()
        ops_all = [tex(r"\cdot", 32), tex("+", 32), tex("=", 32)]
        layout_all = VGroup(big, ops_all[0], col_all, ops_all[1], b_all, ops_all[2], y_col).arrange(RIGHT, buff=0.3)
        fit(layout_all, 6.3).move_to(RIGHT * 3.4 + UP * 0.45)
        self.play(
            ReplacementTransform(formula, formula_all),
            ReplacementTransform(row, big),
            ReplacementTransform(col, col_all),
            ReplacementTransform(b_term, b_all),
            ReplacementTransform(y_term, y_col),
            *[ReplacementTransform(old, new) for old, new in zip(ops, ops_all)],
            run_time=1.6,
        )

        self.stop("Nous avons donc identifié le premier mouvement fondamental : l'information circule de gauche à droite, des données vers la sortie. On calcule les produits, les sommes, puis la prédiction. Cette étape est appelée Forward Pass, ou passage avant.", loop=True)
        self.play(*[flash(e, BLUE) for e in neuron.in_edges + [neuron.bias_edge]], run_time=0.9)
        self.play(flash(neuron.out_edge, BLUE), run_time=0.6)

    def passage_avant(self):
        self.begin("Forward Pass", "Sur tout le jeu de données à la fois : une seule multiplication matricielle.")

        def block(w, h, label):
            box = Rectangle(width=w, height=h, stroke_color=BLUE, stroke_width=3, fill_color=BLUE, fill_opacity=0.15)
            return VGroup(box, tex(label, 40))

        boxes = [block(2.2, 2.6, "X"), block(0.9, 2.2, "w"), block(0.8, 0.8, "b"), block(0.9, 2.6, r"\hat y")]
        ops = [tex(r"\cdot", 44), tex("+", 44), tex("=", 44)]
        row = VGroup(boxes[0], ops[0], boxes[1], ops[1], boxes[2], ops[2], boxes[3]).arrange(RIGHT, buff=0.4)
        row.move_to(UP * 0.5)
        dims = VGroup(
            *[
                tex(d, 28, MUTED).next_to(b, DOWN, buff=0.2)
                for b, d in zip(boxes, [r"m \times n", r"n \times 1", "1", r"m \times 1"])
            ]
        )
        self.play(LaggedStart(*[FadeIn(m, shift=UP * 0.2) for m in row], lag_ratio=0.15), run_time=1.6)
        self.play(FadeIn(dims))

        self.stop("Avec m exemples et n caractéristiques, la multiplication matricielle transforme directement toutes les données en prédictions.")
        snippet = code("predictions = features @ weights + bias", 24, width=9).move_to(DOWN * 2.5)
        self.play(FadeIn(snippet, shift=UP * 0.2))

    def prediction(self):
        self.begin("Faire une prédiction", "Pour prédire, lire la droite : multiplier l'entrée par w, puis ajouter b.")
        w, b, i = 0.6, 0.0, 6
        x, y = float(XS[i]), float(YS[i])
        y_hat = w * x + b
        axes, dots = data_axes(6.4, 4.4, LEFT * 3.4 + DOWN * 0.4)
        line = fit_line(axes, w, b)
        model = tex(r"\hat y = w\,x + b", 40).move_to(RIGHT * 3.7 + UP * 2.0)
        params = T(f"w = {w}    b = {b}", 26, MUTED).move_to(RIGHT * 3.7 + UP * 1.35)
        self.play(Create(axes), run_time=0.8)
        self.play(LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.1), Create(line))
        self.play(Write(model), FadeIn(params))

        self.stop(f"Prenons un cas concret. Pour x égal à {x}, nous cherchons la hauteur correspondante sur la droite.")
        x_label = tex(f"x = {x}", 30).next_to(axes.c2p(x, 0), DOWN, buff=0.2)
        drop = DashedLine(axes.c2p(x, 0), axes.c2p(x, y_hat), color=MUTED)
        self.play(FadeIn(x_label), Create(drop))

        self.stop("Le calcul est directement lisible sur le graphique. On multiplie x par la pente w, puis on ajoute l'ordonnée à l'origine b. Cette opération donne une valeur unique, que nous comparons ensuite à la vraie observation.")
        pred_dot = Dot(axes.c2p(x, y_hat), radius=0.12, color=FG)
        calc = tex(rf"\hat y = {w} \times {x} + {b} = {fr(y_hat)}", 36, BLUE).move_to(RIGHT * 3.7 + UP * 0.3)
        self.play(FadeIn(pred_dot, scale=0.5), Write(calc))

        self.stop(f"Nous connaissons maintenant la valeur attendue : y égale {y}. La distance entre cette valeur et la prédiction forme l'erreur.")
        truth = tex(rf"y = {y}", 36).move_to(RIGHT * 3.7 + DOWN * 0.7)
        bar = Line(axes.c2p(x, y_hat), axes.c2p(x, y), color=ORANGE, stroke_width=5)
        err = fit(tex(rf"e = \hat y - y = {fr(y_hat)} - {y} = {fr(y_hat - y)}", 34, ORANGE), 6.4)
        err.move_to(RIGHT * 3.7 + DOWN * 1.8)
        self.play(Indicate(dots[i], color=FG), Write(truth))
        self.play(Create(bar), Write(err))

    def erreur(self):
        self.begin("Mesurer l'erreur", "Plus la droite est éloignée des points, plus l'erreur est grande.")
        axes, dots = data_axes(6.4, 4.4, LEFT * 3.4 + DOWN * 0.4)
        line = fit_line(axes, 0.6, 0.0)
        bars = VGroup(
            *[Line(axes.c2p(x, y), axes.c2p(x, 0.6 * x), color=ORANGE, stroke_width=4) for x, y in zip(XS, YS)]
        )
        self.play(Create(axes), run_time=0.8)
        self.play(LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.1))
        self.play(Create(line))

        self.stop("Chaque point possède son propre écart. Certains seront plus proches de la droite, d'autres plus éloignés. Il ne faut pas regarder seulement un point isolé : la qualité du modèle est résumée par l'ensemble de ces erreurs.")
        e = tex(r"e_i = \hat y_i - y_i", 34, ORANGE).move_to(RIGHT * 3.7 + UP * 2.0)
        error_labels = [
            tex(f"e_{i + 1}", 24, ORANGE).next_to(d, UP if y > 0.6 * x else DOWN, buff=0.12)
            for i, (d, x, y) in enumerate(zip(dots, XS, YS))
        ]
        self.play(LaggedStart(*[Create(b) for b in bars], lag_ratio=0.1), Write(e), run_time=1.6)
        self.play(LaggedStart(*[FadeIn(label, scale=0.6) for label in error_labels], lag_ratio=0.1), run_time=1.0)

        self.stop("Deux problèmes apparaissent si nous additionnons simplement les erreurs : elles peuvent se compenser, et une petite erreur négative pourrait annuler une grande erreur positive. Pour éviter cela, nous mettons chaque erreur au carré. Une petite erreur devient encore petite, tandis qu'une grosse erreur est fortement pénalisée.")
        total = fit(
            MathTex(
                "L", "=", r"\frac{1}{m}", "(", r"e_1^2", "+", r"e_2^2", "+", r"e_3^2", "+", r"\cdots", "+", r"e_m^2", ")",
                font_size=34,
                color=FG,
            ),
            6.4,
        ).move_to(RIGHT * 3.7 + UP * 0.6)
        for k in (4, 6, 8, 12):
            total[k].set_color(ORANGE)
        # (symboles à faire apparaître, point du graphe, terme de la somme)
        for symbols, point, term in (([], 0, 4), ([5], 1, 6), ([7], 2, 8), ([9, 10, 11], 7, 12)):
            self.play(
                *[FadeIn(total[k]) for k in symbols],
                Indicate(VGroup(bars[point], error_labels[point]), scale_factor=1.15, color=FG),
                TransformFromCopy(error_labels[point], total[term]),
                run_time=0.9,
            )

        self.stop("Nous avons maintenant des contributions positives, mais leur somme dépendrait du nombre d'exemples. Nous divisons donc par m pour obtenir une moyenne. Cette quantité, appelée MSE ou erreur quadratique moyenne, sera notre fonction de perte.")
        self.play(*[FadeIn(total[k]) for k in (0, 1, 2, 3, 13)], run_time=1.0)

        self.stop("La notation sigma résume exactement ce que nous venons de faire. Pour i allant de 1 à m, nous prenons chaque erreur, nous l'élevons au carré, puis nous faisons la moyenne. La formule est compacte, mais son sens reste simple.")
        loss = tex(r"L = \frac{1}{m}\sum_{i=1}^{m} e_i^{2}", 40).move_to(total)
        self.add(total)
        self.play(ReplacementTransform(total, loss), run_time=1.2)
        self.play(Create(frame(loss, ORANGE)), run_time=0.6)

        self.stop("Dans le code, cette mesure reste très simple : on calcule les erreurs, puis leur moyenne au carré.")
        snippet = code("errors = predictions - labels\nloss = np.mean(errors ** 2)", 22).move_to(RIGHT * 3.6 + DOWN * 1.6)
        self.play(FadeIn(snippet, shift=UP * 0.2))

    def paysage(self):
        self.begin("Courbe de perte", "Pour chaque valeur de w, choisir b qui minimise la perte, puis tracer cette perte en fonction de w.")
        axes, dots = data_axes(6.0, 4.2, LEFT * 3.6 + DOWN * 0.4)
        loss_axes = make_axes([-1, 5, 1], [0, 22, 4], 4.8, 3.6, RIGHT * 3.8 + DOWN * 0.4)
        axis_w = tex("w", 30).next_to(loss_axes.c2p(5, 0), DOWN, buff=0.15)
        axis_l = tex("L", 30).next_to(loss_axes.c2p(-1, 22), RIGHT, buff=0.15)
        fitted_b = T("b est optimisé pour chaque w", 22, MUTED).next_to(loss_axes, DOWN, buff=0.3)
        w_star = float(np.polyfit(XS, YS, 1)[0])
        b_star = float(np.polyfit(XS, YS, 1)[1])

        def best_b(w):
            return float(np.mean(YS - w * XS))

        def profiled_loss(w):
            return loss_at(w, best_b(w))

        tracker = ValueTracker(-0.5)
        w_now = tracker.get_value
        line = always_redraw(lambda: fit_line(axes, w_now(), best_b(w_now())))
        bars = always_redraw(
            lambda: VGroup(
                *[
                    Line(axes.c2p(x, y), axes.c2p(x, float(np.clip(w_now() * x + best_b(w_now()), -6, 8))), color=ORANGE, stroke_width=3)
                    for x, y in zip(XS, YS)
                ]
            )
        )
        dot = always_redraw(lambda: Dot(loss_axes.c2p(w_now(), profiled_loss(w_now())), radius=0.12, color=ORANGE))
        readout = always_redraw(
            lambda: T(
                f"w = {fr(w_now())}    b = {fr(best_b(w_now()))}    L = {fr(profiled_loss(w_now()))}",
                24,
                MUTED,
            ).move_to(RIGHT * 3.8 + UP * 1.95)
        )
        trace = TracedPath(dot.get_center, stroke_color=FG, stroke_width=5)

        self.play(Create(axes), Create(loss_axes), run_time=0.8)
        self.play(
            LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.1),
            FadeIn(axis_w),
            FadeIn(axis_l),
            FadeIn(fitted_b),
        )
        self.play(*[FadeIn(m) for m in (line, bars, dot, readout)], run_time=0.8)

        self.stop("Visualisons maintenant la relation entre les paramètres et la perte. Pour éviter de compliquer le graphique, nous fixons momentanément l'idée de biais optimisé pour chaque pente. Lorsque w varie, la droite change, les écarts changent eux aussi, et nous obtenons une valeur de perte à chaque position.")
        self.add(trace)
        self.play(tracker.animate.set_value(4.5), run_time=4.0, rate_func=smooth)

        self.stop("Cette courbe contient toute l'information dont nous avons besoin. Si nous sommes à droite ou à gauche du minimum, la perte est plus grande. Au fond de la courbe, les prédictions sont globalement les plus proches des données : c'est la cible de l'entraînement.")
        self.play(tracker.animate.set_value(w_star), run_time=2.0)
        best = T("perte minimale", 24, BLUE).move_to(loss_axes.c2p(w_star, 9))
        pointer = Arrow(
            best.get_bottom(),
            loss_axes.c2p(w_star, profiled_loss(w_star)) + UP * 0.2,
            buff=0.05,
            stroke_width=3,
            tip_length=0.15,
            color=BLUE,
        )
        self.play(FadeIn(best), Create(pointer))
        minimum_line = fit_line(axes, w_star, b_star)
        minimum_line.set_stroke(color=BLUE, width=5)
        self.play(Transform(line, minimum_line), run_time=0.8)
        self.stop(f"Au minimum, nous trouvons approximativement w égal à {fr(w_star)} et b égal à {fr(b_star)}. La droite ne passe pas nécessairement exactement sur chaque point, mais elle représente le meilleur compromis global pour les données observées.")

    def descente(self):
        self.begin("Descente de gradient", "Descendre la courbe de perte dans la direction opposée à la pente.")
        axes = make_axes([-1, 5, 1], [0, 22, 4], 8.2, 4.4, LEFT * 2.4 + DOWN * 0.5)

        def profiled_b(w):
            return float(np.mean(YS - w * XS))

        def profiled_loss(w):
            return loss_at(w, profiled_b(w))

        def profiled_slope(w):
            return slope_at(w, profiled_b(w))

        def tangent(w):
            g = profiled_slope(w)
            return Line(
                axes.c2p(w - 0.4, profiled_loss(w) - 0.4 * g),
                axes.c2p(w + 0.4, profiled_loss(w) + 0.4 * g),
                color=ORANGE,
                stroke_width=4,
            )

        curve = axes.plot(profiled_loss, x_range=[-0.8, 4.8], color=FG, stroke_width=5)
        name = tex("L(w)", 34).move_to(axes.c2p(2, 20.5))
        axis_w = tex("w", 34).next_to(axes.c2p(5, 0), DOWN, buff=0.15)
        rule = tex(r"w \leftarrow w - \eta\,\frac{\partial L}{\partial w}", 42).move_to(RIGHT * 4.3 + UP * 0.8)
        hint = T("avancer dans la direction\nopposée à la pente", 24, MUTED).move_to(RIGHT * 4.3 + DOWN * 0.5)

        w = -0.6
        dot = Dot(axes.c2p(w, profiled_loss(w)), radius=0.13, color=BLUE)
        slope = tangent(w)
        self.play(Create(axes), FadeIn(axis_w), run_time=0.8)
        self.play(Create(curve), FadeIn(name), run_time=1.2)
        self.play(FadeIn(dot, scale=0.5), Create(slope))
        self.play(Write(rule), FadeIn(hint))

        self.stop("Gradient Descent transforme le minimum recherché en une procédure répétée. À chaque position, nous mesurons la pente locale. Si elle est positive, nous diminuons w ; si elle est négative, nous augmentons w. La valeur eta contrôle la taille du déplacement.")
        ghosts = []
        for _ in range(6):
            new = w - 0.1 * profiled_slope(w)
            ghost = Dot(axes.c2p(w, profiled_loss(w)), radius=0.06, color=MUTED)
            self.add(ghost)
            ghosts.append(ghost)
            self.play(dot.animate.move_to(axes.c2p(new, profiled_loss(new))), Transform(slope, tangent(new)), run_time=0.7)
            w = new

        self.stop("Le taux d'apprentissage est donc un réglage essentiel. Trop petit, l'entraînement avance lentement. Trop grand, les mises à jour peuvent franchir le minimum puis osciller autour de celui-ci. Dans la pratique, ce compromis doit être observé et ajusté.")
        self.play(*[FadeOut(m) for m in ghosts + [dot, slope]], run_time=0.4)
        warn = T("η trop grand : oscillations", 26, ORANGE).move_to(RIGHT * 4.4 + DOWN * 1.9)
        w = -0.5
        dot = Dot(axes.c2p(w, profiled_loss(w)), radius=0.13, color=BLUE)
        self.play(FadeIn(dot), FadeIn(warn))
        for _ in range(5):
            new = w - 0.4 * profiled_slope(w)
            self.play(dot.animate.move_to(axes.c2p(new, profiled_loss(new))), run_time=0.6)
            w = new

    def regle_chaine(self):
        self.begin("Règle de chaîne", "Si y dépend de u et u dépend de x, la dérivée de y par rapport à x est un produit.")
        xs = [-3.5, 0.0, 3.5]
        nodes = [disc(0.55, BLUE, tex(s, 36)).move_to([x, 0.7, 0]) for s, x in zip("xuy", xs)]
        arrows = [edge(a, 0.55, b, 0.55, BLUE) for a, b in zip(nodes[:-1], nodes[1:])]
        rules = [
            tex("u = 3x", 34, BLUE).next_to(arrows[0], UP, buff=0.3),
            tex(r"y = u^{2}", 34, BLUE).next_to(arrows[1], UP, buff=0.3),
        ]
        values = [tex(s, 32).move_to([x, 1.85, 0]) for s, x in zip(("x = 1", "u = 3", "y = 9"), xs)]

        # Flèches de retour sous le graphe : y -> u, puis u -> x.
        arcs = []
        for src, dst in ((2, 1), (1, 0)):
            arc = ArcBetweenPoints(
                nodes[src].get_bottom() + DOWN * 0.05,
                nodes[dst].get_bottom() + DOWN * 0.05,
                angle=-PI / 2.5,
                color=ORANGE,
                stroke_width=3.5,
            )
            arc.add_tip(tip_length=0.2)
            arcs.append(arc)

        def under(arc, mob):
            return mob.next_to(arc.point_from_proportion(0.5), DOWN, buff=0.15)

        d1 = under(arcs[0], tex(r"\frac{dy}{du} = 2u = 2\cdot 3 = 6", 30, ORANGE))
        d2 = under(arcs[1], tex(r"\frac{du}{dx} = 3", 30, ORANGE))
        r1 = tex(r"\frac{dy}{du} = 6", 36, ORANGE).move_to(DOWN * 2.6)
        r2 = fit(
            tex(r"\frac{dy}{dx} = \frac{dy}{du}\cdot\frac{du}{dx} = 6 \times 3 = 18", 36, ORANGE), 12
        ).move_to(DOWN * 2.6)
        check = T("vérification : x + 0.01  →  y + 0.18  (≈ 18 × 0.01)", 26, MUTED).move_to(DOWN * 3.5)

        self.play(LaggedStart(*[GrowFromCenter(n) for n in nodes], lag_ratio=0.2), run_time=1.0)
        self.play(
            LaggedStart(*[Create(a) for a in arrows], lag_ratio=0.2),
            LaggedStart(*[Write(r) for r in rules], lag_ratio=0.3),
            run_time=1.2,
        )
        self.play(LaggedStart(*[FadeIn(v, shift=UP * 0.15) for v in values], lag_ratio=0.25), run_time=1.0)
        self.play(LaggedStart(*[flash(a, BLUE) for a in arrows], lag_ratio=0.5), run_time=1.2)

        self.stop("Avant d'appliquer la rétropropagation au neurone, regardons une petite chaîne mathématique. Ici, y dépend de u, puis u dépend de x. Pour remonter du résultat vers l'entrée, nous devons multiplier les effets locaux de chaque étape.")
        self.play(*[a.animate.set_color(MUTED) for a in arrows], run_time=0.4)
        self.play(Create(arcs[0]), run_time=0.8)
        self.play(Write(d1))
        self.stop("Dans notre exemple, u vaut 3, donc la première dérivée locale vaut 2 fois 3, soit 6. Cette valeur représente l'influence locale de u sur y.")
        self.play(ReplacementTransform(d1, r1))
        self.stop("Nous avons obtenu notre premier facteur : dy/du = 6.")

        self.stop("Passons à la liaison précédente. Ici, u dépend de x avec une pente égale à 3, ce qui complète la chaîne.")
        self.play(Create(arcs[1]), run_time=0.8)
        self.play(Write(d2))
        self.stop("La dérivée suivante est donc du/dx = 3.")
        self.play(ReplacementTransform(r1, r2), FadeOut(d2, shift=DOWN * 0.3))
        self.stop("La règle de chaîne dit que l'effet total est le produit des effets locaux. Nous avons 6 pour le passage de u vers y, puis 3 pour le passage de x vers u. Ensemble, ils donnent 18 : une petite variation de x a donc environ 18 fois cet effet sur y.")

        self.stop("Cette interprétation peut être vérifiée directement. Si x augmente de 0,01, l'effet attendu sur y est proche de 18 fois 0,01, donc environ 0,18. Cela donne une première intuition concrète de ce que mesure une dérivée composée.")
        self.play(FadeIn(check, shift=UP * 0.2))

    def chaine(self):
        self.begin("Rétropropagation", "Forward Pass : calculer chaque quantité. Rétropropagation : reprendre le graphe, une dérivée par flèche.")
        labels = [r"w,\,b", r"\hat y", "e", "L"]
        nodes = [disc(0.6, BLUE, tex(s, 36)).move_to([x, 0.9, 0]) for s, x in zip(labels, [-4.5, -1.5, 1.5, 4.5])]
        arrows = [edge(a, 0.6, b, 0.6, BLUE) for a, b in zip(nodes[:-1], nodes[1:])]
        forward = [
            tex(r"\hat y_i = wx_i + b", 34, BLUE),
            tex(r"e_i = \hat y_i - y_i", 34, BLUE),
            tex(r"L = \frac{1}{m}\sum_i e_i^{2}", 34, BLUE),
        ]
        for f, a in zip(forward, arrows):
            f.next_to(a, UP, buff=0.8)

        # Flèches de retour sous le graphe : L -> e, e -> y hat, y hat -> (w, b).
        arcs = []
        for src, dst in ((3, 2), (2, 1), (1, 0)):
            arc = ArcBetweenPoints(
                nodes[src].get_bottom() + DOWN * 0.05,
                nodes[dst].get_bottom() + DOWN * 0.05,
                angle=-PI / 2.5,
                color=ORANGE,
                stroke_width=3.5,
            )
            arc.add_tip(tip_length=0.2)
            arcs.append(arc)

        def under(arc, mob):
            return mob.next_to(arc.point_from_proportion(0.5), DOWN, buff=0.15)

        # Dérivée locale de chaque flèche, puis dérivée cumulée affichée en bas.
        d1 = under(arcs[0], tex(r"\frac{\partial L}{\partial e_i} = \frac{1}{m}\cdot 2e_i", 30, ORANGE))
        d2 = under(arcs[1], tex(r"\frac{\partial e_i}{\partial \hat y_i} = 1", 30, ORANGE))
        d3 = under(
            arcs[2],
            VGroup(
                tex(r"\frac{\partial \hat y_i}{\partial w} = x_i", 30, ORANGE),
                tex(r"\frac{\partial \hat y_i}{\partial b} = 1", 30, ORANGE),
            ).arrange(DOWN, buff=0.2),
        )
        r1 = tex(r"\frac{\partial L}{\partial e_i} = \frac{2}{m}e_i", 36, ORANGE).move_to(DOWN * 3.1)
        r2 = fit(
            tex(
                r"\frac{\partial L}{\partial \hat y_i} = \frac{\partial L}{\partial e_i}\cdot"
                r"\frac{\partial e_i}{\partial \hat y_i} = \frac{2}{m}e_i",
                36,
                ORANGE,
            ),
            12,
        ).move_to(DOWN * 3.1)
        r3 = VGroup(
            tex(r"\frac{\partial L}{\partial w} = \frac{2}{m}\sum_{i=1}^{m} e_i x_i", 36, ORANGE),
            tex(r"\frac{\partial L}{\partial b} = \frac{2}{m}\sum_{i=1}^{m} e_i", 36, ORANGE),
        ).arrange(RIGHT, buff=1.0).move_to(DOWN * 3.1)

        self.play(LaggedStart(*[GrowFromCenter(n) for n in nodes], lag_ratio=0.2), run_time=1.0)
        self.play(LaggedStart(*[Create(a) for a in arrows], lag_ratio=0.2), run_time=0.9)

        self.stop("Nous appliquons maintenant exactement cette idée au neurone. Dans le Forward Pass, nous calculons d'abord la sortie, puis l'erreur, puis la perte. Chaque flèche transforme les valeurs précédentes en une nouvelle quantité.")
        for a, f in zip(arrows, forward):
            self.play(flash(a, BLUE), Write(f), run_time=1.0)

        self.stop("Dans la rétropropagation, nous remontons ce même graphe depuis la perte jusqu'aux paramètres. À chaque liaison, nous ajoutons une dérivée locale. En les multipliant, nous savons enfin comment w et b influencent la perte finale.")
        self.play(*[a.animate.set_color(MUTED) for a in arrows], run_time=0.4)
        self.play(Create(arcs[0]), run_time=0.8)
        self.play(Write(d1))
        self.stop("La première dérivée locale vient de la MSE. Comme la perte contient le carré de l'erreur, sa dérivée par rapport à e vaut 2e, puis nous divisons par m pour tenir compte de la moyenne sur les exemples.")
        self.play(ReplacementTransform(d1, r1))
        self.stop("Nous avons donc déjà un premier gradient : ∂L/∂e = 2e/m.")

        self.stop("L'étape suivante est très simple. L'erreur est égale à la prédiction moins la vraie valeur, donc la dérivée de l'erreur par rapport à la prédiction vaut exactement 1. Ce facteur ne change pas la valeur reçue, mais il conserve les contributions précédentes.")
        self.play(Create(arcs[1]), run_time=0.8)
        self.play(Write(d2))
        self.stop("La dérivée suivante est donc ∂e/∂ŷ = 1.")
        self.play(ReplacementTransform(r1, r2), FadeOut(d2, shift=DOWN * 0.3))
        self.stop("Nous pouvons maintenant multiplier les deux dérivées locales. Nous retrouvons ∂L/∂ŷ = 2e/m : c'est le signal d'erreur envoyé vers les paramètres du modèle.")

        self.stop("Il reste la dernière liaison, celle qui relie la prédiction aux paramètres. La dérivée par rapport à w contient x, car w multiplie x. Pour b, la dérivée vaut 1, car b est ajouté directement.")
        self.play(Create(arcs[2]), run_time=0.8)
        self.play(Write(d3))
        self.stop("Nous connaissons maintenant les dernières dérivées locales : x pour w, et 1 pour b.")
        self.play(ReplacementTransform(r2, r3), FadeOut(d3, shift=DOWN * 0.3))
        self.stop("Enfin, nous sommes dans un jeu de données contenant plusieurs exemples. Nous additionnons donc les contributions individuelles pour obtenir les gradients globaux de w et de b. Ces gradients indiquent précisément la direction qui augmente la perte.")
        self.play(Create(SurroundingRectangle(r3, color=ORANGE, buff=0.25, corner_radius=0.15)))

    def gradients(self):
        self.begin("Les gradients", "Trois formules suffisent : l'erreur et les gradients pour w et b.")
        formulas = VGroup(
            tex(r"e = \hat y - y", 38, ORANGE),
            tex(r"\frac{\partial L}{\partial w} = \frac{2}{m}\,X^{T}e", 38, ORANGE),
            tex(r"\frac{\partial L}{\partial b} = \frac{2}{m}\sum_{i} e_i", 38, ORANGE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.6).move_to(LEFT * 3.4 + DOWN * 0.3)
        snippet = code(
            "m = len(labels)\ngrad_w = (2 / m) * features.T @ errors\ngrad_b = (2 / m) * np.sum(errors)",
            20,
            width=6.8,
        ).move_to(RIGHT * 3.3 + DOWN * 0.3)
        self.play(LaggedStart(*[Write(f) for f in formulas], lag_ratio=0.5), run_time=2.4)

        self.stop("Ces formules peuvent maintenant être traduites presque mot pour mot en NumPy. Il faut calculer les erreurs, effectuer les produits matriciels ou les sommes, puis mettre à jour les paramètres. L'implémentation reste courte parce que les raisonnements sont clairement structurés.")
        self.play(FadeIn(snippet, shift=LEFT * 0.3))

    def mise_a_jour(self):
        self.begin("Mise à jour", "Corriger w et b en avançant un peu dans la direction opposée au gradient.")
        formulas = VGroup(
            tex(r"w \leftarrow w - \eta\,\frac{\partial L}{\partial w}", 44),
            tex(r"b \leftarrow b - \eta\,\frac{\partial L}{\partial b}", 44),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.7).move_to(LEFT * 3.4 + UP * 0.3)
        eta = T("η = taux d'apprentissage : taille du pas", 26, MUTED).next_to(formulas, DOWN, buff=0.8, aligned_edge=LEFT)
        snippet = code("weights -= learning_rate * grad_w\nbias -= learning_rate * grad_b", 22).move_to(
            RIGHT * 3.4 + UP * 0.3
        )
        self.play(LaggedStart(*[Write(f) for f in formulas], lag_ratio=0.5), run_time=2.0)
        self.play(FadeIn(eta))
        self.play(Create(frame(formulas, BLUE, 0.3)), run_time=0.6)

        self.stop("Pour mettre à jour le modèle, deux lignes suffisent : une pour w, une pour b.")
        self.play(FadeIn(snippet, shift=LEFT * 0.3))

    def epoque_main(self):
        self.begin("Une époque à la main", "Les quatre mêmes étapes sur quatre points, pour suivre chaque nombre.")
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.array([3.0, 5.0, 7.0, 9.0])
        lr, m = 0.05, 4

        def short(v):
            return f"{v:.2f}".rstrip("0").rstrip(".")

        def forward(w, b):
            pred = w * x + b
            return pred, pred - y, (pred - y) ** 2

        pred0, err0, sq0 = forward(0.0, 0.0)
        loss0 = float(np.mean(sq0))
        grad_w, grad_b = float(2 / m * np.sum(x * err0)), float(2 / m * np.sum(err0))
        w1, b1 = -lr * grad_w, -lr * grad_b
        pred1, err1, sq1 = forward(w1, b1)
        loss1 = float(np.mean(sq1))

        col_x = [-6.1, -4.8, -3.5, -2.2, -0.9]
        row_y = [0.75, 0.05, -0.65, -1.35]

        def column(values, k, color):
            return [tex(short(v), 32, color).move_to([col_x[k], ry, 0]) for v, ry in zip(values, row_y)]

        heads = [
            tex(s, 32, MUTED).move_to([cx, 1.6, 0]) for s, cx in zip(["x", "y", r"\hat y", "e", "e^{2}"], col_x)
        ]
        underline = Line([-6.7, 1.2, 0], [-0.3, 1.2, 0], stroke_width=2, color=MUTED)
        xs_col, ys_col = column(x, 0, FG), column(y, 1, FG)
        pred_col, err_col, sq_col = column(pred0, 2, BLUE), column(err0, 3, ORANGE), column(sq0, 4, ORANGE)
        new_pred, new_err, new_sq = column(pred1, 2, BLUE), column(err1, 3, ORANGE), column(sq1, 4, ORANGE)

        params = T(f"w = 0    b = 0    η = {lr}", 26, MUTED).move_to(RIGHT * 3.7 + UP * 2.0)
        terms = " + ".join(short(v) for v in sq0)
        loss_f = tex(rf"L = \frac{{{terms}}}{{{m}}} = {short(loss0)}", 34).move_to(RIGHT * 3.7 + UP * 0.8)
        grads = VGroup(
            tex(rf"\frac{{\partial L}}{{\partial w}} = \frac{{2}}{{{m}}}\sum x_i e_i = {short(grad_w)}", 32, ORANGE),
            tex(rf"\frac{{\partial L}}{{\partial b}} = \frac{{2}}{{{m}}}\sum e_i = {short(grad_b)}", 32, ORANGE),
        ).arrange(DOWN, buff=0.3)
        updates = VGroup(
            tex(rf"w \leftarrow 0 - {lr}\cdot({short(grad_w)}) = {short(w1)}", 32, BLUE),
            tex(rf"b \leftarrow 0 - {lr}\cdot({short(grad_b)}) = {short(b1)}", 32, BLUE),
        ).arrange(DOWN, buff=0.25)
        fit(grads, 6.2).move_to(RIGHT * 3.7 + DOWN * 0.9)
        fit(updates, 6.2).move_to(RIGHT * 3.7 + DOWN * 2.85)
        result = T(f"perte : {short(loss0)}  →  {short(loss1)}", 36, FG, weight=BOLD).move_to(LEFT * 3.5 + DOWN * 2.9)

        self.play(*[FadeIn(h) for h in heads], Create(underline), FadeIn(params))
        self.play(LaggedStart(*[Write(c) for c in xs_col + ys_col], lag_ratio=0.08), run_time=1.5)

        self.stop("Passons à un exemple numérique complet. Nous initialisons w et b à zéro. Au départ, toutes les prédictions valent donc zéro. Nous pouvons alors calculer chaque erreur, puis sa contribution au carré.")
        self.play(LaggedStart(*[Write(c) for c in pred_col], lag_ratio=0.15), run_time=0.8)
        self.play(LaggedStart(*[Write(c) for c in err_col], lag_ratio=0.15), run_time=0.8)

        self.stop(f"Une fois toutes les erreurs au carré et moyennées, nous obtenons une perte initiale égale à {short(loss0)}. Cette valeur sert de référence : nous allons voir si la mise à jour fait réellement diminuer la perte.")
        self.play(LaggedStart(*[Write(c) for c in sq_col], lag_ratio=0.15), run_time=0.8)
        self.play(Write(loss_f), run_time=1.5)

        self.stop("Nous remontons maintenant ces erreurs pour calculer les deux gradients. Le gradient de w indique comment modifier la pente, celui de b comment déplacer toute la droite. Tous deux sont les données nécessaires à la mise à jour.")
        self.play(Write(grads[0]), run_time=1.2)
        self.play(Write(grads[1]), run_time=1.2)

        self.stop("Enfin, nous soustrayons η multiplié par chaque gradient. On prend la direction opposée aux gradients, car ils indiquent où la perte augmente le plus. Une petite mise à jour peut donc déjà déplacer le modèle vers un minimum.")
        self.play(Write(updates[0]), run_time=1.2)
        self.play(Write(updates[1]), run_time=1.2)

        self.stop(f"Après la mise à jour, nous refaisons le passage avant avec les nouveaux paramètres. Ici, la perte passe de {short(loss0)} à {short(loss1)}. Cette baisse confirme que le modèle s'améliore.")
        self.play(
            LaggedStart(
                *[ReplacementTransform(o, n) for o, n in zip(pred_col + err_col + sq_col, new_pred + new_err + new_sq)],
                lag_ratio=0.05,
            ),
            run_time=1.5,
        )
        self.play(Write(result))
        self.play(Create(frame(result, BLUE, 0.2)), run_time=0.6)

    def code_complet(self):
        self.begin("Code complet", "La fonction complète : quatre étapes répétées à chaque époque.")
        block = code(FULL_CODE, 20, width=12.4).move_to(DOWN * 0.8)
        self.play(FadeIn(block, shift=UP * 0.2), run_time=1.0)
        for lines, note in (
            ([3], "1. Forward Pass : calculer les prédictions."),
            ([4, 5], "2. Perte : erreur de chaque exemple, puis MSE."),
            ([7, 8, 9], "3. Rétropropagation : gradients pour w et b."),
            ([11, 12], "4. Mise à jour : faire un petit pas opposé au gradient."),
        ):
            self.stop(note)
            self.focus(block, lines)

    def entrainement(self):
        self.begin("Entraînement", "Répéter les quatre étapes : la droite se rapproche des points et la perte diminue.")
        axes, dots = data_axes(6.0, 4.2, LEFT * 3.5 + DOWN * 0.4)
        loss_axes = make_axes([0, 40, 10], [0, 11, 5], 4.6, 3.4, RIGHT * 3.9 + DOWN * 0.6)
        losses = train(41)[2]
        line = fit_line(axes, 0.0, 0.0)
        caption = T("y = w·x + b", 24, MUTED).next_to(axes, DOWN, buff=0.25)
        loss_caption = T("Perte (MSE)", 24, MUTED).next_to(loss_axes, DOWN, buff=0.25)

        def status(k):
            return T(f"époque {k}   ·   perte {fr(losses[k])}", 26, MUTED).move_to(RIGHT * 3.9 + UP * 1.7)

        label = status(0)
        self.play(Create(axes), Create(loss_axes), run_time=0.8)
        self.play(
            LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.1), FadeIn(caption), FadeIn(loss_caption)
        )
        self.play(Create(line), FadeIn(label))

        self.stop("Au départ, le modèle est loin d'être adapté. La droite est plate, puis les valeurs de w et b évoluent petit à petit. Chaque époque améliore la représentation jusqu'à réduire significativement la perte.")
        previous = 0
        for k in (1, 2, 3, 4, 6, 8, 12, 20, 40):
            w, b, _ = train(k)
            segment = VMobject(stroke_color=ORANGE, stroke_width=5).set_points_as_corners(
                [loss_axes.c2p(i, losses[i]) for i in range(previous, k + 1)]
            )
            self.play(
                Transform(line, fit_line(axes, w, b)), Create(segment), Transform(label, status(k)), run_time=0.55
            )
            previous = k

        self.stop("Après plusieurs époques, la courbe s'approche du nuage de points. Dans ce jeu de données, les vraies valeurs sont environ une pente de 2 et un biais de 1. Le modèle les retrouve sans les connaître directement au départ.")
        result = T(f"w = {fr(w)}   ·   b = {fr(b)}   (true values: 2 and 1)", 28).move_to(DOWN * 3.55)
        self.play(FadeIn(result, shift=UP * 0.2))

        self.stop("Une fois les paramètres appris, nous pouvons utiliser le modèle sur une nouvelle donnée. Nous n'avons pas besoin de refaire l'entraînement : il suffit d'appliquer la même formule avec w, b et la nouvelle valeur de x.")
        x_new = 2.8
        y_new = w * x_new + b
        drop = DashedLine(axes.c2p(x_new, 0), axes.c2p(x_new, y_new), color=MUTED)
        pred_dot = Dot(axes.c2p(x_new, y_new), radius=0.12, color=FG)
        answer = T(f"x = {x_new}   →   ŷ = {fr(w)} × {x_new} + {fr(b)} = {fr(y_new)}", 28).move_to(DOWN * 3.55)
        self.play(Create(drop), FadeIn(pred_dot, scale=0.5), FadeOut(result))
        self.play(FadeIn(answer, shift=UP * 0.2))

    def recap(self):
        self.begin("Récapitulatif", "Quatre étapes répétées à chaque époque jusqu'à ce que la perte soit suffisamment petite.")
        steps = [
            ("Forward Pass", r"\hat y = Xw + b", BLUE),
            ("Erreur", r"L = \frac{1}{m}\sum e^{2}", ORANGE),
            ("Gradients", r"\frac{\partial L}{\partial w},\ \frac{\partial L}{\partial b}", ORANGE),
            ("Mise à jour", r"w \leftarrow w - \eta\,\nabla_w L", BLUE),
        ]
        cards = []
        for i, (name, formula, color) in enumerate(steps, start=1):
            box = RoundedRectangle(
                corner_radius=0.2, width=2.5, height=2.1, fill_color=PANEL, fill_opacity=1, stroke_color=color, stroke_width=2.5
            )
            content = VGroup(
                T(str(i), 22, color, weight=BOLD),
                fit(T(name, 23, weight=BOLD), 2.2),
                fit(tex(formula, 30, color), 2.2),
            ).arrange(DOWN, buff=0.22)
            cards.append(VGroup(box, content.move_to(box)))
        arrows = [tex(r"\rightarrow", 36, MUTED) for _ in range(3)]
        row = VGroup(cards[0], arrows[0], cards[1], arrows[1], cards[2], arrows[2], cards[3])
        row.arrange(RIGHT, buff=0.2).move_to(UP * 0.7)

        loop_arrow = ArcBetweenPoints(cards[3].get_bottom(), cards[0].get_bottom(), angle=-PI / 2.2, color=MUTED, stroke_width=3)
        loop_arrow.add_tip(tip_length=0.25)
        repeat = T("× époques", 26, MUTED).next_to(loop_arrow.point_from_proportion(0.5), DOWN, buff=0.15)

        self.play(LaggedStart(*[FadeIn(m, shift=UP * 0.2) for m in row], lag_ratio=0.12), run_time=1.6)
        self.play(Create(loop_arrow), FadeIn(repeat))

        self.stop("Pour résumer, l'entraînement est une boucle continue : nous faisons le passage avant, calculons la perte, rétropropageons les gradients, puis mettons les paramètres à jour. Chaque parcours complet des données constitue une époque.", loop=True)
        for card, (_, _, color) in zip(cards, steps):
            self.play(card[0].animate.set_fill(color, opacity=0.35), run_time=0.45)
            self.play(card[0].animate.set_fill(PANEL, opacity=1), run_time=0.25)

        self.stop("Voilà le processus complet, du premier calcul jusqu'à la mise à jour. Merci pour votre attention, je suis prêt pour vos questions.")
        thank_you = T("Merci ! Des questions ?", 34).move_to(DOWN * 3.35)
        self.play(FadeIn(thank_you, shift=UP * 0.2))
