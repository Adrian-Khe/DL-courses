# Slides Manim : Backpropagation

Presentation en francais expliquant la backpropagation d'un neurone lineaire,
avec les equations, le passage avant, le calcul du MSE et le code NumPy.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Rendu et presentation

```bash
manim-slides render -ql backpropagation.py BackpropagationSlides   # apercu rapide
manim-slides render -qh backpropagation.py BackpropagationSlides   # haute qualite
manim-slides present BackpropagationSlides                         # lance la presentation
```

La presentation avance a chaque pression de touche (fleches par defaut ; `manim-slides wizard` pour changer).
`present` ouvre une fenetre Qt : `pip install "manim-slides[pyside6]"`.

Sans ecran (SSH), exporter en HTML puis ouvrir `slides.html` dans un navigateur
(fleches du clavier pour avancer) :

```bash
manim-slides convert BackpropagationSlides slides.html --one-file
```
