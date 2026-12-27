# Portfolio

**[aymenblk04.github.io](https://aymenblk04.github.io/)**, in English and in French.

One cloud of 9,000 points runs through the whole page. Scrolling moves every point to its place in the next project:

| Project | What the points show |
|---|---|
| EpiChron | Real and predicted age of the 859 people never seen in training |
| Averaged SGD | 300 runs of gradient descent on the exact risk, after 5,000 observations |
| Reservoir | 160 neurons and strong random connections (an illustration) |
| Skin lesions | 2,298 photos, by the score of the photo and the score of the answers |
| Chess Style Cloning | A position of the demo, with the moves preferred as Tal and as Petrosian |
| Extreme events | 500 simulated values of which 25 are wrong, and the two fits |

`lesions/` is a copy of `analyse/` from [skin-lesion-study](https://github.com/aymenblk04/skin-lesion-study).

No library, no build step: `index.html`, `style.css` and `cloud.js` (WebGL 2).

`build/shapes.py` writes the points (`shapes.bin`, `shapes.json`) from the repositories of the projects, cloned side by side:

```bash
python build/shapes.py path/to/repositories
```

Fonts: Geist and Jost, under the SIL Open Font License (`fonts/LICENSE`).
