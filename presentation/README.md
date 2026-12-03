# Presentation

Slide deck for the final talk: goals, chronology, how DreamerV3 works, how
we ran it on PERUN (the plain commands behind `scripts/perun.sh`), results,
errors and real-world applications. 31 slides plus 4 backup slides for
questions; about 26 minutes with the full script.

It is a [HyperFrames](https://hyperframes.heygen.com) slideshow: an HTML
page with one scene per slide, served by the `hyperframes` command line
tool. It needs Node.js on the laptop (not Docker, not Python).

| Path | What it is |
|------|------------|
| `SCRIPT.md` | what to say on each slide, with times (generated) |
| `composition/index.html` | the deck (generated, do not edit by hand) |
| `composition/assets/` | gameplay videos, open-loop GIF, figures, fonts, GSAP |
| `src/slides.html` | slide content and speaker script: edit this |
| `src/template.html` | page style and the timeline script |
| `src/build_deck.py` | builds `index.html` and `SCRIPT.md` from `src/` |

## Present

From the repo root:

```sh
npm run present
```

(the same as `npx --yes hyperframes@0.10.10 present presentation/composition`).

Open the printed URL (`http://localhost:3004`). Arrow keys or space move
between slides; a slide with parts reveals them one click at a time. Press
**P** (or the Present button) to open the audience tab; your own tab becomes
the presenter view with the speaker notes. Videos start with their own play
button.

- Google Meet: share the audience **tab** ("Share screen → A tab").
- Zoom: drag the audience tab into its own window and share that window.
- On the conclusions slide, the "Likely questions" button opens the backup
  slides; Back returns to the conclusions.

Fonts and GSAP are in `assets/`, so the deck runs offline; only the first
`npx` run needs the internet to download the tool.

## Change a slide

1. Edit `src/slides.html`. Each slide is one block:
   `<!-- SLIDE id | Label | fragments | main -->`, the slide HTML,
   `<!-- NOTES -->`, then what to say. A `<tmd>` element holds a table
   written as `| a | b |` rows.
2. Rebuild from the repo root: `npm run build-deck` (runs
   `python3 presentation/src/build_deck.py`; standard library only, so
   host Python is fine).
3. Check: `npm run check-deck`.

Every number on the slides comes from `docs/report/report.md`. The
application slides (28 to 30) cite published work, not our results.
Do not use `hyperframes render`: it turns a deck into a video and keeps only
the first slide.
