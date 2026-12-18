# Revathi: living ASCII portrait

## Open the site

Double-click `index.html`. It needs no server or internet connection.

**The page is locked.** It asks for a 4-digit code, and the picture only opens with the right one.
The picture data is encrypted in `portrait-data.locked.js`; the code is not written anywhere in the project.

The letter (envelope button, top left) comes from `letter.txt` and is encrypted together with the picture.
Keep `letter.txt` on your own computer only.

To change the code or the letter (needs the `cryptography` package):

    .venv\Scripts\python.exe lock_data.py NEWCODE

| Action | Mouse / keyboard | Phone |
|---|---|---|
| Replay the reveal | Replay button, `R` | Replay button |
| Photo colours on / off | Color button, `C` | Color button |
| "REVATHI" typography on / off | Typography button, `T` | Typography button |
| Zoom (100% to 600%) | `+` / `-` buttons or mouse wheel | `+` / `-` buttons or pinch |
| Move around when zoomed | Drag | Drag with one finger |
| Back to 100% | Click the percentage, `0` | Tap the percentage |
| Sparkles | Click anywhere | Tap anywhere |

**To put it online**, upload these, keeping the folder layout:
`index.html`, `portrait-data.locked.js`, `preview.jpg`, `static/js/canvas_renderer.js`, `static/js/music.js`
and `static/webfonts/`.
Keep `portrait-data.js` (the unlocked picture), the photo and `outputs/` on your own computer only.

## Studio (change the photo or settings, export files)

Double-click `run.bat`, or run `.venv\Scripts\python.exe app.py` and open <http://127.0.0.1:5000>.

The studio has photo upload, image and wind sliders, a hair mask editor, and PNG, TXT, GIF, MP4
and single-file web page exports. Its own preview and its image/video exports use the white
character style; the Color and Typography looks are in `index.html` and the web page export.

After changing the photo in `assets/reference/portrait.png`, rebuild the site with:

    .venv\Scripts\python.exe build_standalone.py
    .venv\Scripts\python.exe lock_data.py CODE

Ready-made files are in `outputs/`: `portrait.png` and `portrait_animation.mp4`.

`REMOVE_HALO` in `config.py` is off, so every loose strand of hair is kept. Set it to `True` to strip
the soft haze around the hair (some loose strands go with it), then rebuild.

## How it works

1. `core/segmentation.py` finds hair, faces, jewellery and clothing with two pretrained models.
2. `core/hair_mask.py` softens the hair edges and locks faces, neck and jewellery in place.
3. `core/image_processor.py` turns the photo into brightness values on a black background.
4. `core/wind_simulation.py` moves the hair: roots stay still, ends move most, and the loop has no seam.
5. `core/character_mapper.py` chooses a character for every cell, frame by frame.
6. `static/js/canvas_renderer.js` draws the result in the browser.

## Setup on another computer

Python 3.11 or newer. `run.bat` installs `requirements.txt` on first start. The first build downloads
the two models from Hugging Face:

- `jonathandinu/face-parsing` is trained on CelebAMask-HQ, which is for non-commercial research.
  Check this before using the project commercially.
- `mattmdjaga/segformer_b2_clothes`

Tests: `.venv\Scripts\python.exe -m pytest`
