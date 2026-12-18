/* Draws Python-generated character grids on a canvas and plays the timeline:
 * black -> top-to-bottom reveal -> wind fades in -> seamless loop.
 * A plain script (no modules) so that index.html also works from file://.
 */
(function () {
  "use strict";

  const TYPES = { uint8: Uint8Array, int8: Int8Array, uint16: Uint16Array, uint32: Uint32Array };
  const BLACK = 0xff000000;
  const GREY = new Uint32Array(256).map((_, v) => (0xff000000 | (v << 16) | (v << 8) | v) >>> 0);
  const LEAD = 0.5; // seconds of empty canvas before the reveal

  function decode(buffer) {
    const headerLength = new DataView(buffer).getUint32(0, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headerLength)));
    const base = 4 + headerLength;
    for (const a of header.arrays) {
      header[a.name] = new TYPES[a.dtype](buffer, base + a.offset, a.length);
    }
    return header;
  }

  /* base64 + gzip string written by core/web_package.py */
  async function decodeEmbedded(text) {
    const bytes = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
    if (!window.DecompressionStream) throw new Error("Please use a current Chrome, Edge, Firefox or Safari.");
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    return decode(await new Response(stream).arrayBuffer());
  }

  class PortraitPlayer {
    constructor(canvas, onState) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d", { alpha: false });
      this.onState = onState || function () {};
      this.data = null;
      this.speed = 1;
      this.loop = true;
      this.wind = true;
      this.color = false;
      this.typography = false;
      this.state = "empty"; // empty | blank | playing | paused | still
      this.time = 0;
      this._tick = this._tick.bind(this);
      this._raf = 0;
    }

    load(data) {
      this.stop();
      this.data = data;
      this.binaryMask = null;
      const { cols, rows, cellW, cellH } = data;
      this.width = cols * cellW;
      this.height = rows * cellH;
      this.canvas.width = this.width;
      this.canvas.height = this.height;
      // characters are painted at full size here, then shown on the visible canvas
      this.full = document.createElement("canvas");
      this.full.width = this.width;
      this.full.height = this.height;
      this.fullCtx = this.full.getContext("2d", { alpha: false });
      this.halves = [];
      this.image = this.fullCtx.createImageData(this.width, this.height);
      this.pixels = new Uint32Array(this.image.data.buffer);
      this.shownGlyph = new Uint8Array(cols * rows);
      this.shownGrey = new Uint8Array(cols * rows);
      this.shownColour = new Uint8Array(cols * rows);
      this._prepareStyles();
      this.showStill();
    }

    /* "color" shows photo colors. "typography" builds the picture from one word,
     * or from 0 and 1 digits when it is set to "binary". */
    setStyle(name, on) {
      this[name] = on;
      if (on === "binary" && this.data && !this.binaryMask) this.binaryMask = this._digitMask();
      if (!this.data || this.state === "empty" || this.state === "blank") return;
      if (this.time < this.data.revealDuration && this.state !== "still") {
        this._drawReveal(Math.max(0, this.time));
        return;
      }
      for (let i = 0; i < this.shownGlyph.length; i++) {
        this._cell(i, this.shownGlyph[i], this.shownGrey[i], this.shownColour[i]);
      }
      this._present();
    }

    /* rows of fixed pseudo-random 0 and 1, the same size as the artwork */
    _digitMask() {
      const sheet = document.createElement("canvas");
      sheet.width = this.width;
      sheet.height = this.height;
      const ctx = sheet.getContext("2d", { willReadFrequently: true });
      const px = Math.max(11, Math.round(this.height / 165));
      ctx.font = `bold ${px}px Consolas, "DejaVu Sans Mono", "Courier New", monospace`;
      ctx.textBaseline = "top";
      ctx.fillStyle = "#fff";
      ctx.strokeStyle = "#fff"; // thicken the digits so they give off as much light as the letters
      ctx.lineWidth = px * 0.025;
      const perRow = Math.ceil(this.width / ctx.measureText("0").width) + 1;
      let seed = 7;
      for (let y = 0; y < this.height; y += Math.round(px * 0.84)) {
        let line = "";
        for (let i = 0; i < perRow; i++) {
          seed = (seed * 16807) % 2147483647;
          line += (seed >> 16) & 1;
        }
        ctx.fillText(line, 0, y);
        ctx.strokeText(line, 0, y);
      }
      const rgba = ctx.getImageData(0, 0, this.width, this.height).data;
      const mask = new Uint8Array(this.width * this.height);
      for (let i = 0; i < mask.length; i++) mask[i] = rgba[i * 4 + 3]; // glyph coverage
      return mask;
    }

    _prepareStyles() {
      const d = this.data;
      const cells = d.cols * d.rows;
      // pixel value for a brightness, plain and tinted
      this.tintLut = [];
      for (let t = 0; t < d.tints.length / 3; t++) {
        const r = d.tints[t * 3], g = d.tints[t * 3 + 1], b = d.tints[t * 3 + 2];
        this.tintLut.push(GREY.map((_, v) => (0xff000000 | (Math.min(255, (v * b) >> 8) << 16) |
          (Math.min(255, (v * g) >> 8) << 8) | Math.min(255, (v * r) >> 8)) >>> 0));
      }
      // full-resolution tone image for typography: letters reveal fine detail
      const small = document.createElement("canvas");
      small.width = d.toneW;
      small.height = d.toneH;
      const smallCtx = small.getContext("2d");
      const grey = smallCtx.createImageData(d.toneW, d.toneH);
      const words = new Uint32Array(grey.data.buffer);
      for (let i = 0; i < d.tone.length; i++) words[i] = GREY[d.tone[i]];
      smallCtx.putImageData(grey, 0, 0);
      const big = document.createElement("canvas");
      big.width = this.width;
      big.height = this.height;
      const bigCtx = big.getContext("2d", { willReadFrequently: true });
      bigCtx.drawImage(small, 0, 0, this.width, this.height);
      const data = bigCtx.getImageData(0, 0, this.width, this.height).data;
      this.fineTone = new Uint8Array(this.width * this.height);
      for (let i = 0; i < this.fineTone.length; i++) this.fineTone[i] = data[i * 4];
      this.dynamic = new Uint8Array(cells);
      for (const i of d.cells) this.dynamic[i] = 1;
    }

    /* brightness of a moving cell, recovered from its character and grey level */
    _cellTone(glyph, grey) {
      if (!glyph) return 0;
      const cover = Math.max(this.data.coverage[glyph], 0.12);
      return Math.min(255, Math.pow((grey / 255) * Math.pow(cover, 0.8), 1 / 0.9) * 255);
    }

    /* ---------- drawing ---------- */
    /* Paints one cell. ox/oy is where it lands; level scales its brightness. */
    _paint(index, glyph, grey, colour, ox, oy, level, overlay) {
      const d = this.data;
      const { cols, cellW, cellH, atlas, textMask } = d;
      const width = this.width, pixels = this.pixels;
      const lut = this.color ? this.tintLut[colour] : GREY;
      const homeX = (index % cols) * cellW, homeY = Math.floor(index / cols) * cellH;
      let dst = oy * width + ox;
      let src = glyph * cellW * cellH;
      let home = homeY * width + homeX;
      const flat = this.dynamic[index] ? this._cellTone(glyph, grey) : -1;
      const binary = this.typography === "binary";
      const letters = binary ? this.binaryMask : textMask;
      const gain = binary ? 1.95 : 1.72; // brightness tuned so ASCII, name and binary look equally bright
      for (let y = 0; y < cellH; y++, dst += width, home += width) {
        for (let x = 0; x < cellW; x++, src++) {
          let v;
          if (this.typography) {
            const tone = flat < 0 ? this.fineTone[home + x] : flat;
            const shade = binary ? (tone * tone) / 720 + tone * 0.68 : tone; // keep eyes and lips clear
            v = Math.min(255, (letters[home + x] * shade * level * gain) / 255) | 0;
          } else {
            v = ((atlas[src] * grey * level + 127) / 255) | 0;
            if (v > 255) v = 255;
          }
          if (v > 0 || !overlay) pixels[dst + x] = lut[v];
        }
      }
    }

    _cell(index, glyph, grey, colour) {
      const { cols, cellW, cellH } = this.data;
      this._paint(index, glyph, grey, colour, (index % cols) * cellW, Math.floor(index / cols) * cellH, 1, false);
      this.shownGlyph[index] = glyph;
      this.shownGrey[index] = grey;
      this.shownColour[index] = colour;
    }

    _drawBase() {
      const d = this.data;
      for (let i = 0; i < d.baseGlyph.length; i++) this._cell(i, d.baseGlyph[i], d.baseGrey[i], d.baseColour[i]);
      this._present();
    }

    _drawFrame(glyphs, greys, colours, frame) {
      const cells = this.data.cells;
      const offset = frame * cells.length;
      let changed = false;
      for (let k = 0; k < cells.length; k++) {
        const i = cells[k], g = glyphs[offset + k], v = greys[offset + k], c = colours[offset + k];
        if (g !== this.shownGlyph[i] || v !== this.shownGrey[i] || (this.color && c !== this.shownColour[i])) {
          this._cell(i, g, v, c);
          changed = true;
        }
      }
      if (changed) this._present();
    }

    /* Make the visible canvas as large as the screen pixels it covers. Letting CSS
     * shrink a big canvas skips pixels, which shows up as black lines between the
     * rows of characters; halving step by step averages them instead. */
    fit(pixelWidth) {
      if (!this.data) return;
      const width = Math.max(1, Math.min(this.width, Math.round(pixelWidth)));
      const height = Math.round((width * this.height) / this.width);
      if (width === this.canvas.width && height === this.canvas.height) return;
      this.canvas.width = width;
      this.canvas.height = height;
      this.halves = [];
      for (let w = this.width, h = this.height; w > width * 2;) {
        const step = document.createElement("canvas");
        step.width = w = Math.ceil(w / 2);
        step.height = h = Math.ceil(h / 2);
        this.halves.push(step);
      }
      this._show();
    }

    _show() {
      let source = this.full;
      for (const step of this.halves) {
        const ctx = step.getContext("2d", { alpha: false });
        ctx.imageSmoothingQuality = "high";
        ctx.drawImage(source, 0, 0, step.width, step.height);
        source = step;
      }
      this.ctx.imageSmoothingQuality = "high";
      this.ctx.drawImage(source, 0, 0, this.canvas.width, this.canvas.height);
    }

    _present() {
      this.fullCtx.putImageData(this.image, 0, 0);
      this._show();
    }

    _clear() {
      this.pixels.fill(BLACK);
      this.shownGlyph.fill(0);
      this.shownGrey.fill(0);
    }

    /* mirrors render_reveal() in core/ascii_renderer.py */
    _drawReveal(t) {
      const d = this.data;
      const { cols, cellW, cellH, start, dx, dy, baseGlyph, baseGrey, baseColour } = d;
      this.pixels.fill(BLACK);
      for (let i = 0; i < baseGlyph.length; i++) {
        this.shownGlyph[i] = baseGlyph[i];
        this.shownGrey[i] = baseGrey[i];
        this.shownColour[i] = baseColour[i];
        if (!baseGlyph[i]) continue;
        const p = (t - start[i] / 1000) / d.settle;
        if (p <= 0) continue;
        let x = (i % cols) * cellW, y = Math.floor(i / cols) * cellH, level = 1;
        if (p < 1) {
          const rest = (1 - p) * (1 - p);
          x = Math.max(0, Math.min(this.width - cellW, x + Math.round(dx[i] * rest)));
          y = Math.max(0, Math.min(this.height - cellH, y + Math.round(dy[i] * rest)));
          level = 0.35 + 0.65 * p + (70 * (1 - p)) / Math.max(baseGrey[i], 40);
        }
        this._paint(i, baseGlyph[i], baseGrey[i], baseColour[i], x, y, level, true);
      }
      this._present();
    }

    /* ---------- timeline ---------- */
    get rampDuration() { return this.data.rampFrames / this.data.fps; }
    get loopDuration() { return this.data.loopFrames / this.data.fps; }

    showStill() {
      if (!this.data) return;
      this.stop();
      this._drawBase();
      this._set("still", "complete");
    }

    showBlank() {
      if (!this.data) return;
      this.stop();
      this._clear();
      this._present();
      this.time = -LEAD;
      this._set("blank", "empty canvas");
    }

    /* Stage 1-6 from the beginning. */
    start() {
      if (!this.data) return;
      this.showBlank();
      this._run();
    }

    pause() {
      if (this.state !== "playing") return;
      cancelAnimationFrame(this._raf);
      this._set("paused", this.phase);
    }

    resume() {
      if (!this.data || this.state === "playing") return;
      if (this.state === "still") { // go straight to the wind
        if (!this.data.loopFrames) return;
        this.time = this.data.revealDuration;
        this._drawBase();
      }
      this._run();
    }

    stop() {
      cancelAnimationFrame(this._raf);
    }

    _run() {
      this.stop();
      this._last = null;
      this._set("playing", this.phase);
      this._raf = requestAnimationFrame(this._tick);
    }

    _set(state, phase) {
      this.state = state;
      this.phase = phase;
      this.onState(state, phase);
    }

    _phase(phase) {
      if (phase !== this.phase) this._set(this.state, phase);
    }

    _tick(now) {
      const d = this.data;
      const dt = this._last === null ? 0 : Math.min(0.1, (now - this._last) / 1000);
      this._last = now;
      const inWind = this.time >= d.revealDuration;
      this.time += inWind ? dt * this.speed : dt;
      const t = this.time;
      let done = false;

      if (t < 0) {
        this._phase("empty canvas");
      } else if (t < d.revealDuration) {
        this._phase(t < d.revealDuration * 0.3 ? "initial reveal" : "portrait forming");
        this._drawReveal(t);
      } else {
        if (!inWind) { this._clear(); this._drawBase(); }
        const w = t - d.revealDuration;
        if (!d.loopFrames || !this.wind) {
          done = true;
        } else if (w < this.rampDuration) {
          this._phase("wind rising");
          this._drawFrame(d.rampGlyph, d.rampGrey, d.rampColour, Math.min(d.rampFrames - 1, Math.floor(w * d.fps)));
        } else {
          this._phase("flowing hair");
          const elapsed = w - this.rampDuration;
          if (!this.loop && elapsed >= this.loopDuration) done = true;
          else this._drawFrame(d.loopGlyph, d.loopGrey, d.loopColour, Math.floor(elapsed * d.fps) % d.loopFrames);
        }
      }

      if (done) { this._drawBase(); this._set("still", "complete"); return; }
      this._raf = requestAnimationFrame(this._tick);
    }
  }

  window.Portrait = { PortraitPlayer, decode, decodeEmbedded };
})();
