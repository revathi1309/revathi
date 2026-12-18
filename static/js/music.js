/* Soft background music made in the browser: no audio file to load, and the loop has no seam.
 * The same chords and piano line as the "for her" video.
 */
(function () {
  "use strict";

  const RATE = 22050, BAR = 4.8, NOTE = BAR / 6, VOLUME = 0.6;
  const CHORDS = [[-9, 7, 10, 14], [0, 3, 7, 10], [-4, 0, 3, 7], [-2, 2, 5, 7]];
  const TUNES = [[19, 22, 26, 22, 19, 15], [15, 19, 24, 19, 22, 19],
                 [12, 15, 20, 19, 15, 12], [14, 17, 22, 19, 17, 14]];
  const hz = (semi) => 220 * Math.pow(2, semi / 12);
  const turn = 2 * Math.PI;

  function compose() {
    const length = Math.round(BAR * CHORDS.length * RATE);
    const mix = new Float32Array(length);
    // whatever rings past the end wraps round to the start
    const add = (at, seconds, wave) => {
      const first = Math.round(at * RATE), count = Math.round(seconds * RATE);
      for (let i = 0; i < count; i++) mix[(first + i) % length] += wave(i / RATE);
    };

    CHORDS.forEach((chord, bar) => {
      const notes = chord.map(hz);
      add(bar * BAR, BAR, (t) => {
        let tone = 0;
        for (const f of notes) tone += Math.sin(turn * f * t) + 0.25 * Math.sin(2 * turn * f * t + 1);
        const fade = Math.min(t / 1.2, 1) * Math.min((BAR - t) / 1.0, 1);
        return tone * fade * (1 + 0.12 * Math.sin(turn * 4.2 * t)) * 0.026;
      });
    });

    TUNES.forEach((tune, bar) => tune.forEach((semi, step) => {
      const f = hz(semi);
      add(bar * BAR + step * NOTE + 0.3, 1.9, (t) => {
        const tone = Math.sin(turn * f * t) + 0.35 * Math.sin(2 * turn * f * t) * Math.exp(-t * 4)
                   + 0.12 * Math.sin(3 * turn * f * t) * Math.exp(-t * 7);
        return tone * Math.exp(-t * 2.4) * Math.min(t / 0.006, 1) * 0.11;
      });
    }));

    let peak = 0;
    for (const v of mix) peak = Math.max(peak, Math.abs(v));
    for (let i = 0; i < length; i++) mix[i] *= VOLUME / peak;
    return mix;
  }

  let samples = null, context = null;

  window.Music = {
    /* build the sound ahead of the first tap */
    prepare() {
      samples = samples || compose();
    },
    /* must be called from a tap or key press, or the browser keeps it silent */
    play() {
      const Context = window.AudioContext || window.webkitAudioContext;
      if (!Context) return false;
      if (!context) {
        this.prepare();
        context = new Context();
        const buffer = context.createBuffer(1, samples.length, RATE);
        buffer.getChannelData(0).set(samples);
        const source = context.createBufferSource(), fade = context.createGain();
        source.buffer = buffer;
        source.loop = true;
        fade.gain.setValueAtTime(0, context.currentTime);
        fade.gain.linearRampToValueAtTime(1, context.currentTime + 2.5);
        source.connect(fade);
        fade.connect(context.destination);
        source.start();
      }
      context.resume();
      return true;
    },
    pause() {
      if (context) context.suspend();
    },
    get state() {
      return context ? context.state : "off";
    },
  };
})();
