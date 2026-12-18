/* Transport buttons, playback speed and looping for the preview canvas. */
(function () {
  "use strict";

  window.createControls = function () {
    const $ = (id) => document.getElementById(id);
    const canvas = $("stage");
    const buttons = ["start", "pause", "resume", "reset", "fullscreen"].map($);
    let summary = "";

    const player = new Portrait.PortraitPlayer(canvas, (state, phase) => {
      $("pause").disabled = state !== "playing";
      $("resume").disabled = state === "playing" || state === "blank" || (state === "still" && !player.data.loopFrames);
      const label = { playing: phase, paused: "paused", blank: "empty canvas", still: "complete portrait" }[state];
      $("status").textContent = summary + (label ? "  ·  " + label : "");
    });

    $("start").onclick = () => player.start();
    $("pause").onclick = () => player.pause();
    $("resume").onclick = () => player.resume();
    $("fullscreen").onclick = () => canvas.parentElement.requestFullscreen();
    $("speed").oninput = (e) => {
      player.speed = Number(e.target.value);
      e.target.parentElement.querySelector("output").textContent = player.speed.toFixed(2) + "×";
    };
    $("loop").onchange = (e) => { player.loop = e.target.checked; };
    $("speed").dispatchEvent(new Event("input"));

    return {
      player,
      async load(buffer, text) {
        summary = text;
        player.load(Portrait.decode(buffer));
        buttons.forEach((b) => { b.disabled = false; });
        $("pause").disabled = true;
        $("resume").disabled = !player.data.loopFrames;
        $("empty").hidden = true;
      },
      clear() {
        player.stop();
        player.data = null;
        player.state = "empty";
        canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
        canvas.getContext("2d").fillRect(0, 0, canvas.width, canvas.height);
        buttons.concat($("pause"), $("resume")).forEach((b) => { b.disabled = true; });
        $("empty").hidden = false;
        $("status").textContent = "No portrait yet.";
      },
    };
  };
})();
