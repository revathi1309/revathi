"""Flask server for the ASCII Portrait Studio.   python app.py  ->  http://127.0.0.1:5000"""
from __future__ import annotations

import argparse
import gzip
import io
import logging
import threading
import uuid
import webbrowser
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file, send_from_directory
from werkzeug.exceptions import HTTPException

import config
from core import export_manager, web_package
from core.animation_engine import PortraitAnimator
from core.hair_mask import build_mattes
from core.image_loader import ImageLoadError, load_image
from core.segmentation import segment

log = logging.getLogger("studio")
MAX_IMAGES, MAX_ANIMATIONS, MAX_JOBS = 8, 3, 60


@dataclass
class Photo:
    id: str
    bgr: np.ndarray
    seg: object = None
    add: np.ndarray | None = None
    remove: np.ndarray | None = None
    mattes: dict | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def prepare(self) -> None:
        """Segment and matte once; both are reused until the mask is edited."""
        with self.lock:
            if self.seg is None:
                self.seg = segment(self.bgr)
            if self.mattes is None:
                self.mattes = build_mattes(self.bgr, self.seg.masks, self.add, self.remove)


@dataclass
class Job:
    id: str
    status: str = "queued"  # queued | running | done | error
    progress: float = 0.0
    message: str = "Waiting"
    result: dict | None = None
    error: str | None = None

    def update(self, progress: float, message: str) -> None:
        self.progress, self.message = round(float(progress), 3), message

    def public(self) -> dict:
        return {k: getattr(self, k) for k in ("id", "status", "progress", "message", "result", "error")}


class Store:
    def __init__(self) -> None:
        self.photos: OrderedDict[str, Photo] = OrderedDict()
        self.animations: OrderedDict[str, object] = OrderedDict()
        self.jobs: OrderedDict[str, Job] = OrderedDict()
        self.pool = ThreadPoolExecutor(max_workers=1)  # one heavy task at a time

    @staticmethod
    def put(table: OrderedDict, key: str, value, limit: int) -> None:
        table[key] = value
        while len(table) > limit:
            table.popitem(last=False)

    def run(self, work) -> Job:
        job = Job(uuid.uuid4().hex)
        self.put(self.jobs, job.id, job, MAX_JOBS)

        def task():
            job.status = "running"
            try:
                job.result = work(job)
                job.status, job.progress, job.message = "done", 1.0, "Done"
            except MemoryError:
                job.status, job.error = "error", "Out of memory. Try a lower quality preset."
            except Exception as exc:  # report to the browser instead of dying silently
                log.exception("Job failed")
                job.status, job.error = "error", f"{type(exc).__name__}: {exc}"

        self.pool.submit(task)
        return job


class ApiError(Exception):
    def __init__(self, message: str, code: int = 400):
        super().__init__(message)
        self.code = code


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_BYTES
    store = app.store = Store()
    config.UPLOAD_DIR.mkdir(exist_ok=True)
    config.OUTPUT_DIR.mkdir(exist_ok=True)

    def find(table, key, what):
        item = table.get(str(key))
        if item is None:
            raise ApiError(f"That {what} has expired. Please upload or generate again.", 404)
        return item

    def add_photo(bgr: np.ndarray) -> Response:
        photo = Photo(uuid.uuid4().hex, bgr)
        store.put(store.photos, photo.id, photo, MAX_IMAGES)
        cv2.imwrite(str(config.UPLOAD_DIR / f"{photo.id}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        return jsonify(id=photo.id, width=bgr.shape[1], height=bgr.shape[0])

    def png(array: np.ndarray) -> Response:
        ok, data = cv2.imencode(".png", array)
        if not ok:
            raise ApiError("Could not encode the image.", 500)
        return Response(data.tobytes(), mimetype="image/png", headers={"Cache-Control": "no-store"})

    @app.errorhandler(ApiError)
    def api_error(exc):
        return jsonify(error=str(exc)), exc.code

    @app.errorhandler(ImageLoadError)
    def bad_image(exc):
        return jsonify(error=str(exc)), 400

    @app.errorhandler(HTTPException)
    def http_error(exc):
        message = "The file is too large (30 MB maximum)." if exc.code == 413 else exc.description
        return jsonify(error=message), exc.code

    @app.get("/")
    def home():
        return render_template("index.html", palettes=config.PALETTES, presets=config.QUALITY_PRESETS,
                               defaults=config.Settings().to_dict(),
                               has_sample=config.REFERENCE_PHOTO.exists())

    @app.post("/api/upload")
    def upload():
        file = request.files.get("photo")
        if file is None or not file.filename:
            raise ApiError("Choose a photograph to upload.")
        return add_photo(load_image(file.read()))

    @app.post("/api/sample")
    def sample():
        if not config.REFERENCE_PHOTO.exists():
            raise ApiError("assets/reference/portrait.png is missing.", 404)
        return add_photo(load_image(config.REFERENCE_PHOTO))

    @app.get("/api/image/<image_id>")
    def image(image_id):
        find(store.photos, image_id, "photograph")
        return send_from_directory(config.UPLOAD_DIR, f"{image_id}.jpg")

    @app.post("/api/generate")
    def generate():
        body = request.get_json(silent=True) or {}
        photo = find(store.photos, body.get("image_id"), "photograph")
        settings = config.Settings.from_dict(body.get("settings"))

        def work(job: Job):
            job.update(0.03, "Finding hair, face and clothing")
            photo.prepare()
            job.update(0.30, "Building the portrait")
            animator = PortraitAnimator(photo.bgr, photo.seg, settings, mattes=photo.mattes)
            anim = animator.build(lambda f, m: job.update(0.35 + 0.55 * f, m), photo.seg.warnings)
            job.update(0.93, "Packaging")
            packed = gzip.compress(anim.encode(), compresslevel=5)
            anim_id = uuid.uuid4().hex
            store.put(store.animations, anim_id, (anim, packed), MAX_ANIMATIONS)
            return {"animation_id": anim_id, "cols": anim.layout.cols, "rows": anim.layout.rows,
                    "width": anim.layout.size[0], "height": anim.layout.size[1],
                    "characters": int(np.count_nonzero(anim.base_glyph)),
                    "method": photo.seg.method, "warnings": anim.warnings}

        return jsonify(store.run(work).public()), 202

    @app.get("/api/job/<job_id>")
    def job_status(job_id):
        return jsonify(find(store.jobs, job_id, "task").public())

    @app.get("/api/animation/<anim_id>")
    def animation(anim_id):
        _, packed = find(store.animations, anim_id, "animation")
        return Response(packed, mimetype="application/octet-stream", headers={"Content-Encoding": "gzip"})

    # ---------- manual hair mask ----------
    @app.get("/api/mask/<image_id>")
    def mask(image_id):
        photo = find(store.photos, image_id, "photograph")
        photo.prepare()
        return png(np.round(photo.mattes["hair"] * 255).astype(np.uint8))

    @app.get("/api/mask/<image_id>/edits")
    def mask_edits(image_id):
        """Saved strokes as an image: red = added, green = removed."""
        photo = find(store.photos, image_id, "photograph")
        layer = np.zeros(photo.bgr.shape[:2] + (4,), np.uint8)  # BGRA
        for mask_, channel in ((photo.add, 2), (photo.remove, 1)):
            if mask_ is not None:
                layer[mask_, channel] = 255
                layer[mask_, 3] = 255
        return png(layer)

    @app.post("/api/mask/<image_id>")
    def save_mask(image_id):
        photo = find(store.photos, image_id, "photograph")
        file = request.files.get("edits")
        if file is None:
            raise ApiError("No mask edits were received.")
        raw = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3 or raw.shape[2] != 4:
            raise ApiError("The mask edits must be an RGBA PNG.")
        h, w = photo.bgr.shape[:2]
        raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_NEAREST)
        painted = raw[..., 3] > 127
        with photo.lock:
            photo.add = painted & (raw[..., 2] > 127)
            photo.remove = painted & (raw[..., 1] > 127)
            photo.mattes = None
        photo.prepare()
        return jsonify(added=int(photo.add.sum()), removed=int(photo.remove.sum()))

    @app.delete("/api/mask/<image_id>")
    def reset_mask(image_id):
        photo = find(store.photos, image_id, "photograph")
        with photo.lock:
            photo.add = photo.remove = photo.mattes = None
        return jsonify(ok=True)

    # ---------- exports ----------
    @app.post("/api/export/<anim_id>")
    def export(anim_id):
        anim, _ = find(store.animations, anim_id, "animation")
        body = request.get_json(silent=True) or {}
        kind = body.get("type")
        if kind not in ("png", "txt", "gif", "mp4", "html"):
            raise ApiError("Unknown export type.")
        try:
            width = min(max(int(body.get("width", 900 if kind == "gif" else 1440)), 320), 2560)
            loops = min(max(int(body.get("loops", 2)), 1), 10)
            fps = int(body.get("fps", 15 if kind == "gif" else 30))
        except (TypeError, ValueError):
            raise ApiError("Export width, loops and frame rate must be numbers.")
        reveal = bool(body.get("include_reveal", True))

        def work(job: Job):
            name = f"ascii-portrait-{uuid.uuid4().hex[:10]}.{kind}"
            path = config.OUTPUT_DIR / name
            job.update(0.02, f"Writing {kind.upper()}")
            if kind == "png":
                export_manager.export_png(anim, path)
            elif kind == "txt":
                export_manager.export_txt(anim, path)
            elif kind == "html":
                web_package.export_html(anim, path)
            elif kind == "gif":
                export_manager.export_gif(anim, path, width, fps, reveal, job.update)
            else:
                export_manager.export_mp4(anim, path, width, fps, loops, reveal, job.update)
            return {"url": f"/api/download/{name}", "name": name, "bytes": path.stat().st_size}

        return jsonify(store.run(work).public()), 202

    @app.get("/api/download/<path:name>")
    def download(name):
        return send_from_directory(config.OUTPUT_DIR, name, as_attachment=True)

    # the standalone player, also reachable through the server
    @app.get("/player")
    def player():
        return send_file(config.BASE_DIR / "index.html")

    @app.get("/portrait-data.js")
    def player_data():
        return send_from_directory(config.BASE_DIR, "portrait-data.js")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--open", action="store_true", help="open the studio in your browser")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    app = create_app()
    url = f"http://127.0.0.1:{args.port}"
    print(f"ASCII Portrait Studio: {url}")
    if args.open:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    app.run(host="127.0.0.1", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
