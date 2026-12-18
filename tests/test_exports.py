import gzip
import io
import json
import struct
import time

import cv2
import numpy as np
import pytest
from PIL import Image

import config
from app import create_app
from core import export_manager, web_package

from conftest import FAST, synthetic_portrait


def test_png_is_high_resolution_and_grey(animation, tmp_path):
    with Image.open(export_manager.export_png(animation, tmp_path / "a.png", scale=2)) as image:
        assert image.size == (animation.layout.size[0] * 2, animation.layout.size[1] * 2)
        assert image.mode == "L" and np.array(image)[:10, :10].max() == 0


def test_txt_matches_the_grid(animation, tmp_path):
    lines = export_manager.export_txt(animation, tmp_path / "a.txt").read_text("utf-8").split("\n")[:-1]
    assert len(lines) == animation.layout.rows
    assert max(map(len, lines)) <= animation.layout.cols
    assert "".join(lines).strip()


def test_gif_has_reveal_motion_and_loops(animation, tmp_path):
    path = export_manager.export_gif(animation, tmp_path / "a.gif", width=360, fps=10)
    with Image.open(path) as gif:
        assert gif.info["loop"] == 0 and gif.n_frames > 25
        assert np.array(gif.convert("L")).max() == 0, "first frame is the empty canvas"
        gif.seek(gif.n_frames // 2)
        assert np.array(gif.convert("L")).max() > 100
        ratio = gif.size[0] / gif.size[1]
    assert ratio == pytest.approx(animation.layout.size[0] / animation.layout.size[1], rel=0.01)


def test_mp4_is_readable(animation, tmp_path):
    path = export_manager.export_mp4(animation, tmp_path / "a.mp4", width=480, fps=12, loops=1)
    video = cv2.VideoCapture(str(path))
    assert video.get(cv2.CAP_PROP_FRAME_WIDTH) == 480
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) > 40
    assert video.read()[0]
    video.release()


def parse_package(blob):
    (length,) = struct.unpack("<I", blob[:4])
    return json.loads(blob[4:4 + length]), blob[4 + length:]


def test_browser_package_round_trip(animation):
    header, body = parse_package(animation.encode())
    spec = {a["name"]: a for a in header["arrays"]}
    base = spec["baseGlyph"]
    stored = np.frombuffer(body, np.uint8, base["length"], base["offset"])
    assert np.array_equal(stored, animation.base_glyph.ravel())
    assert all(a["offset"] % 4 == 0 for a in header["arrays"])


def test_standalone_html_is_self_contained(animation, tmp_path):
    page = web_package.export_html(animation, tmp_path / "a.html").read_text("utf-8")
    assert "PORTRAIT_DATA" in page and "class PortraitPlayer" in page and "<script src=" not in page


# ---------- the whole web workflow ----------
def wait(client, response):
    assert response.status_code == 202, response.get_json()
    job = response.get_json()
    for _ in range(600):
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.1)
        job = client.get(f"/api/job/{job['id']}").get_json()
    assert job["status"] == "done", job
    return job["result"]


def test_web_workflow(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path / "up")
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "out")
    bgr, seg = synthetic_portrait()
    monkeypatch.setattr("app.segment", lambda image: seg)
    client = create_app().test_client()

    page = client.get("/")
    assert page.status_code == 200 and b"Generate portrait" in page.data

    assert client.post("/api/upload", data={}).status_code == 400
    bad = client.post("/api/upload", data={"photo": (io.BytesIO(b"junk"), "a.png")})
    assert bad.status_code == 400 and "image" in bad.get_json()["error"]

    png = cv2.imencode(".png", bgr)[1].tobytes()
    info = client.post("/api/upload", data={"photo": (io.BytesIO(png), "me.png")}).get_json()
    assert (info["width"], info["height"]) == (600, 640)
    assert client.get(f"/api/image/{info['id']}").status_code == 200

    result = wait(client, client.post("/api/generate", json={"image_id": info["id"], "settings": FAST}))
    data = client.get(f"/api/animation/{result['animation_id']}")
    header, _ = parse_package(gzip.decompress(data.data))
    assert header["loopFrames"] == 24

    # manual mask correction
    mask = client.get(f"/api/mask/{info['id']}")
    assert mask.status_code == 200
    edits = np.zeros((640, 600, 4), np.uint8)
    edits[20:60, 20:60] = (0, 0, 255, 255)  # BGRA red = add
    saved = client.post(f"/api/mask/{info['id']}",
                        data={"edits": (io.BytesIO(cv2.imencode(".png", edits)[1].tobytes()), "e.png")})
    assert saved.get_json() == {"added": 1600, "removed": 0}
    updated = cv2.imdecode(np.frombuffer(client.get(f"/api/mask/{info['id']}").data, np.uint8), 0)
    assert updated[40, 40] == 255
    assert client.delete(f"/api/mask/{info['id']}").status_code == 200

    for kind in ("png", "txt", "gif", "mp4", "html"):
        exported = wait(client, client.post(f"/api/export/{result['animation_id']}",
                                            json={"type": kind, "width": 360, "fps": 12, "loops": 1}))
        download = client.get(exported["url"])
        assert download.status_code == 200 and len(download.data) > 500
        download.close()

    assert client.post(f"/api/export/{result['animation_id']}", json={"type": "exe"}).status_code == 400
    assert client.post("/api/generate", json={"image_id": "nope"}).status_code == 404
    assert client.get("/api/download/../config.py").status_code == 404
