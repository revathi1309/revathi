"""Lock the portrait with a code, so the page shows it only after the code is typed.

    .venv\\Scripts\\python.exe build_standalone.py          # makes portrait-data.js (plain)
    .venv\\Scripts\\python.exe lock_data.py CODE            # makes portrait-data.locked.js

The locked file is what goes online (index.html loads it). Keep portrait-data.js on your own
computer only. The code itself is not stored anywhere in the project.

The data is encrypted with AES-256-GCM; the key comes from the code through PBKDF2 (600,000
rounds). A short numeric code is still easy to guess for someone who downloads the locked file and
tries every code, so this keeps the page private from casual visitors, not from a determined one.
"""
from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

BASE = Path(__file__).resolve().parent
ROUNDS = 600_000
PREFIX = 'window.PORTRAIT_DATA = "'


def main() -> int:
    if len(sys.argv) != 2 or not sys.argv[1].strip():
        print(__doc__)
        return 1
    code = sys.argv[1].strip()
    plain = (BASE / "portrait-data.js").read_text(encoding="utf-8").strip()
    if not (plain.startswith(PREFIX) and plain.endswith('";')):
        print("portrait-data.js is not in the expected format. Run build_standalone.py first.")
        return 1
    secret = plain[len(PREFIX):-2].encode("ascii")  # the base64 + gzip text the page already understands

    salt, iv = os.urandom(16), os.urandom(12)
    key = PBKDF2HMAC(hashes.SHA256(), 32, salt, ROUNDS).derive(code.encode())
    sealed = AESGCM(key).encrypt(iv, secret, None)  # ciphertext followed by the 16-byte tag, as WebCrypto expects
    b64 = lambda raw: base64.b64encode(raw).decode()
    box = {"n": ROUNDS, "s": b64(salt), "i": b64(iv), "d": b64(sealed)}
    letter = BASE / "letter.txt"  # the words for the letter page; locked with the same code
    if letter.exists():
        li = os.urandom(12)
        text = letter.read_text(encoding="utf-8").strip().encode("utf-8")
        box.update(li=b64(li), l=b64(AESGCM(key).encrypt(li, text, None)))
    out = BASE / "portrait-data.locked.js"
    out.write_text("window.PORTRAIT_LOCKED = " + json.dumps(box) + ";\n", encoding="utf-8")
    print(f"Wrote {out.name} ({out.stat().st_size / 1e6:.1f} MB).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
