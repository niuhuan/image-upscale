#!/usr/bin/env python3
"""Download two chapters of one comic from PicaComic into ./tmp for local tests.

Credentials are read from an ini file (default: ../pikapika/tmp/password.ini)
with keys `account` and `password` (the misspelt `passowrd` is accepted too).
"""

import argparse
import hashlib
import hmac
import json
import re
import socket
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SERVER = "https://picaapi.picacomic.com/"
API_KEY = "C69BAF41DA5ABD1FFEDC6D2FEA56B"
NONCE = "b1ab87b4800d4d4590a11701b8551afa"
SECRET = r"~d}$Q7$eIni=V)9\RK/P.RM4;9[7|@/CA}b~OW!3?EV`:<>M7pddUBL5n|0/*Cn"
API_HOST_SUFFIXES = ("picacomic.com", "wikawika.xyz", "tipatipa.xyz")
SHUNT_IP = "172.67.80.1"
IMAGE_SERVER = "https://storage1.picacomic.com"

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INI = ROOT.parent / "pikapika" / "tmp" / "password.ini"


def install_shunt():
    original = socket.getaddrinfo

    def patched(host, port, *args, **kwargs):
        name = (host or "").lower()
        if any(name == s or name.endswith("." + s) for s in API_HOST_SUFFIXES):
            host = SHUNT_IP
        return original(host, port, *args, **kwargs)

    socket.getaddrinfo = patched


def read_credentials(path: Path):
    values = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";", "[")) or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip().lower()] = value.strip()
    account = values.get("account", "")
    password = values.get("password") or values.get("passowrd", "")
    if not account or not password:
        sys.exit(f"missing account/password in {path}")
    return account, password


class Pica:
    def __init__(self):
        self.token = ""
        self.ctx = ssl.create_default_context()

    def request(self, method, path, body=None):
        now = str(int(time.time()))
        raw = f"{path.lstrip('/')}{now}{NONCE}{method}{API_KEY}".lower()
        signature = hmac.new(SECRET.encode(), raw.encode(), hashlib.sha256).hexdigest()
        headers = {
            "api-key": API_KEY,
            "accept": "application/vnd.picacomic.com.v1+json",
            "app-channel": "2",
            "time": now,
            "nonce": NONCE,
            "signature": signature,
            "app-version": "2.2.1.2.3.3",
            "app-uuid": "defaultUuid",
            "app-platform": "android",
            "app-build-version": "44",
            "Content-Type": "application/json; charset=UTF-8",
            "User-Agent": "okhttp/3.8.1",
            "authorization": self.token,
            "image-quality": "original",
        }
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(SERVER + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, context=self.ctx, timeout=30) as resp:
                payload = json.loads(resp.read())
        except urllib.error.HTTPError as err:
            payload = json.loads(err.read() or b"{}")
        code = str(payload.get("code", 200))
        if code != "200":
            raise RuntimeError(f"{method} {path}: {payload.get('message', payload)}")
        return payload

    def login(self, account, password):
        payload = self.request("POST", "auth/sign-in", {"email": account, "password": password})
        self.token = payload["data"]["token"]

    def image(self, path):
        url = f"{IMAGE_SERVER}/static/{path.lstrip('/')}"
        req = urllib.request.Request(url, headers={"user-agent": "okhttp/3.8.1"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, context=self.ctx, timeout=60) as resp:
                    return resp.read()
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)


def safe_name(text):
    return re.sub(r'[\\/:*?"<>|\s]+', "_", text).strip("_")[:60] or "comic"


def pick_comic(pica, comic_id):
    if comic_id:
        return pica.request("GET", f"comics/{comic_id}")["data"]["comic"]
    comics = pica.request("GET", "comics/leaderboard?tt=H24&ct=VC")["data"]["comics"]
    for comic in comics:
        if int(comic.get("epsCount", 0)) >= 2 and int(comic.get("pagesCount", 0)) >= 20:
            return comic
    raise RuntimeError("no comic with at least two chapters on the leaderboard")


def chapter_orders(pica, comic_id):
    orders = []
    page = 1
    while True:
        eps = pica.request("GET", f"comics/{comic_id}/eps?page={page}")["data"]["eps"]
        orders += [(int(doc["order"]), doc.get("title", "")) for doc in eps["docs"]]
        if page >= int(eps.get("pages", 1)):
            break
        page += 1
    return sorted(orders)


def chapter_pages(pica, comic_id, order):
    medias = []
    page = 1
    while True:
        pages = pica.request("GET", f"comics/{comic_id}/order/{order}/pages?page={page}")["data"]["pages"]
        medias += [doc["media"] for doc in pages["docs"]]
        if page >= int(pages.get("pages", 1)):
            break
        page += 1
    return medias


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ini", type=Path, default=DEFAULT_INI)
    parser.add_argument("--comic-id", default="")
    parser.add_argument("--out", type=Path, default=ROOT / "tmp")
    args = parser.parse_args()

    install_shunt()
    account, password = read_credentials(args.ini)
    pica = Pica()
    pica.login(account, password)
    print("login ok")

    comic = pick_comic(pica, args.comic_id)
    comic_id = comic.get("_id") or comic.get("id")
    title = comic.get("title", comic_id)
    orders = chapter_orders(pica, comic_id)[:2]
    root = args.out / safe_name(f"{title}_{comic_id}")
    root.mkdir(parents=True, exist_ok=True)
    print(f"comic: {title} ({comic_id}), chapters: {[o for o, _ in orders]}")

    manifest = {"comicId": comic_id, "title": title, "chapters": []}
    for order, ep_title in orders:
        ep_dir = root / f"ep{order:03d}"
        ep_dir.mkdir(exist_ok=True)
        files = []
        for rank, media in enumerate(chapter_pages(pica, comic_id, order), start=1):
            ext = Path(media.get("originalName") or media["path"]).suffix.lower() or ".jpg"
            target = ep_dir / f"{rank:03d}{ext}"
            if not target.exists() or target.stat().st_size == 0:
                target.write_bytes(pica.image(media["path"]))
            files.append(target.name)
            print(f"  ep{order} {rank:03d} {target.stat().st_size // 1024}KB")
        manifest["chapters"].append({"order": order, "title": ep_title, "files": files})

    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved to {root}")


if __name__ == "__main__":
    main()
