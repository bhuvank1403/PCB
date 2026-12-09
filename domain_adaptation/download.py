"""Fetch pinned archives and safely extract ZIPs without replacing existing files."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import zipfile


def request(url):
    if urlparse(url).scheme != "https":
        raise ValueError("expected HTTPS official source")
    return urlopen(Request(url, headers={"User-Agent": "PCB-research/1.0"}), timeout=15)


def assets(source):
    if "url" in source:
        return [source]
    if "mendeley" in source:
        endpoint = f'https://data.mendeley.com/public-api/datasets/{source["mendeley"]}/files?version={source["version"]}'
        with request(endpoint) as response:
            files = json.load(response)
        return [dict(archive=f["filename"], url=f["content_details"]["download_url"],
                     size=f["content_details"].get("size"))
                for f in files if f.get("filename", "").lower().endswith(".zip")]
    if "zenodo" in source:
        with request(f'https://zenodo.org/api/records/{source["zenodo"]}') as response:
            files = json.load(response)["files"]
        return [dict(archive=f["key"], url=f["links"]["self"], size=f["size"], checksum=f["checksum"])
                for f in files if f["key"].lower().endswith(".zip")]
    return []


def ensure_space(directory, required):
    free = shutil.disk_usage(directory).free
    if free < required + 512 * 1024 ** 2:
        raise OSError(f"Disk has {free} free bytes, need {required} plus a 512 MiB margin")


def verify(path, source):
    expected_size = source.get("size")
    if expected_size and path.stat().st_size != int(expected_size):
        raise ValueError(f"Unexpected size for {path}")
    if source.get("checksum"):
        algorithm, expected = source["checksum"].split(":")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, algorithm).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {path}")
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Not a ZIP archive: {path}")


def extract(path, target):
    with zipfile.ZipFile(path) as archive:
        seen = set()
        files = archive.infolist()
        for member in files:
            name = member.filename.replace("\\", "/")
            parts = PurePosixPath(name).parts
            if (not parts or name.startswith("/") or ".." in parts
                    or any(":" in p or p.rstrip(". ") != p for p in parts)
                    or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError(f"Unsafe ZIP path: {name}")
            casefolded = name.rstrip("/").casefold()
            if casefolded in seen:
                raise ValueError(f"Duplicate ZIP path: {name}")
            seen.add(casefolded)
        ensure_space(target.parent, sum(m.file_size for m in files))
        target.mkdir()
        for member in files:
            destination = target.joinpath(*PurePosixPath(member.filename.replace("\\", "/")).parts)
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, destination.open("xb") as stream:
                    shutil.copyfileobj(source, stream)


def fetch(asset, directory):
    name = asset["archive"]
    if Path(name).name != name or not name.lower().endswith(".zip"):
        raise ValueError(f"Unexpected archive name: {name}")
    archive = directory / name
    if not archive.exists():
        ensure_space(directory, int(asset.get("size") or 0))
        with request(asset["url"]) as response:
            content_size = int(response.headers.get("Content-Length") or asset.get("size") or 0)
            ensure_space(directory, content_size)
            staging = archive.with_suffix(".zip.part")
            with staging.open("xb") as stream:
                shutil.copyfileobj(response, stream)
        verify(staging, asset)
        # Windows rename refuses to overwrite an existing destination.
        staging.rename(archive)
    verify(archive, asset)
    target = directory / archive.stem
    if not target.exists():
        staging = directory / (archive.stem + ".extracting")
        extract(archive, staging)
        staging.rename(target)
    print(f"{archive} -> {target}")


def main():
    source_path = Path(__file__).with_name("sources.json")
    sources = json.loads(source_path.read_text(encoding="utf-8-sig"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=sources)
    parser.add_argument("--root", type=Path, default=Path("datasets_real_world"))
    args = parser.parse_args()
    failed = False
    for name in args.datasets:
        source = sources[name]
        directory = args.root / name
        directory.mkdir(parents=True, exist_ok=True)
        try:
            local = sorted(directory.glob("*.zip"))
            if local and "url" not in source:
                print(f"{name}: using manually supplied ZIP; verify against official release")
                items = [dict(archive=p.name) for p in local]
            else:
                items = assets(source)
            if not items:
                raise ValueError("no automated ZIP route for this release")
            for item in items:
                fetch(item, directory)
        except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile) as err:
            failed = True
            print(f"{name}: {err}\nOfficial release: {source['page']}\nDestination: {directory.resolve()}",
                  file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
