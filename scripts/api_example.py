"""Import, preview, run and export one local image edit through Brush's HTTP API.

Start Brush with a local reference-edit model, then run:

    python scripts/api_example.py photo.png --out api-example-output

The first run may download the selected model. No request uses a remote worker.
"""
from __future__ import annotations

import argparse
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx


class ApiError(RuntimeError):
    pass


def _check(response: httpx.Response) -> Any:
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.text
        raise ApiError(f"{response.request.method} {response.request.url.path} "
                       f"-> {response.status_code}: {detail}")
    return response.json()


def wait_for_job(client: httpx.Client, job_id: int, *, limit: float = 1800.0) -> dict[str, Any]:
    """Block until the job settles. Each request long-polls for up to 30 s."""
    deadline = time.monotonic() + limit
    while True:
        answer = _check(client.get(f"/api/jobs/{job_id}/wait", params={"timeout": 30}))
        if answer["settled"] or time.monotonic() > deadline:
            return answer


def download(client: httpx.Client, asset_id: int, dest: Path) -> Path:
    response = client.get(f"/api/assets/{asset_id}/file")
    if response.status_code != 200:
        raise ApiError(f"download of asset {asset_id} failed: {response.status_code}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(response.content)
    return dest


def run(client: httpx.Client, image: Path, out: Path, *, tag: str | None = None,
        source_id: int | None = None, wait_limit: float = 1800.0) -> dict[str, Any]:
    tag = tag or uuid.uuid4().hex[:12]
    local = _check(client.get("/api/targets"))["local"]
    if local["unavailable_reason"]:
        raise ApiError(local["unavailable_reason"])
    models = [model for model in local["models"] if "edit" in model["operations"]]
    if not models:
        raise ApiError("Configure a supported local reference-edit model before running the example.")
    model = next((candidate for candidate in models if candidate["installed"]), models[0])
    if source_id is None:
        with image.open("rb") as fh:
            imported = _check(client.post("/api/assets/import",
                                          files={"file": (image.name, fh, "image/png")},
                                          data={"tags": "api-example"}))
        source_id = int(imported["id"])
    form = {
        "operation": "edit", "model": model["resource"], "target": "local", "allow_remote": False,
        "prompt": "Place the subject on a plain light grey studio backdrop",
        "inputs": {"images": [source_id]}, "seed": 1234,
    }
    preview = _check(client.post("/api/jobs", json={**form, "dry_run": True}))
    if not preview["submittable"]:
        raise ApiError(preview["plan"]["readiness"]["blockers"][0]["message"])
    submitted = _check(client.post("/api/jobs", json={
        **form, "request_id": f"api-example-{tag}-edit",
        "expected_plan_hash": preview["plan"]["hashes"]["execution_plan_hash"],
    }))
    edit = wait_for_job(client, submitted["job_id"], limit=wait_limit)
    if not edit["settled"]:
        raise ApiError(f"job {submitted['job_id']} did not settle within {wait_limit:.0f} s")
    if edit["job"]["status"] != "done":
        raise ApiError(f"edit {edit['job']['status']}: {edit['job']['error'].splitlines()[:1]}")
    if len(edit["assets"]) != 1:
        raise ApiError("the single edit did not save exactly one result")
    asset = edit["assets"][0]
    edited = download(client, asset["id"], out / asset["filename"])
    archive = client.post("/api/assets/export", json={"ids": [asset["id"]]})
    if archive.status_code != 200:
        _check(archive)
    zip_path = out / f"image-{asset['id']}.zip"
    zip_path.write_bytes(archive.content)
    return {"source": source_id, "edit_job": submitted["job_id"], "edited": edited,
            "archive": zip_path}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("image", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--token", default="", help="API_TOKEN, when the app sets one")
    parser.add_argument("--out", type=Path, default=Path("api-example-output"))
    args = parser.parse_args(argv)
    headers = {"X-API-Token": args.token} if args.token else {}
    with httpx.Client(base_url=args.url, headers=headers, timeout=120.0) as client:
        try:
            result = run(client, args.image, args.out)
        except (ApiError, httpx.HTTPError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
    print(f"saved {result['edited']} and {result['archive']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
