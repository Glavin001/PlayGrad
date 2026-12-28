"""Archive completed PlayGrad outputs to the owner's private W&B project.

No import, auth or network access in training processes. Restrict file collection
to the two local inventory implementations. Never walk the user's home directory.
"""

import argparse
import base64
import hashlib
import json
import os
import re
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

ENTITY = os.environ.get("PLAYGRAD_WANDB_ENTITY", "")
PROJECT = os.environ.get("PLAYGRAD_WANDB_PROJECT", "playgrad")
PATH = f"{ENTITY}/{PROJECT}"
SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,110}")
SENSITIVE = re.compile(
    rb"(?i)(?:-----BEGIN [\w ]*PRIVATE KEY|(?:wandb_api_key|modal_token_secret|aws_secret_access_key|authorization|access_token|password)[\s\"']*[:=]\s*[\"']?[^\s\"',}]{6,}|(?:api|secret)[_-]?key=[a-z0-9_-]{10,}|https?://[^\s/]+:[^\s/]+@|[?&]X-Amz-Signature=|/Users/[^/ ]+/)"
)


def check_access(api):
    if not ENTITY or not PROJECT:
        raise ValueError("Set PLAYGRAD_WANDB_ENTITY and a private project name")
    if api.viewer.username != ENTITY:
        raise ValueError("Wrong W&B login")
    data = api._service_api.execute_graphql(
        "query Privacy($entity:String!,$name:String!){project(entityName:$entity,name:$name){name access entity{name}}}",
        {"entity": ENTITY, "name": PROJECT},
    )
    if data.get("project") != {
        "name": PROJECT,
        "access": "PRIVATE",
        "entity": {"name": ENTITY},
    }:
        raise ValueError("Missing or non-private project")


def records(wanted=None, ledger=None, local=None, shard=None):
    if shard:
        left, right = map(int, shard.split("/"))
        if not 0 <= left < right:
            raise ValueError("Invalid upload partition")

    def include(key):
        return (not wanted or key in wanted) and (
            not shard
            or int.from_bytes(hashlib.sha256(key.encode()).digest(), "big") % right
            == left
        )

    if local:
        from scripts.wandb_local import record

        folder = Path(local)
        if (
            folder.is_absolute()
            or ".." in folder.parts
            or not folder.parts
            or folder.parts[0] not in ("runs", "reports")
            or folder.resolve() != Path.cwd() / folder
        ):
            raise ValueError("Expected a workspace-relative training output folder")
        yield record(folder)
        return
    from scripts.wandb_inventory import record

    if ledger is not None:
        item = record(Path("runs/modal-ledger") / ledger)
        if item:
            archived = Path("reports/modal") / ledger
            if (archived / "receipt.json").exists():
                if (archived / "receipt.json").read_bytes() != (
                    Path("runs/modal-ledger") / ledger / "receipt.json"
                ).read_bytes():
                    raise ValueError("Receipt conflict")
                item = record(archived)
            yield item
        return
    seen = set()

    def gpu():
        for folder in sorted(Path("reports/modal").iterdir()):
            if include(folder.name) and folder.is_dir():
                result = record(folder)
                if result:
                    yield result

    def cpu():
        from scripts.wandb_local import records as local_records

        return local_records()

    for inventory in (gpu, cpu):
        if wanted and set(wanted) <= seen:
            return
        for item in inventory():
            key = item["id"]
            if key in seen:
                raise ValueError(f"Duplicate training inventory ID {key}")
            seen.add(key)
            if include(key):
                yield item
    if wanted and set(wanted) - seen:
        raise ValueError(f"Missing run IDs: {sorted(set(wanted) - seen)}")


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def check_bytes(data, name):
    if SENSITIVE.search(data):
        raise ValueError(f"Potentially sensitive data in {name}")
    key = os.getenv("WANDB_API_KEY")
    if key and key.encode() in data:
        raise ValueError(f"Credential present in {name}")


def manifest(item, local=None):
    name = item["id"]
    if not SAFE_ID.fullmatch(name):
        raise ValueError("Invalid training ID")
    meta = {
        k: item[k] for k in ("id", "group", "job_type", "summary", "config", "history")
    }
    check_bytes(canonical(meta), name)
    files = {}
    for raw in sorted(set(item["files"])):
        path = Path(raw)
        if (
            path.is_absolute()
            or ".." in path.parts
            or path.resolve() != Path.cwd() / path
            or not (
                path.is_relative_to(local)
                if local
                else path.is_relative_to("reports")
                or path.is_relative_to(Path("runs/modal-ledger") / name)
            )
            or not path.is_file()
            or path.name in ("worker.log", "app.json", "call.json", "reservation.json")
            or path.suffix.lower()
            not in (
                ".json",
                ".jsonl",
                ".npz",
                ".npy",
                ".toml",
                ".csv",
                ".gz",
                ".safetensors",
                ".msgpack",
                ".bin",
                ".pkl",
                ".ckpt",
                ".yaml",
                ".yml",
            )
        ):
            raise ValueError(f"Rejected backup path {path}")
        data = path.read_bytes()
        check_bytes(data, str(path))
        archive_name = str(path).replace(
            f"runs/modal-ledger/{name}/", f"reports/modal/{name}/", 1
        )
        if archive_name in files:
            raise ValueError(f"Duplicate archive entry {archive_name}")
        files[archive_name] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }
    if not files:
        raise ValueError(f"Empty backup {name}")
    return {**meta, "format": "playgrad-training-v1", "files": files}


def signature(meta):
    return hashlib.sha256(canonical(meta)).hexdigest()


def add_zip(z, name, data):
    # Independent of local paths, access times and file mtimes.
    z.writestr(
        zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=1
    )


def pack(item, meta, dest):
    name = item["id"]
    with zipfile.ZipFile(dest, "x") as z:
        add_zip(z, "manifest.json", canonical(meta))
        for raw in sorted(set(item["files"])):
            entry = str(raw).replace(
                f"runs/modal-ledger/{name}/", f"reports/modal/{name}/", 1
            )
            data = Path(raw).read_bytes()
            if hashlib.sha256(data).hexdigest() != meta["files"][entry]["sha256"]:
                raise ValueError("Training output changed after inventory")
            add_zip(z, entry, data)


def verify_bundle(path, digest):
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("manifest.json"))
        if signature(meta) != digest or sorted(z.namelist()) != sorted(
            ["manifest.json", *meta["files"]]
        ):
            raise ValueError("Unexpected backup contents")
        for key, row in meta["files"].items():
            if hashlib.sha256(z.read(key)).hexdigest() != row["sha256"]:
                raise ValueError("Backup integrity failure")
    return len(meta["files"])


def inventory_row(meta):
    return {
        "id": meta["id"],
        "group": meta["group"],
        "job_type": meta["job_type"],
        "sha256": signature(meta),
        "files": len(meta["files"]),
        "history": len(meta["history"]),
        "bytes": sum(v["bytes"] for v in meta["files"].values()),
    }


def upload(wandb, item, meta, previous):
    name = meta["id"]
    digest = signature(meta)
    history = meta["history"]
    seen = 0
    if previous:
        if previous.config.get("playgrad_id") != name:
            raise ValueError(f"ID conflict {name}")
        if (
            previous.summary.get("backup_sha256") == digest
            and previous.state == "finished"
        ):
            return "unchanged"
        # Enrich a raw job after the independent evaluator has published results.
        # Never duplicate previous history or modify model inputs during restore.
        seen = int(previous.summary.get("backup_history_rows", 0))
        if previous.summary.get("backup_history_rows") is None:
            raise RuntimeError(
                f"Pending server summary for {name}. Verify before resuming."
            )
    with TemporaryDirectory() as work:
        path = Path(work) / "training.zip"
        pack(item, meta, path)
        verify_bundle(path, digest)
        settings = wandb.Settings(
            disable_git=True,
            disable_code=True,
            save_code=False,
            disable_job_creation=True,
            console="off",
            x_disable_stats=True,
            x_disable_meta=True,
            x_disable_machine_info=True,
            silent=True,
        )
        with wandb.init(
            entity=ENTITY,
            project=PROJECT,
            id=name,
            name=name,
            group=meta["group"],
            job_type=meta["job_type"],
            dir=work,
            mode="online",
            resume="must" if previous else "never",
            config={**meta["config"], "playgrad_id": name},
            settings=settings,
        ) as run:
            for row in history[seen:]:
                run.log(row)
            artifact = wandb.Artifact(
                "training-" + name,
                type="model",
                metadata={
                    "sha256": digest,
                    "files": len(meta["files"]),
                    "history": len(history),
                },
            )
            artifact.add_file(str(path), name="training.zip")
            published = run.log_artifact(artifact)
            published.wait()
            run.summary.update(
                {
                    **meta["summary"],
                    "backup_sha256": digest,
                    "backup_files": len(meta["files"]),
                    "backup_history_rows": len(history),
                    "backup_version": published.version,
                }
            )
    return "uploaded"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--sync", action="store_true")
    action.add_argument("--verify", action="store_true")
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--id", action="append")
    which.add_argument("--ledger")
    which.add_argument(
        "--shard", help="Zero-based i/n partition for bounded parallel backfills"
    )
    which.add_argument("--local-dir")
    ap.add_argument("--existing", action="store_true", help="Require the uploaded run by exact ID before enriching it")
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--restore", type=Path, help="Verify and retain one backup ZIP from W&B"
    )
    args = ap.parse_args()
    if args.existing and not (args.sync and args.id):
        ap.error("--existing requires --sync and at least one explicit --id")
    if args.restore and not (args.verify and args.id and len(args.id) == 1):
        ap.error("--restore requires --verify and one --id")
    for name in args.id or ([args.ledger] if args.ledger else []):
        if not SAFE_ID.fullmatch(name):
            ap.error("Invalid run ID")
    items = records(args.id, args.ledger, args.local_dir, args.shard)
    if args.ledger:
        items = list(items)
        if not items:
            print("No training output for this receipt")
            return
    online = args.sync or args.verify
    if online:
        os.environ["WANDB_API_KEY"] = sys.stdin.readline().strip()
        if not os.environ["WANDB_API_KEY"]:
            raise ValueError("No W&B credential available")
        import wandb

        api = wandb.Api(timeout=45)
        check_access(api)
        # W&B's project listing may lag a just-finished upload. A known
        # receipt must resolve by ID, never create a second training run.
        if args.existing or (args.verify and args.id):
            remote = {name: api.run(f"{PATH}/{name}") for name in args.id}
        else:
            remote = {r.id: r for r in api.runs(PATH, per_page=100)}
    rows = []
    for item in items:
        meta = manifest(item, args.local_dir)
        row = inventory_row(meta)
        name = meta["id"]
        if args.sync and (args.id or args.ledger or args.local_dir) and name in remote:
            import time

            for delay in (2, 4, 8, 16, 30):
                if remote[name].summary.get("backup_history_rows") is not None:
                    break
                time.sleep(delay)
                api.flush()
                remote[name] = api.run(f"{PATH}/{name}")
        if args.sync:
            row["result"] = upload(wandb, item, meta, remote.get(name))
        if args.verify:
            import time

            run = remote.get(name)
            for delay in (2, 4, 8, 16, 30):
                if (
                    run
                    and run.state == "finished"
                    and run.summary.get("backup_sha256") == row["sha256"]
                ):
                    break
                time.sleep(delay)
                api.flush()
                run = api.run(f"{PATH}/{name}")
            if (
                run.state != "finished"
                or run.summary.get("backup_sha256") != row["sha256"]
                or run.summary.get("backup_history_rows") != row["history"]
            ):
                raise ValueError(f"Incomplete run {name}")
            version = run.summary["backup_version"]
            artifact = api.artifact(f"{PATH}/training-{name}:{version}", type="model")
            if artifact.metadata.get("sha256") != row["sha256"] or set(
                artifact.manifest.entries
            ) != {"training.zip"}:
                raise ValueError(f"Incomplete artifact {name}")
            entry = artifact.manifest.entries["training.zip"]
            with TemporaryDirectory() as work:
                path = Path(work) / "training.zip"
                pack(item, meta, path)
                digest = base64.b64encode(
                    hashlib.md5(path.read_bytes(), usedforsecurity=False).digest()
                ).decode()
                if entry.digest != digest or path.stat().st_size != entry.size:
                    raise ValueError(f"Remote ZIP differs for {name}")
            row.update(
                version=version,
                archive_bytes=entry.size,
                artifact_digest=artifact.digest,
            )
            if row["history"] and run.lastHistoryStep != row["history"] - 1:
                raise ValueError(f"Incomplete remote history {name}")
            if args.restore:
                dest = args.restore
                dest.mkdir(parents=True, exist_ok=False)
                path = artifact.get_entry("training.zip").download(root=str(dest))
                verify_bundle(path, row["sha256"])
                print(f"Restored and verified {name}", flush=True)
        rows.append(row)
        print(
            name,
            row.get("result", row.get("version", "dry")),
            row["files"],
            row["history"],
            row["bytes"],
            flush=True,
        )
    if args.out:
        args.out.write_text(
            json.dumps(
                {"project": PATH, "verified": args.verify, "runs": rows}, indent=2
            )
            + "\n"
        )
    print(
        "TOTAL",
        len(rows),
        sum(r["files"] for r in rows),
        sum(r["bytes"] for r in rows),
        flush=True,
    )


if __name__ == "__main__":
    main()
