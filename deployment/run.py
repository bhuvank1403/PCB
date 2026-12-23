"""Verify the deployment assets or launch the loopback dashboard."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import signal
import platform
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pcb_camera import CameraConfig
from pcb_dashboard import create_server
from pcb_inspection import compute_sha256
from pcb_quality import QualityGateConfig
from pcb_roi import ROISpec
from pcb_storage import InspectionStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--verify", action="store_true")
    operation.add_argument("--checkpoint", action="store_true")
    args = parser.parse_args()
    try:
        settings = json.loads(args.config.read_text(encoding="utf-8"))
        base = args.config.resolve().parent
        if args.checkpoint:
            database = base / settings["database"]
            if not database.is_file():
                raise FileNotFoundError(database)
            store = InspectionStore(database, max_bytes=settings["storage_max_bytes"])
            busy, _, _ = store.checkpoint()
            print(json.dumps(store.storage_status()))
            if busy:
                parser.exit(1, "Checkpoint is busy. Stop the dashboard and retry.\n")
            return
        model = base / settings["model"]
        digest = compute_sha256(model)
        if digest != settings["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {model}")
        quality = replace(
            QualityGateConfig.from_json(base / settings["quality_config"]),
            mode=settings["quality_mode"],
        )
        camera = CameraConfig(**settings["camera"]) if settings.get("camera") is not None else None
        if args.verify:
            import tempfile
            from pcb_storage import ArchiveWriter
            ROISpec.from_dict(settings["roi"])
            with tempfile.TemporaryDirectory() as tmp:
                check = InspectionStore(Path(tmp)/"verify.sqlite", max_bytes=settings["storage_max_bytes"],
                                        retention=settings.get("retention", "both"),
                                        compression=settings.get("png_compression"))
                ArchiveWriter(check, settings.get("archive_depth", 0)).close()
            from pcb_inference_engine import PCBInferenceEngine
            engine = PCBInferenceEngine(model, profile=settings.get("profile"), threads=settings["threads"])
            print(f"{platform.platform()} | {engine.size} pixels | SHA-256 {digest}")
            return
        with create_server(
            port=settings["port"], model_path=model, profile=settings.get("profile"), threads=settings["threads"],
            db_path=base / settings["database"], quality_config=quality,
            replay_dir=base / settings["replay_dir"], storage_max_bytes=settings["storage_max_bytes"],
            retention=settings.get("retention", "both"), compression=settings.get("png_compression"),
            archive_depth=settings.get("archive_depth", 0),
            roi_spec=ROISpec.from_dict(settings["roi"]), camera_config=camera,
        ) as server:
            print(f"Dashboard listening on http://127.0.0.1:{server.server_port}", flush=True)
            signal.signal(signal.SIGTERM, signal.default_int_handler)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Deployment startup failed: {exc}\n")


if __name__ == "__main__":
    main()
