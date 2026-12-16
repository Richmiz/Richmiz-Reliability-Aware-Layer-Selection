"""Offline regression tests. Synthetic data only, no external services or model downloads."""
import csv
import hashlib
from types import SimpleNamespace
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from transformers import Dinov2Config, Dinov2Model

from src.layer_reliability import natural_shift as study
from src.layer_reliability import natural_train
from src.layer_reliability.natural_analysis import ARMS, RULES, bootstrap_metrics, select
from src.layer_reliability.natural_data import Cohorts, digest, make_manifest, _sha256
from src.layer_reliability.natural_store import Store, write_json


def fake_encoder(*args, **kwargs):
    return Dinov2Model(Dinov2Config(hidden_size=16, num_attention_heads=2, num_hidden_layers=12,
                                   image_size=28, patch_size=14))


def fake_processor(images, **kwargs):
    array = np.stack([np.asarray(im.resize((28, 28))) for im in images])
    return {"pixel_values": torch.tensor(array).permute(0, 3, 1, 2).float() / 255}


class TestStudy(unittest.TestCase):
    def test_drive_resume_from_verified_archive(self):
        # Fake transport only. Exercise real ZIP, manifest, receipt and restore logic.
        class Files:
            def __init__(self):
                self.files_by_id = {}

            def files(self):
                return self

            def list(self, **kwargs):
                files = [{"id": k, "name": name, "md5Checksum": hashlib.md5(raw).hexdigest()}
                         for k, (name, raw) in self.files_by_id.items()]
                return SimpleNamespace(execute=lambda: {"files": files})

            def get_media(self, fileId):
                return SimpleNamespace(execute=lambda **kw: self.files_by_id[fileId][1])

        class Download:
            def __init__(self, target, request):
                self.target = target
                self.request = request

            def next_chunk(self, **kwargs):
                self.target.write(self.request.execute())
                return None, True

        def upload(service, folder, path, mime):
            raw = path.read_bytes()
            service.files_by_id[path.name] = (path.name, raw)
            return {"name": path.name, "drive_file_id": path.name, "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest()}

        with tempfile.TemporaryDirectory() as tmp, patch(
                "src.layer_reliability.drive_checkpoints._upload_verified", side_effect=upload), patch(
                "googleapiclient.http.MediaIoBaseDownload", Download):
            service = Files()
            identity = {"run_id": "demo", "protocol_sha256": "example"}
            store = Store(Path(tmp) / "first", identity, service, "folder")
            natural_train.verify_recovery(store, {"synthetic": True})
            path = store.stage()
            write_json(path / "history.json", [{"epoch": 1}])
            store.save("fit", 1, path, {"history.json"})
            fresh = Store(Path(tmp) / "second", identity, service, "folder")
            restored = fresh.restore("fit", 1, {"history.json"})
            self.assertEqual(_sha256(path / "history.json"), _sha256(restored / "history.json"))
            key = fresh.index["fit", 1][0]["archive"]["drive_file_id"]
            service.files_by_id[key] = (key, b"corrupt")
            again = Store(Path(tmp) / "third", identity, service, "folder")
            with self.assertRaisesRegex(ValueError, "checksum"):
                again.restore("fit", 1, {"history.json"})

    def test_xlsx_import(self):
        import openpyxl
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            book = openpyxl.Workbook()
            book.active.append(["image", "id", "diagnosis"])
            for i, diagnosis in enumerate(("Normal", "Benign", "Malignant")):
                book.active.append([f"{i}.png", i, diagnosis])
                if i:
                    Image.new("RGB", (32, 32), color=(i * 70, 50, 90)).save(root / f"{i}.png")
            book.save(root / "labels.xlsx")
            cols = {"path": "image", "patient_id": "id", "lesion_id": "id", "label": "diagnosis"}
            make_manifest(root, root / "labels.xlsx", root / "manifest.csv", external=True,
                          columns=cols, sheet="Sheet", prefix="EXT-")
            rows = list(csv.DictReader((root / "manifest.csv").read_text().splitlines()))
            self.assertEqual([row["label"] for row in rows], ["0", "1"])
            self.assertEqual([row["patient_id"] for row in rows], ["EXT-1", "EXT-2"])
            self.assertTrue(all(row["split"] == "external" for row in rows))

    def test_decisions(self):
        bank = {arm: {"params": {"trainable_total": 20}, "scores": dict.fromkeys(RULES, 0.5)}
                for arm in ARMS}
        bank["late"]["scores"]["mean_auroc"] = 0.9
        bank["middle"]["scores"]["worst_cal_nll"] = 0.1
        bank["full"]["scores"]["worst_cal_nll"] = 0.01
        result = select(bank)
        self.assertEqual(result["mean_auroc"], "late")
        self.assertEqual(result["worst_cal_nll"], "middle")
        self.assertEqual(result["worst_raw_nll"], "early")
        bank["middle"]["params"]["trainable_total"] += 1
        with self.assertRaises(ValueError):
            select(bank)

    def test_bootstrap_tied_logits(self):
        weights = np.array([[1., 1., 1.], [2., 0., 1.], [0., 1., 0.]])
        result = bootstrap_metrics(np.array([0, 0, 1]), np.array([0., 1., 1.]), weights)
        np.testing.assert_allclose(result[:, 1], [0.75, 1.0, np.nan])

    def test_intake_blocks_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            info = self.make_site(root, "A", False)
            manifest = root / "A" / "manifest.csv"
            rows = list(csv.DictReader(manifest.read_text().splitlines()))
            rows[1]["patient_id"] = rows[0]["patient_id"]
            rows[1]["split"] = "train" if rows[0]["split"] != "train" else "calibration"
            with manifest.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            info["manifest_sha256"] = _sha256(manifest)
            with self.assertRaisesRegex(ValueError, "Patient crosses"):
                Cohorts(root).add("A", info)

    def make_site(self, root, name, external):
        site = root / name
        site.mkdir()
        rng = np.random.default_rng(ord(name))
        with (site / "table.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["path", "patient_id", "lesion_id", "label"])
            for n in range(12):
                pixels = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(site / f"{n}.png")
                # Two views of a single lesion, plus another lesion in the same patient.
                patient = n if not external or n < 10 else 0
                lesion = n if n != 10 or not external else 0
                writer.writerow([f"{n}.png", name + str(patient), lesion, n % 2])
        sha = make_manifest(site, site / "table.csv", site / "manifest.csv", external=external)
        return {"manifest_sha256": sha, "qualified": True, "release": name,
                "patient_mapping": "synthetic", "storage_terms": "synthetic",
                "diagnosis_reference": "synthetic"}

    @patch.object(study, "get_processor", return_value=fake_processor)
    @patch.object(natural_train.AutoModel, "from_pretrained", side_effect=fake_encoder)
    @patch("torch.cuda.is_available", return_value=False)
    def test_end_to_end(self, gpu, encoder, processor):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            confirmation = root / "confirmation.json"
            write_json(confirmation, {"synthetic": True})
            plan = {"sources": {n: self.make_site(root, n, False) for n in ("A", "B")},
                    "external": {"C": self.make_site(root, "C", True)}, "run_id": "demo",
                    "primary_external": "C", "min_nll_gain": 0.01, "max_auroc_drop": 0.02,
                    "confirmation_sha256": _sha256(confirmation)}
            write_json(root / "plan.json", plan)
            config = Path("configs/natural_shift.toml").read_text()
            (root / "test.toml").write_text(config.replace("epochs = 8", "epochs = 2")
                                             .replace("resamples = 2000", "resamples = 50"))
            options = ["--data", str(root), "--output", str(root / "runs"),
                       "--config", str(root / "test.toml"), "--plan", str(root / "plan.json"),
                       "--confirmation", str(confirmation)]
            output = root / "runs" / "demo"
            with patch.object(Cohorts, "add", autospec=True, side_effect=Cohorts.add) as read:
                study.main(["audit", *options])
                with self.assertRaises(RuntimeError):
                    study.main(["evaluate", *options])
                save = Store.save

                def interrupt(store, slot, epoch, staging, required):
                    if slot == "early-11" and epoch == 2:
                        raise OSError("simulated failed save")
                    return save(store, slot, epoch, staging, required)

                with patch.object(Store, "save", interrupt), self.assertRaises(OSError):
                    study.main(["train", *options])
                self.assertTrue((output / "early-11/0001/receipt.json").exists())
                self.assertFalse((output / "middle-11").exists())
                study.main(["train", *options])
                lock = json.loads((output / "selection/0001/selection.json").read_bytes())
                self.assertEqual(len(lock["boundaries"]), 30)
                self.assertEqual(len(lock["selection_agreement"]), 15)
                with self.assertRaises(ValueError):
                    study.main(["evaluate", *options, "--selection-sha256", "0" * 64])
                self.assertFalse(any(call.args[1] == "C" for call in read.call_args_list))
            evaluate = ["evaluate", *options, "--selection-sha256", digest(lock)]
            study.main(evaluate)
            calls = encoder.call_count
            study.main(evaluate)
            self.assertEqual(encoder.call_count, calls)
            report = output / "external/0001/external.json"
            result = json.loads(report.read_bytes())["C"]
            self.assertEqual((result["patients"], result["lesions"]), (10, 11))
            self.assertEqual(len(result["selected_means"]), 10)
            self.assertEqual(len(result["primary_minus_comparator"]), 9)
            report.write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "Damaged"):
                study.main(evaluate)
            plan["min_nll_gain"] = 0.04
            write_json(root / "plan.json", plan)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                study.main(["train", *options])
