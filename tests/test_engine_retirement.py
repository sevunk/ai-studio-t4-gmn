"""Regresi pensiun Chroma & Flux-Fusion: registry, katalog, unduhan, galeri historis."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import bootstrap
from config.catalog import ENGINE_CATALOG, MOSS_SMALL_VAE, SHARED_FILE_KEYS, get_other_engine_exclusive_files
from core.downloader import UniversalDownloader
from engines import ENGINE_CLASSES, MAIN_ENGINE_IDS, resolve_engine_id
from ui import results_feed as feed

RETIRED_FILES = {
    "Chroma1-HD-Q5_K_M.gguf",
    "Chroma1-Flash_r12-fp32.safetensors",
    "FluxFusionV2-Q4_K_M.gguf",
    "t5xxl_fp8_e4m3fn_scaled.safetensors",
    "clip_l.safetensors",
}
RETAINED = ["anima", "moss", "qwen21", "krea2", "z_image", "wan21"]


class RetirementTests(unittest.TestCase):
    def test_registry_and_catalog_consistent(self):
        self.assertEqual(MAIN_ENGINE_IDS, RETAINED)
        self.assertEqual(list(ENGINE_CATALOG), RETAINED)
        self.assertEqual(list(ENGINE_CLASSES), RETAINED + ["upscaler"])
        for eng_id in RETAINED:
            self.assertEqual(ENGINE_CLASSES[eng_id].engine_id, eng_id)
            self.assertEqual(ENGINE_CATALOG[eng_id]["engine_id"], eng_id)
        numbering = [str(ENGINE_CATALOG[e]["display_name"]).split(".")[0] for e in RETAINED]
        self.assertEqual(numbering, ["1", "2", "3", "4", "5", "6"])

    def test_retired_ids_never_resolve(self):
        for value in ("chroma", "flux_fusion", "Chroma1-HD 8.9B", "Flux-Fusion V2 12B",
                      "5. Chroma1-HD 8.9B (GGUF Q5_K_M + Flash 8-Step LoRA & Real CFG)",
                      "7. Flux-Fusion V2 12B (Anibaaal 4-Step Schnell/Dev/Hyper Merge GGUF Q4_K_M)",
                      "totally-unknown-engine"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_engine_id(value)
        for eng_id in RETAINED + ["upscaler"]:
            self.assertEqual(resolve_engine_id(eng_id), eng_id)

    def test_retired_files_not_catalog_dependencies(self):
        declared = {spec.filename for meta in ENGINE_CATALOG.values() for spec in meta["files"]}
        self.assertTrue(RETIRED_FILES.isdisjoint(declared))
        self.assertEqual(SHARED_FILE_KEYS, {"vae/qwen_image_vae.safetensors"})
        for meta in ENGINE_CATALOG.values():
            for spec in meta["files"]:
                self.assertTrue(set(spec.shared_with) <= set(RETAINED))

    def test_z_image_vae_preserved(self):
        z = ENGINE_CATALOG["z_image"]
        self.assertEqual(z["defaults"]["vae"], "ae.safetensors")
        vae = next(s for s in z["files"] if s.role == "vae")
        self.assertEqual(vae.filename, "ae.safetensors")
        self.assertEqual(
            vae.url,
            "https://huggingface.co/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/vae/ae.safetensors",
        )
        self.assertEqual(vae.min_bytes, 300_000_000)
        moss_files = {s.filename for s in ENGINE_CATALOG["moss"]["files"]}
        self.assertIn("flux2-vae.safetensors", moss_files)
        self.assertEqual(MOSS_SMALL_VAE.filename, "flux2-vae_small.safetensors")

    def test_no_retired_bundle_downloads(self):
        with tempfile.TemporaryDirectory() as td:
            dl = UniversalDownloader(Path(td))
            dl.download_spec = Mock(side_effect=lambda spec: spec.resolve_local_path(Path(td)))
            for eng_id in RETAINED:
                for te_vae_only in (False, True):
                    dl.download_spec.reset_mock()
                    dl.download_engine(eng_id, te_vae_only=te_vae_only)
                    names = [c.args[0].filename for c in dl.download_spec.call_args_list]
                    self.assertTrue(RETIRED_FILES.isdisjoint(names), (eng_id, te_vae_only, names))
                    if te_vae_only:
                        roles = [c.args[0].role for c in dl.download_spec.call_args_list]
                        self.assertTrue(set(roles) <= {"text_encoder", "vae", "clip_vision"})
            with self.assertRaises(KeyError):
                dl.download_engine("chroma")
            with self.assertRaises(KeyError):
                dl.download_engine("flux_fusion")

    def test_bootstrap_skips_retired_ids(self):
        with patch("core.downloader.UniversalDownloader") as cls:
            instance = cls.return_value
            bootstrap.download_selected_bundles(
                ["chroma", "flux_fusion"], install_upscalers=False)
            instance.download_engine.assert_not_called()
            instance.download_spec.assert_not_called()

    def test_cleanup_never_targets_retired_user_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            retired = root / "diffusion_models" / "Chroma1-HD-Q5_K_M.gguf"
            retired.parent.mkdir(parents=True)
            retired.write_bytes(b"x" * 1000)
            custom = root / "loras" / "my-custom-lora.safetensors"
            custom.parent.mkdir(parents=True)
            custom.write_bytes(b"x" * 1000)
            removable = get_other_engine_exclusive_files("anima", root)
            self.assertNotIn(retired, removable)
            self.assertNotIn(custom, removable)
            self.assertTrue(retired.is_file() and custom.is_file())

    def test_historical_gallery_labels(self):
        self.assertEqual(set(feed.ACTIVE_ENGINES), set(RETAINED) | {"upscaler"})
        self.assertEqual(set(feed.HISTORICAL_ENGINES), {"chroma", "flux_fusion"})
        self.assertTrue(set(feed.HISTORICAL_ENGINES).isdisjoint(feed.ACTIVE_ENGINES))
        for eng_id, label in feed.HISTORICAL_ENGINES.items():
            item = feed.Item(Path("old.png"), None,
                             {"engine_id": eng_id, "prompt": "legacy", "seed": 7})
            self.assertTrue(item.retired)
            self.assertEqual(item.name, label)
            shown, total = feed.page([item], "All", eng_id, "Newest first", 24)
            self.assertEqual((shown, total), ([item], 1))
            self.assertIn(label, feed.card(item))
            self.assertIn(label, feed.detail(item))
            self.assertIn("Download", feed.detail(item))
            self.assertIn("Delete", feed.detail(item))


if __name__ == "__main__":
    unittest.main()
