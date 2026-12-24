import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

path = Path(__file__).resolve().parents[2] / "src/apps/server/shelf_server.py"
spec = importlib.util.spec_from_file_location("shelf_server", path)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


class DeepSeek41ServerTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.model_dir = Path(self._tmp.name)
        (self.model_dir / "config.json").write_text(
            json.dumps({"model_type": "deepseek_v41", "text_config": {"vocab_size": 129280}}),
            encoding="utf-8",
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_multi_gpu_parse_and_argv(self):
        opts = server.parse_args([
            "--model-dir", str(self.model_dir),
            "--device", "0,1",
            "--cpu-threads", "32",
            "--gpu-experts", "1200,1800",
            "--engram-token-map", "/tmp/map.bin",
            "--expert-profile", "/tmp/prof.json",
            "--expert-keep-map", "/tmp/keep320.json",
            "--gpu-protect-ratio", "0.5",
            "--dspark-drafts", "4",
            "--dspark-conf-threshold", "0.3",
            "--prefix-cache", "1",
            "--prefix-cache-max-entries", "16",
            "--embed-on-host", "0",
            "--stream-prefill", "0",
            "--kv-cache-dtype", "bf16",
            "--no-hip-graph",
        ])
        self.assertEqual(opts.device, "0,1")
        self.assertEqual(opts.prefill_chunk, 1024)
        opts.compute = "/bin/shelf-compute"
        argv = server.build_compute_argv(opts)
        self.assertEqual(argv[:4], ["/bin/shelf-compute", "deepseek41", "serve", "--model-dir"])
        self.assertIn("--device", argv)
        self.assertEqual(argv[argv.index("--device") + 1], "0,1")
        self.assertIn("--cpu-threads", argv)
        self.assertEqual(argv[argv.index("--cpu-threads") + 1], "32")
        self.assertIn("--gpu-experts", argv)
        self.assertEqual(argv[argv.index("--gpu-experts") + 1], "1200,1800")
        self.assertIn("--engram-token-map", argv)
        self.assertIn("--expert-profile", argv)
        self.assertIn("--expert-keep-map", argv)
        self.assertEqual(argv[argv.index("--expert-keep-map") + 1], "/tmp/keep320.json")
        self.assertIn("--gpu-protect-ratio", argv)
        self.assertEqual(argv[argv.index("--gpu-protect-ratio") + 1], "0.5")
        self.assertIn("--dspark-drafts", argv)
        self.assertEqual(argv[argv.index("--dspark-drafts") + 1], "4")
        self.assertIn("--dspark-conf-threshold", argv)
        self.assertIn("--prefix-cache", argv)
        self.assertEqual(argv[argv.index("--prefix-cache") + 1], "1")
        self.assertIn("--prefix-cache-checkpoints", argv)
        self.assertEqual(argv[argv.index("--prefix-cache-checkpoints") + 1], "16")
        self.assertIn("--embed-on-host", argv)
        self.assertEqual(argv[argv.index("--embed-on-host") + 1], "0")
        self.assertIn("--stream-prefill", argv)
        self.assertEqual(argv[argv.index("--stream-prefill") + 1], "0")
        self.assertIn("--kv-cache-dtype", argv)
        self.assertEqual(argv[argv.index("--kv-cache-dtype") + 1], "bf16")
        self.assertIn("--no-hip-graph", argv)

    def test_three_gpu_and_dspark_gpu_experts_argv(self):
        opts = server.parse_args([
            "--model-dir", str(self.model_dir),
            "--device", "0,1,2",
            "--cpu-threads", "32",
            "--prefill-chunk", "2048",
            "--gpu-experts", "1275,1791,1407",
            "--dspark-gpu-experts", "128",
        ])
        self.assertEqual(opts.device, "0,1,2")
        self.assertEqual(opts.prefill_chunk, 2048)
        self.assertEqual(opts.tensor_parallel, 1)
        self.assertEqual(opts.data_parallel, 1)
        opts.compute = "/bin/shelf-compute"
        argv = server.build_compute_argv(opts)
        self.assertEqual(argv[:4], ["/bin/shelf-compute", "deepseek41", "serve", "--model-dir"])
        self.assertEqual(argv[argv.index("--device") + 1], "0,1,2")
        self.assertEqual(argv[argv.index("--max-prefill-tokens") + 1], "2048")
        self.assertEqual(argv[argv.index("--gpu-experts") + 1], "1275,1791,1407")
        self.assertEqual(argv[argv.index("--dspark-gpu-experts") + 1], "128")

    def test_no_ngram_and_default_argv(self):
        opts = server.parse_args([
            "--model-dir", str(self.model_dir),
            "--no-ngram",
            "--prefix-cache", "0",
        ])
        opts.compute = "/bin/shelf-compute"
        argv = server.build_compute_argv(opts)
        self.assertIn("--no-ngram", argv)
        self.assertIn("--prefix-cache", argv)
        self.assertEqual(argv[argv.index("--prefix-cache") + 1], "0")
        self.assertNotIn("--embed-on-host", argv)
        self.assertNotIn("--stream-prefill", argv)
        self.assertNotIn("--expert-keep-map", argv)
        self.assertNotIn("--gpu-protect-ratio", argv)

    def test_rejects_explicit_parallel_flags(self):
        for flag in ("--tensor-parallel", "--data-parallel"):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                server.parse_args(["--model-dir", str(self.model_dir), "--device", "0,1", flag, "2"])

    def test_expert_vram_margin_validation(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            server.parse_args(["--model-dir", str(self.model_dir), "--expert-vram-margin-mib", "-1"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            server.parse_args([
                "--model-dir", str(self.model_dir),
                "--gpu-experts", "100,100",
                "--expert-vram-margin-mib", "256",
            ])

    def test_auto_max_seq_len(self):
        cfg = {"model_type": "deepseek_v41"}
        val, is_auto = server.resolve_default_max_seq_len_target(cfg, "auto", is_deepseek41=True)
        self.assertEqual(val, 131072)
        self.assertTrue(is_auto)

    def test_default_kv_cache_dtype_v41(self):
        opts = server.parse_args(["--model-dir", str(self.model_dir)])
        opts.kv_cache_dtype = "v41" if opts.kv_cache_dtype == "auto" else opts.kv_cache_dtype
        opts.compute = "/bin/shelf-compute"
        argv = server.build_compute_argv(opts)
        self.assertIn("--kv-cache-dtype", argv)
        self.assertEqual(argv[argv.index("--kv-cache-dtype") + 1], "v41")

    def test_priority8_10_flags_forwarded(self):
        opts = server.parse_args([
            "--model-dir", str(self.model_dir),
            "--gpu-argmax", "1",
            "--dspark-head-trim", "1",
            "--dspark-adaptive", "1",
            "--dspark-expert-profile", "/tmp/ds_prof.json",
            "--engram-scale-cache", "ram",
        ])
        opts.compute = "/bin/shelf-compute"
        argv = server.build_compute_argv(opts)
        self.assertEqual(argv[argv.index("--gpu-argmax") + 1], "1")
        self.assertEqual(argv[argv.index("--dspark-head-trim") + 1], "1")
        self.assertEqual(argv[argv.index("--dspark-adaptive") + 1], "1")
        self.assertEqual(argv[argv.index("--dspark-expert-profile") + 1], "/tmp/ds_prof.json")
        self.assertEqual(argv[argv.index("--engram-scale-cache") + 1], "ram")

    def test_priority11_12_flags_forwarded(self):
        opts = server.parse_args([
            "--model-dir", str(self.model_dir),
            "--gpu-moe-small-mode", "2",
            "--gpu-moe-decode", "5",
            "--gpu-moe-verify", "4",
            "--prefix-cache-mode", "1",
            "--sparse-opt", "1",
            "--sampling-opt", "1",
            "--index-small-opt", "1",
            "--index-prefill-wmma", "1",
            "--host-expert-advise", "willneed",
            "--host-expert-willneed-mib", "2048",
            "--attn-kv-share", "1",
            "--expert-cache-policy", "auto",
            "--spec-policy", "auto",
            "--expert-vram-margin-mib", "256",
            "--hip-graph-ext", "1",
            "--cpu-moe-pin", "l3",
            "--cpu-moe-thp", "1",
            "--verify-async-d2h", "1",
            "--peer-sync-mode", "3",
        ])
        opts.compute = "/bin/shelf-compute"
        argv = server.build_compute_argv(opts)
        self.assertEqual(argv[argv.index("--gpu-moe-small-mode") + 1], "2")
        self.assertEqual(argv[argv.index("--gpu-moe-decode") + 1], "5")
        self.assertEqual(argv[argv.index("--gpu-moe-verify") + 1], "4")
        self.assertEqual(argv[argv.index("--prefix-cache-mode") + 1], "1")
        self.assertEqual(argv[argv.index("--sparse-opt") + 1], "1")
        self.assertEqual(argv[argv.index("--sampling-opt") + 1], "1")
        self.assertEqual(argv[argv.index("--index-small-opt") + 1], "1")
        self.assertEqual(argv[argv.index("--index-prefill-wmma") + 1], "1")
        self.assertEqual(argv[argv.index("--host-expert-advise") + 1], "willneed")
        self.assertEqual(argv[argv.index("--host-expert-willneed-mib") + 1], "2048")
        self.assertEqual(argv[argv.index("--attn-kv-share") + 1], "1")
        self.assertEqual(argv[argv.index("--expert-cache-policy") + 1], "auto")
        self.assertEqual(argv[argv.index("--spec-policy") + 1], "auto")
        self.assertEqual(argv[argv.index("--expert-vram-margin-mib") + 1], "256")
        self.assertEqual(argv[argv.index("--hip-graph-ext") + 1], "1")
        self.assertEqual(argv[argv.index("--cpu-moe-pin") + 1], "l3")
        self.assertEqual(argv[argv.index("--cpu-moe-thp") + 1], "1")
        self.assertEqual(argv[argv.index("--verify-async-d2h") + 1], "1")
        self.assertEqual(argv[argv.index("--peer-sync-mode") + 1], "3")

    def test_priority11_12_flags_rejected_for_other_models(self):
        import asyncio
        with tempfile.TemporaryDirectory() as other_dir:
            (Path(other_dir) / "config.json").write_text(
                json.dumps({"model_type": "qwen3"}),
                encoding="utf-8",
            )
            for args in (
                ["--gpu-moe-small-mode", "1"],
                ["--gpu-moe-decode", "5"],
                ["--gpu-moe-verify", "4"],
                ["--prefix-cache-mode", "1"],
                ["--sparse-opt", "1"],
                ["--sampling-opt", "1"],
                ["--index-small-opt", "1"],
                ["--index-prefill-wmma", "1"],
                ["--host-expert-advise", "seq"],
                ["--host-expert-willneed-mib", "1024"],
                ["--attn-kv-share", "1"],
                ["--expert-cache-policy", "phase"],
                ["--spec-policy", "auto"],
                ["--policy-coordination", "1"],
                ["--preset", "balanced"],
                ["--expert-vram-margin-mib", "256"],
                ["--hip-graph-ext", "1"],
                ["--cpu-moe-pin", "l3"],
                ["--cpu-moe-thp", "1"],
                ["--verify-async-d2h", "1"],
                ["--peer-sync-mode", "1"],
            ):
                with self.subTest(args=args), self.assertRaises(SystemExit) as ctx:
                    opts = server.parse_args(["--model-dir", other_dir] + args)
                    asyncio.run(server._serve(opts))
                self.assertIn("DeepSeek-V4.1", str(ctx.exception))

    def test_priority8_10_flags_rejected_for_other_models(self):
        import asyncio
        with tempfile.TemporaryDirectory() as other_dir:
            (Path(other_dir) / "config.json").write_text(
                json.dumps({"model_type": "qwen3"}),
                encoding="utf-8",
            )
            for args in (
                ["--gpu-argmax", "1"],
                ["--dspark-head-trim", "1"],
                ["--dspark-adaptive", "1"],
                ["--dspark-expert-profile", "/tmp/ds_prof.json"],
                ["--engram-scale-cache", "ram"],
            ):
                with self.subTest(args=args), self.assertRaises(SystemExit) as ctx:
                    opts = server.parse_args(["--model-dir", other_dir] + args)
                    asyncio.run(server._serve(opts))
                self.assertIn("DeepSeek-V4.1", str(ctx.exception))

    def test_p32_preset_balanced_and_overrides(self):
        opts2 = server.parse_args(["--model-dir", str(self.model_dir), "--device", "0,1", "--preset", "balanced"])
        info2 = server.apply_deepseek41_preset(opts2, ["0", "1"], opts2._explicit_flags)
        self.assertEqual(info2["preset_resolved"], "balanced")
        opts2.compute = "/bin/shelf-compute"
        argv2 = server.build_compute_argv(opts2)
        self.assertNotIn("--preset", argv2)
        self.assertNotIn("--dry-run", argv2)
        self.assertEqual(argv2[argv2.index("--expert-cache-policy") + 1], "cost")
        self.assertEqual(argv2[argv2.index("--expert-vram-margin-mib") + 1], "256")
        self.assertEqual(argv2[argv2.index("--hip-graph-ext") + 1], "1")
        self.assertEqual(argv2[argv2.index("--spec-policy") + 1], "fixed")
        self.assertIn("--no-ngram", argv2)

        opts3 = server.parse_args([
            "--model-dir", str(self.model_dir),
            "--device=0,1,2",
            "--preset=balanced",
            "--cpu-threads=24",
            "--no-hip-graph",
            "--gpu-experts", "100,100,100",
        ])
        info3 = server.apply_deepseek41_preset(opts3, ["0", "1", "2"], opts3._explicit_flags)
        self.assertEqual(opts3.cpu_threads, 24)
        self.assertEqual(opts3.hip_graph_ext, 0)
        self.assertIsNone(opts3.expert_vram_margin_mib)
        self.assertIn("--expert-vram-margin-mib", info3["overrides"])
        self.assertEqual(opts3.expert_cache_policy, "auto")
        self.assertEqual(opts3.spec_policy, "auto")

        lc2 = server.parse_args(["--model-dir", str(self.model_dir), "--device", "0,1", "--preset", "long-context"])
        server.apply_deepseek41_preset(lc2, ["0", "1"], lc2._explicit_flags)
        self.assertEqual(lc2.max_seq_len, 262144)
        lc3 = server.parse_args(["--model-dir", str(self.model_dir), "--device", "0,1,2", "--preset", "long-context"])
        server.apply_deepseek41_preset(lc3, ["0", "1", "2"], lc3._explicit_flags)
        self.assertEqual(lc3.max_seq_len, 524288)

    def test_p32_preset_auto_detection_and_rejections(self):
        import os
        old = os.environ.get("SHELF_TEST_HIP_DEVICES_JSON")
        try:
            os.environ["SHELF_TEST_HIP_DEVICES_JSON"] = json.dumps([
                {"id": 0, "name": "Radeon AI PRO R9700", "vram_gib": 31.86},
                {"id": 1, "name": "Radeon AI PRO R9700", "vram_gib": 31.86},
                {"id": 2, "name": "Radeon AI PRO R9700", "vram_gib": 31.86},
            ])
            o = server.parse_args(["--model-dir", str(self.model_dir), "--preset", "auto"])
            info = server.apply_deepseek41_preset(o, ["0"], o._explicit_flags)
            self.assertEqual(info["devices"], ["0", "1", "2"])
            self.assertEqual(info["preset_resolved"], "balanced")

            os.environ["SHELF_TEST_HIP_DEVICES_JSON"] = json.dumps([
                {"id": 0, "name": "GPU A", "vram_gib": 31.86},
                {"id": 1, "name": "GPU B", "vram_gib": 31.86},
            ])
            with self.assertRaises(SystemExit):
                o2 = server.parse_args(["--model-dir", str(self.model_dir), "--preset", "auto"])
                server.apply_deepseek41_preset(o2, ["0"], o2._explicit_flags)

            os.environ["SHELF_TEST_HIP_DEVICES_JSON"] = json.dumps([
                {"id": 0, "name": "Radeon AI PRO R9700", "vram_gib": 31.86},
            ])
            with self.assertRaises(SystemExit):
                o3 = server.parse_args(["--model-dir", str(self.model_dir), "--preset", "auto"])
                server.apply_deepseek41_preset(o3, ["0"], o3._explicit_flags)

            os.environ["SHELF_TEST_HIP_DEVICES_JSON"] = "[]"
            with self.assertRaises(SystemExit):
                o4 = server.parse_args(["--model-dir", str(self.model_dir), "--preset", "auto"])
                server.apply_deepseek41_preset(o4, ["0"], o4._explicit_flags)
        finally:
            if old is None:
                os.environ.pop("SHELF_TEST_HIP_DEVICES_JSON", None)
            else:
                os.environ["SHELF_TEST_HIP_DEVICES_JSON"] = old


if __name__ == "__main__":
    unittest.main()
