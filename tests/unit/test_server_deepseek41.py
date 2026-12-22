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
            "--prefix-cache-checkpoints", "16",
            "--lm-head-int8", "0",
            "--embed-on-host", "0",
            "--stream-prefill", "0",
            "--kv-cache-dtype", "bf16",
            "--ngram-drafts", "6",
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
        self.assertIn("--lm-head-int8", argv)
        self.assertEqual(argv[argv.index("--lm-head-int8") + 1], "0")
        self.assertIn("--embed-on-host", argv)
        self.assertEqual(argv[argv.index("--embed-on-host") + 1], "0")
        self.assertIn("--stream-prefill", argv)
        self.assertEqual(argv[argv.index("--stream-prefill") + 1], "0")
        self.assertIn("--kv-cache-dtype", argv)
        self.assertEqual(argv[argv.index("--kv-cache-dtype") + 1], "bf16")
        self.assertIn("--ngram-drafts", argv)
        self.assertEqual(argv[argv.index("--ngram-drafts") + 1], "6")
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
        self.assertEqual(opts.expert_parallel, 1)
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
        self.assertNotIn("--ngram-drafts", argv)
        self.assertNotIn("--lm-head-int8", argv)
        self.assertNotIn("--embed-on-host", argv)
        self.assertNotIn("--stream-prefill", argv)
        self.assertNotIn("--expert-keep-map", argv)
        self.assertNotIn("--gpu-protect-ratio", argv)

    def test_rejects_explicit_parallel_flags(self):
        for flag in ("--tp", "--ep", "--pp", "--dp"):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                server.parse_args(["--model-dir", str(self.model_dir), "--device", "0,1", flag, "2"])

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


if __name__ == "__main__":
    unittest.main()
