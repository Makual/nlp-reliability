"""Exercise queue dependencies and resume behavior without models or a GPU."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(shutil.which("flock") and shutil.which("timeout"), "Linux queue tools required")
class QueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        source = Path(__file__).resolve().parents[1]
        shutil.copytree(source / "scripts", self.root / "scripts")
        shutil.copytree(source / "configs", self.root / "configs")
        self.staging = self.root / "assets"
        self.staging.mkdir()
        fake = self.root / "fake-python"
        fake.write_text("#!" + sys.executable + "\n" + r'''
import json, os, pathlib, re, sys
a = sys.argv[1:]
def arg(name): return a[a.index(name) + 1]
def publish(path):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{}')
with open('calls.jsonl', 'a') as f: f.write(json.dumps(a) + '\n')
if a[:2] == ['-m', 'src.train_lora']:
    publish(pathlib.Path(arg('--out')) / 'adapter_model.safetensors')
    if '--merge-to' in a: publish(pathlib.Path(arg('--merge-to')) / 'config.json')
    publish(pathlib.Path(arg('--out')) / 'train_meta.json')
elif a[:2] == ['-m', 'src.run_eval']:
    cell = pathlib.Path(arg('--cell'))
    if cell.stem == os.environ.get('FAIL_CELL'): sys.exit(3)
    match = re.search(r'^adapter_path: (runs/.*)$', cell.read_text(), re.M)
    if match:
        adapter = pathlib.Path(arg('--staging')) / match.group(1)
        assert (adapter / 'train_meta.json').exists(), adapter
    if cell.stem == 'D4':
        assert (pathlib.Path(arg('--staging')) / 'models/Qwen__Qwen2.5-1.5B-Instruct__merged_r16/config.json').exists()
    publish(pathlib.Path('results') / (cell.stem + '.json'))
elif a[0] == 'scripts/build_gptq_awq.py':
    method = arg('--method')
    if method == os.environ.get('FAIL_METHOD'): sys.exit(4)
    publish(pathlib.Path(arg('--staging')) / (arg('--model') + '__' + method + '4') / 'quantization_meta.json')
else:
    raise RuntimeError(a)
''')
        fake.chmod(0o755)
        self.env = dict(os.environ, PY=str(fake), STAGING=str(self.staging), GPU_WAIT="0", ANALYZE="0")

    def run_queue(self, **env):
        return subprocess.run(["bash", "scripts/queue.sh"], cwd=self.root,
                              env=dict(self.env, **env), text=True, capture_output=True)

    def test_complete_grid_and_resume_after_partial_adapter(self):
        partial = self.staging / "runs/B16_r16_s0"
        partial.mkdir(parents=True)
        (partial / "adapter_model.safetensors").write_text("incomplete")
        result = self.run_queue()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(list((self.root / "results").glob("*.json"))), 22)
        calls = (self.root / "calls.jsonl").read_text()
        trained = [json.loads(line) for line in calls.splitlines()
                   if "src.train_lora" in line]
        self.assertTrue(any(str(partial) in call for call in trained))
        again = self.run_queue()
        self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
        self.assertEqual((self.root / "calls.jsonl").read_text(), calls)

    def test_required_failure_stops_before_training(self):
        result = self.run_queue(FAIL_CELL="A8")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.staging / "runs/B16_r16_s0/train_meta.json").exists())

    def test_optional_quantizer_failure_is_visible_and_does_not_drop_core(self):
        result = self.run_queue(FAIL_METHOD="gptq")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("OPTIONAL METHOD UNAVAILABLE: gptq", result.stdout)
        self.assertFalse((self.root / "results/A4g.json").exists())
        self.assertTrue((self.root / "results/B16.json").exists())
        self.assertEqual(len(list((self.root / "results").glob("*.json"))), 21)


if __name__ == "__main__":
    unittest.main()
