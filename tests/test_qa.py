"""Run with python -m unittest discover -s tests -v from the repository root."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts import video_qa as qa

TIMES = [0.2, 1.3, 2.5, 3.7, 4.8]


class SamplingTest(unittest.TestCase):
    def test_standard(self):
        self.assertEqual(qa.resolve_sample_times(6, TIMES, False), TIMES)

    def test_short_and_long(self):
        self.assertEqual(qa.resolve_sample_times(0.1, TIMES, False), [0])
        for duration in (2, 4.8, 11, 80):
            times = qa.resolve_sample_times(duration, TIMES, False)
            self.assertEqual(len(set(times)), 5)
            self.assertEqual(times, sorted(times))
            self.assertAlmostEqual(times[-1], duration - 0.12)

    def test_only_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("10.mp4", "2.mp4", "2_v2.mov", "ignored.txt"):
                (Path(tmp) / name).touch()
            names = qa.collect_videos([tmp], None, ["2_v2"])
            self.assertEqual([path.name for path in names], ["2.mp4", "10.mp4"])
            self.assertEqual(len(qa.collect_videos([tmp], ["2"], None)), 2)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg")
class CommandTest(unittest.TestCase):
    def run_tool(self, clip, output, *options):
        subprocess.run([sys.executable, qa.__file__, str(clip), "-o", str(output), *options],
                       check=True, capture_output=True, text=True, timeout=90)
        return json.loads((output / "qa_report.json").read_text(encoding="utf-8"))

    def test_black_bars_and_no_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip, output = Path(tmp) / "01.mp4", Path(tmp) / "reports"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "color=c=white:s=320x164:r=24:d=6,pad=320:180:0:8:black",
                            "-c:v", "mpeg4", "-q:v", "4", str(clip)], check=True, timeout=30)
            report = self.run_tool(clip, output, "--compact", "--thumb-width", "160")
            self.assertNotIn(tmp, json.dumps(report, ensure_ascii=False))
            self.assertEqual(report["total"], 1)
            self.assertEqual(report["p0_files"], ["01.mp4"])
            rec = report["videos"][0]
            self.assertEqual(rec["sample_times"], TIMES)
            self.assertEqual(rec["max_bars"]["top"], 8)
            self.assertIn("NO_AUDIO", rec["p0"])
            with Image.open(output / report["grid_images"][0]) as img:
                self.assertGreaterEqual(img.width, 5 * 160)
                img.verify()

    def test_audio_json_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip, output = Path(tmp) / "02.mp4", Path(tmp) / "reports"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "testsrc2=s=160x90:r=24:d=2", "-f", "lavfi", "-i",
                            "sine=frequency=400:duration=2", "-c:v", "mpeg4", "-c:a", "aac",
                            str(clip)], check=True, timeout=30)
            report = self.run_tool(clip, output, "--no-grid", "--times", "0.2,0.8")
            self.assertEqual(report["grid_images"], [])
            rec = report["videos"][0]
            self.assertEqual(rec["sample_times"], [0.2, 0.8])
            self.assertTrue(rec["audio"]["has_audio"])
            self.assertGreater(rec["audio"]["max_db"], -40)


if __name__ == "__main__":
    unittest.main()
