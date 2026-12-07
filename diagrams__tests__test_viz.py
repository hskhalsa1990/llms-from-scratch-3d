"""Tests for the diagram tooling. Run with `python -m unittest discover -s diagrams/tests` or pytest."""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import viz  # noqa: E402


class PlanTests(unittest.TestCase):
    def test_every_gallery_has_unique_numbered_names(self):
        for name in viz.GALLERIES:
            jobs = viz.plan([name])
            self.assertGreater(len(jobs), 0, name)
            slugs = [j.slug for j in jobs]
            self.assertEqual(len(slugs), len(set(slugs)), f"duplicate chart names in {name}")
            self.assertEqual(len({j.path for j in jobs}), len(jobs))

    def test_total_chart_count(self):
        self.assertEqual(len(viz.plan(list(viz.GALLERIES))), 90)

    def test_only_filter(self):
        jobs = viz.plan(["chart_types"], only=["pie3d"])
        self.assertEqual([j.slug for j in jobs], ["pie3d"])

    def test_theme_override_and_validation(self):
        jobs = viz.plan(["cinematic"], theme="deep-space")
        self.assertTrue(all(j.theme == "deep-space" for j in jobs))
        with self.assertRaises(ValueError):
            viz.plan(["cinematic"], theme="does-not-exist")

    def test_default_themes_are_dark(self):
        for name in viz.GALLERIES:
            mod = viz._load(name)
            for theme in mod.THEME_ORDER:
                bg = mod.THEMES[theme]["bg"].lstrip("#")
                luminance = sum(int(bg[i:i + 2], 16) for i in (0, 2, 4)) / 3
                self.assertLess(luminance, 70, f"{name}/{theme} background is not dark")


class RenderTests(unittest.TestCase):
    def test_check_command_renders_every_chart(self):
        self.assertEqual(viz.main(["check", "-j", "2"]), 0)

    def test_render_writes_a_looping_multi_frame_gif(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            code = viz.main(["render", "-g", "chart_types", "-o", "donut3d", "-f", "6", "--out", tmp])
            self.assertEqual(code, 0)
            gif = Path(tmp) / "chart_types" / "02_donut3d.gif"
            self.assertTrue(gif.exists())
            with Image.open(gif) as im:
                self.assertEqual(im.n_frames, 6)
                self.assertEqual(im.info.get("loop"), 0)

    def test_unknown_filter_returns_error_code(self):
        self.assertEqual(viz.main(["render", "-g", "chart_types", "-o", "no-such-chart", "--out", tempfile.gettempdir()]), 2)


class OutputFormatTests(unittest.TestCase):
    def test_optimize_never_makes_a_gif_bigger(self):
        with tempfile.TemporaryDirectory() as tmp:
            viz.main(["render", "-g", "chart_types", "-o", "histogram3d", "-f", "14", "--out", tmp])
            gif = Path(tmp) / "chart_types" / "03_histogram3d.gif"
            before = gif.stat().st_size
            self.assertEqual(viz.main(["optimize", str(gif), "--colors", "32", "--max-kb", "1"]), 0)
            self.assertLessEqual(gif.stat().st_size, before)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_mp4_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(viz.main(["render", "-g", "chart_types", "-o", "pie3d", "-f", "6", "--format", "mp4", "--out", tmp]), 0)
            folder = Path(tmp) / "chart_types"
            self.assertTrue((folder / "01_pie3d.mp4").stat().st_size > 1000)
            self.assertFalse((folder / "01_pie3d.gif").exists())


class RepoHygieneTests(unittest.TestCase):
    ROOT = Path(__file__).resolve().parents[1]

    def test_markdown_gif_links_exist(self):
        import re
        for md in self.ROOT.glob("*.md"):
            for ref in re.findall(r"\(([\w./-]+\.gif)\)", md.read_text()):
                self.assertTrue((self.ROOT / ref).exists(), f"{md.name} links to missing {ref}")

    def test_committed_gifs_are_small(self):
        for gif in self.ROOT.rglob("*.gif"):
            self.assertLess(gif.stat().st_size, 1536 * 1024, f"{gif.name} is too large")

    def test_viewer_has_all_chart_types(self):
        html = (self.ROOT / "interactive_viewer.html").read_text()
        self.assertGreaterEqual(html.count('"Chart: '), 20)
        for needed in ("radar", "Sankey", "violin", "bubble", "gauge"):
            self.assertIn(needed, html)

    def test_viewer_is_dependency_free(self):
        html = (self.ROOT / "interactive_viewer.html").read_text()
        self.assertNotIn("<script src=", html)
        self.assertNotIn("http://", html)


class ViewerBehaviourTests(unittest.TestCase):
    """Headless-browser checks; skipped when playwright is not installed."""

    def test_hash_state_keyboard_and_menu(self):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("playwright not installed")
        url = (Path(__file__).resolve().parents[1] / "interactive_viewer.html").as_uri()
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 420, "height": 640})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url + "#s=Chart%3A+3D+bar&t=Deep+Space")
            self.assertEqual(page.input_value("#shape"), "Chart: 3D bar")
            self.assertEqual(page.input_value("#theme"), "Deep Space")
            page.keyboard.press("n")
            self.assertEqual(page.input_value("#shape"), "Chart: stacked bar")
            self.assertIn("stacked", page.evaluate("location.hash"))
            self.assertTrue(page.eval_on_selector("header", "e => e.classList.contains('collapsed')"))  # phone width
            page.click("#menu")
            self.assertFalse(page.eval_on_selector("header", "e => e.classList.contains('collapsed')"))
            page.goto(url + "#s=bogus&t=nope")
            page.reload()
            self.assertEqual(page.input_value("#shape"), "Ripple surface")
            browser.close()
            self.assertEqual(errors, [])


class FrameworkScanTests(unittest.TestCase):
    def test_scan_finds_torch_and_tensorflow(self):
        import generate_framework_pies as gfp
        usage, tf_by_chapter = gfp.scan()
        self.assertGreater(usage["torch"], 0)
        self.assertEqual(usage["tensorflow"], sum(tf_by_chapter.values()))


if __name__ == "__main__":
    unittest.main()
