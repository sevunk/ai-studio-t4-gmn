"""Focused static regression tests for the mobile overlay/composer hotfix."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSS = (ROOT / "ui" / "theme.css").read_text()
FEED = (ROOT / "ui" / "results_feed.py").read_text()


def mobile_block():
    start = CSS.index("@media (max-width:800px)")
    return CSS[start:]


class MobileHotfixTests(unittest.TestCase):
    def test_mobile_stacking_isolated_and_desktop_unchanged(self):
        desktop = CSS[:CSS.index("@media (max-width:800px)")]
        self.assertIn("z-index:5", desktop)  # topbar desktop unchanged
        self.assertNotIn("z-index:50", desktop)
        self.assertNotIn("z-index:40", desktop)
        mobile = mobile_block()
        self.assertIn("#canvas { position:relative; z-index:1; isolation:isolate;", mobile)
        self.assertIn("z-index:40", mobile)  # sidebar
        self.assertIn("#topbar { padding:9px 12px 12px; z-index:50; }", mobile)

    def test_no_backdrop_filter_on_dropdown_ancestors(self):
        for selector in ("#canvas", "#sidebar", "#workspace"):
            for match in re.finditer(re.escape(selector) + r"[^{]*\{([^}]*)\}", CSS):
                self.assertNotIn("backdrop-filter", match.group(1), selector)

    def test_composer_toggle_mobile_only_and_gallery_hidden(self):
        self.assertIn("#studio-root #composer-toggle,", CSS)
        self.assertIn(
            "#studio-root[data-view=gallery] #composer-toggle { display:none !important; }",
            CSS,
        )
        mobile = mobile_block()
        self.assertIn(
            "#studio-root #settings, #studio-root #composer-toggle "
            "{ display:inline-flex !important; padding:8px; }",
            mobile,
        )
        self.assertIn(
            "#studio-root.composer-collapsed #composer { display:none !important; }",
            mobile,
        )

    def test_toggle_aria_and_stateful_labels(self):
        self.assertIn('id="composer-toggle" aria-expanded="true"', FEED)
        self.assertIn('aria-controls="composer"', FEED)
        self.assertIn('aria-label="Hide generator" title="Hide generator"', FEED)
        self.assertIn('"Show generator" : "Hide generator"', FEED)
        self.assertIn('setAttribute("aria-expanded", String(!collapsed))', FEED)

    def test_reuse_and_upscaler_reopen_without_state_reset(self):
        self.assertIn('if (action === "send" || action === "reuse")', FEED)
        self.assertIn("setComposerCollapsed(false);", FEED)
        # Toggling only flips a class/aria; it never touches input values.
        toggle = FEED[FEED.index("function setComposerCollapsed"):]
        toggle = toggle[:toggle.index("function view")]
        for forbidden in (".value", "dispatchEvent", "seed", "prompt"):
            self.assertNotIn(forbidden, toggle)

    def test_breakpoint_change_reopens_composer(self):
        self.assertIn(
            'matchMedia("(max-width: 800px)").addEventListener("change", '
            "() => { drawer(false); setComposerCollapsed(false); });",
            FEED,
        )


if __name__ == "__main__":
    unittest.main()
