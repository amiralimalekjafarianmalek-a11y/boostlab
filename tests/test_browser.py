"""Optional end-to-end smoke test with headless Chromium."""
import os
import subprocess
import sys

import pytest

from build import ROOT

playwright = pytest.importorskip("playwright.sync_api")


def test_playground(tmp_path):
    with playwright.sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"))
        page = browser.new_page(viewport={"width": 1366, "height": 850})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_content((ROOT / "docs/index.html").read_text())
        page.locator("#acc:not(:empty)").wait_for(timeout=5000)
        assert page.inner_text("#acc") == "98.0%"
        page.click("#play")
        page.wait_for_function("document.querySelector('#round').value > 12")
        page.click("#play")
        page.click("button[value=Spiral]")
        page.click("button[value=High]")
        page.click('#depth button[value="5"]')
        page.click('#rate button[value="0.5"]')
        page.click("#best")
        assert page.input_value("#round") in page.inner_text("#best")
        page.click("#view button:last-child")
        page.check("#errors")
        page.check("#validOnly")
        page.click("#plot")
        page.click("#trace")
        assert "sigmoid" in page.inner_text("#content")
        page.click("#close")
        page.click("#export")
        for ext in ["csv", "png", "py"]:
            with page.expect_download() as event:
                page.click("#" + ext)
            event.value.save_as(tmp_path / ("run." + ext))
        assert len((tmp_path / "run.csv").read_text().splitlines()) == 61
        assert (tmp_path / "run.png").read_bytes().startswith(b"\x89PNG")
        result = subprocess.check_output([sys.executable, "run.py"], cwd=tmp_path, text=True)
        scores = [float(s.split()[-1]) for s in result.splitlines()]
        assert f"{scores[0]:.1%}" == page.inner_text("#acc")
        assert f"{scores[1]:.3f}" == page.inner_text("#loss")
        assert f"{scores[2]:.1%}" in page.inner_text("#class1")
        assert (tmp_path / "boostlab.json").is_file()
        page.click("#close")
        page.click("#reset")
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.body.scrollWidth <= innerWidth")
        page.click("#plot")
        assert page.is_visible("#dialog")
        assert not errors
        browser.close()
