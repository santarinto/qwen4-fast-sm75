import json
import shutil
import subprocess
import unittest
from pathlib import Path

HTML = Path(__file__).resolve().parent.parent / "tools" / "chat_ui.html"


class PreviewCspTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = HTML.read_text(encoding="utf-8")
        line = next(l for l in cls.text.splitlines() if "const CSP =" in l)
        cls.csp = line.split('content="', 1)[1].split('">', 1)[0]

    def test_csp_is_local_only(self):
        for token in ("https:", "http:", "'unsafe-eval'", "ws:", "wss:"):
            self.assertNotIn(token, self.csp)
        for directive in (
            "default-src 'none'",
            "script-src 'unsafe-inline'",
            "style-src 'unsafe-inline'",
            "img-src data: blob:",
            "font-src data:",
            "media-src data: blob:",
            "connect-src 'none'",
            "form-action 'none'",
            "base-uri 'none'",
        ):
            self.assertIn(directive, self.csp)

    def test_iframe_sandboxed_without_same_origin(self):
        self.assertIn('sandbox="allow-scripts"', self.text)
        self.assertNotIn("allow-same-origin", self.text.split('id="artFrame"', 1)[1].split(">", 1)[0])

    def test_csp_precedes_author_markup(self):
        if not shutil.which("node"):
            self.skipTest("node not available")
        start = self.text.index("function withCsp")
        end = self.text.index("function mermaidToSVG")
        snippet = self.text[start:end]
        self.assertNotIn(".replace(", snippet)  # no regex insertion into author markup
        js = f"""
        const CSP = `<meta http-equiv="Content-Security-Policy" content="{self.csp}">`;
        {snippet}
        const themeColors = () => ({{bg:'#000',text:'#fff',surface:'#111',border:'#222',muted:'#333',accent:'#0f0',dark:true}});
        const mermaidToSVG = () => null;
        const esc = (s) => String(s);
        const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
        process.stdout.write(JSON.stringify(cases.map(c => buildSrcdoc(c.kind, c.code))));
        """
        cases = [
            {"kind": "html", "code": "<p>hi</p><script>1</script><style>p{}</style>"},
            {"kind": "html", "code": "<!doctype html><html><head><title>t</title></head><body>x</body></html>"},
            {"kind": "html", "code": '<script>var s="<head>";</script><html><head><title>t</title></head><body>x</body></html>'},
            {"kind": "html", "code": "<!-- <head> --><html><body>hi<script>2</script></body></html>"},
            {"kind": "html", "code": "<html><body>hi</body></html>"},
            {"kind": "svg", "code": "<svg><rect/></svg>"},
        ]
        out = subprocess.run(
            ["node", "-e", js], input=json.dumps(cases), capture_output=True, text=True, check=True
        )
        results = json.loads(out.stdout)
        csp_tag = '<meta http-equiv="Content-Security-Policy"'
        for case, result in zip(cases, results):
            with self.subTest(code=case["code"][:40]):
                self.assertIn(csp_tag, result)
                # CSP must come before the first author tag that could carry markup.
                # (Fragment/svg wrappers legitimately emit <head> before the body.)
                first_author = min(
                    (i for i in (result.find("<script"), result.find("<!--"), result.find("<svg"), result.find("<p>")) if i >= 0),
                    default=len(result),
                )
                self.assertLess(result.index(csp_tag), first_author)
                self.assertNotIn("https:", result.split(csp_tag, 1)[1].split('">', 1)[0])
        # Author inline html/css/js/svg survive untouched apart from the prepended CSP.
        self.assertIn("<script>1</script>", results[0])
        self.assertIn("<title>t</title>", results[1])
        self.assertIn('var s="<head>";', results[2])
        self.assertIn("<svg><rect/></svg>", results[5])


if __name__ == "__main__":
    unittest.main()
