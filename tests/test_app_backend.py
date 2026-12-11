"""Behavior that matters at the public app boundary; no captured dataset pages."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app_backend import InputError, MAX_HTML_BYTES, evaluate, prepare_inputs


class SpyDetector:
    def __init__(self):
        self.calls = []

    def predict(self, url, html):
        self.calls.append((url, html))
        return dict(score=0.6, is_phishing=True, threshold=0.5, html_truncated=True,
                    html_missing=False, html_parse_failed=False, body_seen=False,
                    score_is_calibrated_probability=False, model_release='lightgbm-v4')


class AppBoundaryTests(unittest.TestCase):
    def test_url_only_does_not_reach_model(self):
        model = SpyDetector()
        with self.assertRaises(InputError):
            evaluate('https://example.org', '', None, 'Paste HTML', detector=model)
        self.assertEqual(model.calls, [])

    def test_source_is_explicit_and_utf8_bom_is_supported(self):
        url, html, size = prepare_inputs('https://example.org', 'ignored', b'\xef\xbb\xbf<body>file</body>', 'Upload HTML file')
        self.assertEqual(html, '<body>file</body>')
        self.assertGreater(size, len(html))
        self.assertEqual(prepare_inputs(url, '<body>paste</body>', b'ignored', 'Paste HTML')[1], '<body>paste</body>')

    def test_oversize_multibyte_text_and_files_are_rejected_before_inference(self):
        for mode, text, data in [('Paste HTML', '\u00e9' * (MAX_HTML_BYTES // 2 + 1), None),
                                 ('Upload HTML file', '', b'x' * (MAX_HTML_BYTES + 1))]:
            with self.assertRaises(InputError):
                prepare_inputs('https://example.org', text, data, mode)

    def test_non_utf8_upload_and_invalid_urls_are_rejected(self):
        with self.assertRaises(InputError):
            prepare_inputs('https://example.org', '', b'\xff', 'Upload HTML file')
        for url in ['javascript:alert(1)', 'file:///etc/passwd', 'example.org', 'https://a:bad', 'https://a\nb']:
            with self.assertRaises(InputError):
                prepare_inputs(url, '<body>x</body>', None, 'Paste HTML')

    def test_submitted_scripts_are_only_passed_as_text_and_warnings_survive(self):
        model = SpyDetector()
        html = '<script>throw new Error("never execute")</script>'
        summary, quality, result = evaluate('https://example.org', html, None, 'Paste HTML', detector=model)
        self.assertEqual(model.calls, [('https://example.org', html)])
        self.assertEqual(result['score'], 0.6)
        self.assertIn('256 KiB', quality)
        self.assertIn('No <body>', quality)
        self.assertIn('uncalibrated', summary)
        self.assertGreaterEqual(result['server_inference_ms'], 0)
        self.assertNotIn(html, summary)


if __name__ == '__main__':
    unittest.main()
