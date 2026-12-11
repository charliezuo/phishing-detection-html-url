"""Serving contract and byte-pinned selected-model restoration; no dataset access."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from phishing_detector import PhishingDetector

class ServingReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.detector=PhishingDetector()
    def test_selected_bundle_restores_and_reports_quality_and_fixed_policy(self):
        result=self.detector.predict('https://example.org/documentation',(ROOT/'examples/documentation.html').read_text(encoding='utf-8'))
        self.assertEqual(result['model_release'],'lightgbm-v4');self.assertEqual(result['threshold'],.5)
        self.assertFalse(result['score_is_calibrated_probability'])
        self.assertGreaterEqual(result['score'],0);self.assertLessEqual(result['score'],1)
        self.assertEqual(result['is_phishing'],result['score']>=.5);self.assertFalse(result['html_missing'])
    def test_non_string_input_fails_instead_of_becoming_a_successful_empty_capture(self):
        with self.assertRaises(TypeError):self.detector.predict('https://example.org/',None)
    def test_oversized_capture_reports_prefix_truncation(self):
        result=self.detector.predict('https://example.org/','<html><body>'+('example content '*22000)+'</body></html>')
        self.assertTrue(result['html_truncated']);self.assertLess(result['capture_fraction'],1)

if __name__=='__main__':unittest.main()
