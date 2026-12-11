"""Check the semantics used to support the diagnostic feature recommendations."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from fp_html_probe import diagnostic_features,redacted_url
from fp_feature_hypotheses import hostname_context


class DiagnosticProbeTests(unittest.TestCase):
    def test_private_site_grouping_is_kept_separate_from_hostname_lexical_structure(self):
        result=hostname_context('my-app.github.io')
        self.assertEqual(result['probe_private_suffix'],1)
        self.assertEqual(result['probe_private_tenant_zero_subdomain'],1)
        self.assertEqual(result['probe_total_hostname_labels'],3)
        self.assertEqual(result['probe_icann_subdomain_count'],1)

    def test_ip_addresses_are_not_counted_as_dns_labels(self):
        self.assertEqual(hostname_context('198.51.100.10')['probe_total_hostname_labels'],0)
    def test_normalized_content_is_invariant_to_indentation_and_spacing(self):
        compact=diagnostic_features('https://example.org/','<body><p>Hello world</p></body>')
        pretty=diagnostic_features('https://example.org/','<body>\n    <p>  Hello    world  </p>\n     </body>')
        self.assertEqual(compact['visible_excerpt'],pretty['visible_excerpt'])
        self.assertEqual(compact['probe_normalized_text_chars'],11)
        self.assertEqual(pretty['probe_normalized_text_chars'],11)
        self.assertGreater(pretty['probe_formatting_whitespace_fraction'],compact['probe_formatting_whitespace_fraction'])

    def test_external_search_is_distinguished_from_external_password_collection(self):
        r=diagnostic_features('https://portal.example.org/',
            '<form action="https://identity.other.net/session"><input type=password></form>'
            '<form action="https://search.other.net/"><input type=search name=q></form>')
        self.assertEqual(r['probe_cross_site_password_forms'],1)
        self.assertEqual(r['probe_cross_site_nonpassword_forms'],1)
        self.assertEqual(r['probe_search_forms'],1)

    def test_base_href_affects_relative_actions_but_not_empty_actions(self):
        r=diagnostic_features('https://portal.example.org/login',
            '<base href="https://identity.other.net/">'
            '<form action="session"><input type=password></form>'
            '<form action=""><input type=password></form>')
        self.assertEqual(r['probe_cross_site_password_forms'],1)
        self.assertEqual(r['probe_same_site_password_forms'],1)
        self.assertEqual(r['probe_base_changes_external'],1)

    def test_script_strings_do_not_become_live_forms_or_visible_content(self):
        r=diagnostic_features('https://example.org/',
            '<script>var markup="<form><input type=password></form>"; window.location.href="/home";</script><p>Hello</p>')
        self.assertEqual(r['probe_password_forms'],0)
        self.assertNotIn('markup',r['visible_excerpt'])
        self.assertEqual(r['probe_javascript_redirect_hint'],1)

    def test_disabled_or_hidden_password_inputs_are_not_active_credential_forms(self):
        r=diagnostic_features('https://example.org/',
            '<form><input type=password disabled><input type=password style="display:none"></form>')
        self.assertEqual(r['probe_password_inputs'],2)
        self.assertEqual(r['probe_hidden_or_disabled_password_inputs'],2)
        self.assertEqual(r['probe_password_forms'],0)

    def test_review_url_omits_query_values_userinfo_and_fragment(self):
        url='https://name:private-password@example.org/auth?client_id=private-client&state=private-state#private-fragment'
        cleaned=redacted_url(url)
        for secret in ('private-password','private-client','private-state','private-fragment'):
            self.assertNotIn(secret,cleaned)
        r=diagnostic_features(url,'<body>hello</body>')
        self.assertEqual(r['probe_oauth_query_keys'],2)

    def test_prefix_coverage_detects_body_and_password_beyond_the_parse_cap(self):
        html='<html><head><script>'+('x'*120)+'</script></head><body><input type="password"></body></html>'
        r=diagnostic_features('https://example.org/',html,cap=64)
        self.assertEqual(r['probe_body_seen'],0)
        self.assertEqual(r['probe_body_beyond_cap'],1)
        self.assertEqual(r['probe_prefix_ends_in_script'],1)
        self.assertEqual(r['probe_tail_password_tag_hint'],1)
