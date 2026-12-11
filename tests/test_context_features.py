"""Synthetic semantic checks for versioned static context measurements."""
import math
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import context_features as context
import features as legacy


class ContextFeatureTests(unittest.TestCase):
    def test_schema_has_legacy_names_and_24_measurements(self):
        self.assertEqual(context.FEATURE_VERSION, 'normalized_context_v2')
        self.assertEqual(context.FEATURES[:35], legacy.FEATURES)
        self.assertEqual(len(context.FEATURES), 59)
        self.assertEqual(len(set(context.FEATURES)), 59)
        self.assertEqual(len(context.HOST_CONTEXT_FEATURES), 6)
        self.assertEqual(len(context.PAGE_CONTEXT_FEATURES), 18)
        row = context.extract_features({'label': 'benign', 'url': 'https://example.com',
                                        'html': '<body>Hello world</body>'}, 'train-fixture.parquet', 4)
        for key in context.FEATURES:
            self.assertTrue(math.isfinite(row[key]), key)
        self.assertNotIn('ctx_site_group', context.FEATURES)
        self.assertNotIn('ctx_normalized_text_group', context.FEATURES)

    def test_page_helper_matches_training_inputs_without_label_metadata(self):
        row = {'label': 'benign', 'url': 'https://example.com', 'html': '<body>Hello world</body>'}
        page = context.extract_page_features(row['url'], row['html'])
        training = context.extract_features(row, 'train-fixture.parquet', 0)
        for name, value in page.items():
            self.assertEqual(training[name], value, name)
        self.assertNotIn('y', page)
        self.assertNotIn('source_shard', page)

    def test_isolated_package_import_uses_its_relative_feature_modules(self):
        source = Path(__file__).resolve().parents[1] / 'src'
        name = '_context_fixture_package'
        package_spec = importlib.util.spec_from_loader(name, loader=None, is_package=True)
        package = importlib.util.module_from_spec(package_spec)
        package.__path__ = [str(source)]
        with patch.dict(sys.modules, {name: package}):
            try:
                spec = importlib.util.spec_from_file_location(name + '.context_features',
                                                              source / 'context_features.py')
                loaded = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(loaded)
                self.assertEqual(loaded.legacy.__name__, name + '.features')
                self.assertEqual(len(loaded.FEATURES), 59)
                self.assertEqual(loaded.extract_page_features('https://example.com', '<p>Hello</p>')['ctx_word_log_count'],
                                 math.log1p(1))
            finally:
                for key in list(sys.modules):
                    if key.startswith(name + '.'):
                        del sys.modules[key]

    def test_normalized_text_metrics_ignore_indentation(self):
        compact = '<title>Sign in</title><body><p>Verify account</p><p>Password please</p></body>'
        padded = '<title>  Sign\n in  </title>\n<body>\n  <p>Verify   account</p>\n <p>Password\tplease</p>\n</body>'
        left = context.html_features(compact, 'https://example.com')
        right = context.html_features(padded, 'https://example.com')
        for feature in context.NORMALIZED_FEATURES + ['ctx_word_log_count']:
            self.assertAlmostEqual(left[feature], right[feature], msg=feature)
        self.assertNotEqual(left['legacy_visible_log_chars'], right['legacy_visible_log_chars'])

    def test_legacy_view_matches_original_extractor_from_same_parse(self):
        html = ('<title>  Sign in \n</title><body><p>  Verify  account </p>'
                '<script>password password</script><style>.x{display:none}</style>'
                '<a href="https://other.test">link</a><form action="https://other.test">'
                '<input type="password"><input type="hidden"></form></body>')
        old = legacy.html_features(html, 'https://example.com/login')
        new = context.html_features(html, 'https://example.com/login')
        for name in legacy.HTML_FEATURES:
            observed = new['legacy_' + name] if name in context.NORMALIZED_FEATURES else new[name]
            self.assertAlmostEqual(old[name], observed, msg=name)
        for name in ['html_group', 'html_prefix_group', 'html_missing', 'html_truncated',
                     'html_parse_failed', 'html_bytes']:
            self.assertEqual(old[name], new[name], name)

    def test_url_legacy_measurements_preserved_and_tenant_context_added(self):
        url = 'https://tenant-123.github.io/login?next=account'
        old = legacy.url_features(url)
        new = context.url_features(url)
        for name, value in old.items():
            self.assertEqual(value, new[name], name)
        self.assertEqual(new['ctx_host_label_count'], 3)
        self.assertEqual(new['ctx_icann_subdomain_count'], 1)
        self.assertEqual(new['ctx_private_suffix'], 1)
        self.assertGreater(new['ctx_tenant_digit_ratio'], 0)
        self.assertNotEqual(new['ctx_site_group'], context.url_features('https://other.github.io')['ctx_site_group'])

    def test_ip_hosts_do_not_become_dns_labels(self):
        for url in ['http://127.0.0.1/login', 'http://[2001:db8::1]/login']:
            with self.subTest(url=url):
                f = context.url_features(url)
                for name in context.HOST_CONTEXT_FEATURES:
                    self.assertEqual(f[name], 0, name)
                self.assertTrue(f['ctx_site_group'])

    def test_canonical_site_group_uses_nontransitional_idna(self):
        self.assertEqual(context.url_features('https://FAẞ.de./')['ctx_site_group'],
                         context.url_features('https://xn--fa-hia.de/')['ctx_site_group'])
        self.assertNotEqual(context.url_features('https://faß.de/')['ctx_site_group'],
                            context.url_features('https://fass.de/')['ctx_site_group'])

    def test_normalized_group_is_metadata_and_requires_substantial_text(self):
        text = 'This is a longer synthetic article with enough content for grouping. ' * 3
        a = context.html_features('<body><p>' + text + '</p></body>', 'https://example.com')
        b = context.html_features('<body>\n<p> ' + text.replace(' ', '  ') + '</p>\n</body>', 'https://example.com')
        self.assertTrue(a['ctx_normalized_text_group'])
        self.assertEqual(a['ctx_normalized_text_group'], b['ctx_normalized_text_group'])
        self.assertEqual(context.html_features('<p>Short login</p>', 'https://example.com')['ctx_normalized_text_group'], '')

    def test_script_style_and_comments_do_not_create_visible_task_hints(self):
        html = ('<body><script>Verify you are human; password account;</script>'
                '<style>captcha { password: account }</style><!--access denied-->'
                '<p>Hello world</p></body>')
        f = context.html_features(html, 'https://example.com')
        self.assertEqual(f['visible_log_chars'], math.log1p(len('Hello world')))
        self.assertEqual(f['login_terms_per_1k_chars'], 0)
        self.assertEqual(f['ctx_challenge_hint'], 0)
        self.assertEqual(f['ctx_word_log_count'], math.log1p(2))

    def test_relative_form_action_uses_first_base_and_private_sites(self):
        html = ('<base href="https://other.github.io/auth/"><base href="https://known.github.io/">'
                '<form action="submit"><input type=password></form>')
        f = context.html_features(html, 'https://known.github.io/login')
        self.assertEqual(f['ctx_cross_site_password_form_count'], 1)
        self.assertEqual(f['ctx_same_site_password_form_count'], 0)
        self.assertEqual(f['ctx_active_password_input_count'], 1)

    def test_empty_action_uses_document_url_even_with_external_base(self):
        html = '<base href="https://other.test/"><form><input type=password></form>'
        f = context.html_features(html, 'https://example.com/login')
        self.assertEqual(f['ctx_same_site_password_form_count'], 1)
        self.assertEqual(f['ctx_cross_site_password_form_count'], 0)

    def test_malformed_url_attributes_do_not_break_added_context(self):
        html = ('<base href="https://[broken/"><body>Hello world'
                '<form action="/finish"><input type=password>'
                '<button formaction="https://[broken/">Continue</button></form></body>')
        f = context.html_features(html, 'https://example.com')
        old = legacy.html_features(html, 'https://example.com')
        self.assertEqual(f['ctx_html_parse_failed'], 0)
        self.assertEqual(f['ctx_same_site_password_form_count'], 1)
        self.assertEqual(f['ctx_cross_site_password_form_count'], 0)
        for name in legacy.HTML_FEATURES:
            observed = f['legacy_' + name] if name in context.NORMALIZED_FEATURES else f[name]
            self.assertAlmostEqual(old[name], observed, msg=name)
        # The original parser flags malformed form actions. Preserve that audit
        # behavior while ensuring final context resolution does not raise again.
        malformed = context.html_features('<form action="https://[broken/"><input type=password></form>',
                                           'https://example.com')
        self.assertEqual(malformed['ctx_html_parse_failed'], 1)

    def test_explicit_form_ownership_resolves_forward_and_outside_controls(self):
        html = ('<input type=password form=auth><form id=unrelated action="https://evil.test/">'
                '<input type=password form=missing></form>'
                '<form id=auth action="/finish"></form>')
        f = context.html_features(html, 'https://example.com/login')
        self.assertEqual(f['ctx_password_form_count'], 1)
        self.assertEqual(f['ctx_active_password_input_count'], 2)
        self.assertEqual(f['ctx_formless_password_input_count'], 1)
        self.assertEqual(f['ctx_same_site_password_form_count'], 1)
        self.assertEqual(f['ctx_cross_site_password_form_count'], 0)

    def test_hidden_and_disabled_passwords_do_not_create_active_cross_site_form(self):
        html = ('<form action="https://evil.test/">'
                '<div hidden><input type=password></div>'
                '<input type=password style="display:none">'
                '<input type=password disabled>'
                '<fieldset disabled><input type=password></fieldset></form>')
        f = context.html_features(html, 'https://example.com')
        self.assertEqual(f['password_input_count'], 4)
        self.assertEqual(f['ctx_hidden_password_input_count'], 2)
        self.assertEqual(f['ctx_disabled_password_input_count'], 2)
        self.assertEqual(f['ctx_active_password_input_count'], 0)
        self.assertEqual(f['ctx_cross_site_password_form_count'], 0)

    def test_disabled_fieldset_first_legend_exception_and_aria_hidden(self):
        html = ('<form action="/finish"><fieldset disabled><legend>'
                '<input type=password aria-hidden=true></legend>'
                '<legend><input type=password></legend>'
                '<input type=password></fieldset></form>')
        f = context.html_features(html, 'https://example.com')
        self.assertEqual(f['ctx_active_password_input_count'], 1)
        self.assertEqual(f['ctx_disabled_password_input_count'], 2)
        self.assertEqual(f['ctx_same_site_password_form_count'], 1)

    def test_active_submit_override_adds_cross_site_credential_destination(self):
        html = ('<form action="/finish"><input type=password>'
                '<button formaction="https://evil.test/">Continue</button>'
                '<button disabled formaction="https://disabled.test/">No</button></form>')
        f = context.html_features(html, 'https://example.com')
        self.assertEqual(f['ctx_same_site_password_form_count'], 1)
        self.assertEqual(f['ctx_cross_site_password_form_count'], 1)
        dialog = context.html_features('<form method=dialog action="https://evil.test/"><input type=password></form>',
                                       'https://example.com')
        self.assertEqual(dialog['ctx_cross_site_password_form_count'], 0)

    def test_search_contact_app_and_challenge_are_context_not_safety_verdicts(self):
        html = ('<body><div id=root></div><p>Verify you are human</p>'
                '<form role=search><input type=search name=q></form>'
                '<form id=contact><input type=email><textarea name=message></textarea></form></body>')
        f = context.html_features(html, 'https://example.com')
        self.assertEqual(f['ctx_search_form_count'], 1)
        self.assertEqual(f['ctx_contact_form_count'], 1)
        self.assertEqual(f['ctx_app_mount_hint'], 1)
        self.assertEqual(f['ctx_challenge_hint'], 1)
        self.assertEqual(f['ctx_body_seen'], 1)
        self.assertNotIn('is_phishing', f)

    def test_long_head_and_utf8_prefix_coverage_are_bounded(self):
        html = '<head><script>' + 'x' * context.MAX_HTML_BYTES + '</script></head><body>Actual body</body>'
        f = context.html_features(html, 'https://example.com', max_html_bytes=context.MAX_HTML_BYTES * 2)
        self.assertEqual(f['ctx_html_truncated'], 1)
        self.assertEqual(f['ctx_body_seen'], 0)
        self.assertEqual(f['ctx_word_log_count'], 0)
        self.assertLess(f['ctx_capture_fraction'], 1)
        self.assertGreater(f['ctx_capture_fraction'], 0)
        unicode = context.html_features('<body>Éva</body>', 'https://example.com', max_html_bytes=7)
        self.assertEqual(unicode['ctx_html_truncated'], 1)
        self.assertEqual(unicode['ctx_html_parse_failed'], 0)

    def test_missing_and_parse_failure_are_explicit_features(self):
        missing = context.html_features(' \n ', 'https://example.com')
        self.assertEqual(missing['ctx_html_missing'], 1)
        self.assertEqual(missing['ctx_body_seen'], 0)
        with patch.object(context.ContextPage, 'feed', side_effect=ValueError('synthetic parser failure')):
            failed = context.html_features('<body>Hello</body>', 'https://example.com')
        self.assertEqual(failed['ctx_html_parse_failed'], 1)
        self.assertEqual(failed['html_parse_failed'], 1)

    def test_single_parse_and_no_network(self):
        original = context.ContextPage.feed
        calls = []
        def tracked(parser, value):
            calls.append(len(value))
            return original(parser, value)
        with patch.object(context.ContextPage, 'feed', tracked), patch('socket.socket') as network:
            row = context.extract_features({'label': 'phish', 'url': 'https://example.com/login',
                                            'html': '<body><form><input type=password></form></body>'},
                                           'train-fixture.parquet', 0)
        self.assertEqual(len(calls), 1)
        network.assert_not_called()
        self.assertEqual(row['feature_version'], context.FEATURE_VERSION)
        self.assertEqual(row['y'], 1)
        self.assertNotIn('url', row)
        self.assertNotIn('html', row)


if __name__ == '__main__':
    unittest.main()
