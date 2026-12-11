"""Offline, synthetic tests for versioned domain-popularity measurements."""
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import sys
import sqlite3
import unittest
from unittest.mock import patch
from urllib.parse import urlencode
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from domain_reputation import DomainReputation, REPUTATION_FEATURES


GENERATED_AT = '2024-07-01T22:00:00+00:00'
EXPECTED_FEATURES = [
    'rep_listed', 'rep_popularity', 'rep_exact_host_match',
    'rep_site_domain_match', 'rep_private_suffix',
    'rep_shared_content_surface', 'rep_external_redirect_hint',
]


class DomainReputationTests(unittest.TestCase):
    def setUp(self):
        # Deliberately synthetic ranks: no downloaded list or live service.
        self.rep = DomainReputation.from_ranks({
            'example.com': 1000,
            'auth.example.com': 10,
            'example.co.uk': 100,
            'xn--bcher-kva.de': 500,
            'github.io': 20,
            'hf.space': 30,
            'known-tenant.github.io': 10000,
            'known-tenant.hf.space': 20000,
            'google.com': 1,
            'googleapis.com': 2,
            'googleusercontent.com': 3,
            'forms.gle': 4,
            'service.gov.uk': 5000,
            'view-immigration-status.service.gov.uk': 9000,
            '127.0.0.1': 1,
            '2001:db8::1': 1,
        }, snapshot_generated_at=GENERATED_AT)

    def assertUnlisted(self, url):
        f = self.rep.features(url)
        self.assertEqual(f['rep_listed'], 0)
        self.assertEqual(f['rep_popularity'], 0)
        return f

    def test_schema_contains_only_finite_numeric_measurements(self):
        self.assertEqual(REPUTATION_FEATURES, EXPECTED_FEATURES)
        f = self.rep.features('https://www.example.com/login')
        self.assertEqual(set(f), set(EXPECTED_FEATURES))
        for key, value in f.items():
            with self.subTest(feature=key):
                self.assertIsInstance(value, Real)
                self.assertTrue(math.isfinite(value))
                self.assertGreaterEqual(value, 0)
                self.assertLessEqual(value, 1)
        # Measurements are inputs to a classifier, never a benign verdict.
        self.assertNotIn('prediction', f)
        self.assertNotIn('is_benign', f)
        self.assertNotIn('allow', f)

    def test_exact_host_rank_takes_precedence_over_parent_site(self):
        d = self.rep.describe('https://auth.example.com/login')
        self.assertEqual(d['host'], 'auth.example.com')
        self.assertEqual(d['site_domain'], 'example.com')
        self.assertEqual(d['matched_domain'], 'auth.example.com')
        self.assertEqual(d['rank'], 10)
        self.assertTrue(d['match_scope'])
        self.assertEqual(d['features']['rep_listed'], 1)
        self.assertEqual(d['features']['rep_exact_host_match'], 1)
        self.assertAlmostEqual(d['features']['rep_popularity'], 1 - 1 / 6)
        self.assertEqual(d['features'], self.rep.features('https://auth.example.com/login'))

    def test_normal_subdomain_matches_its_registrable_site(self):
        d = self.rep.describe('https://www.example.com/')
        self.assertEqual(d['matched_domain'], 'example.com')
        self.assertEqual(d['rank'], 1000)
        self.assertEqual(d['features']['rep_site_domain_match'], 1)
        self.assertEqual(d['features']['rep_exact_host_match'], 0)
        self.assertAlmostEqual(d['features']['rep_popularity'], 0.5)
        uk = self.rep.describe('https://www.example.co.uk/')
        self.assertEqual(uk['site_domain'], 'example.co.uk')
        self.assertEqual(uk['matched_domain'], 'example.co.uk')

    def test_rank_transform_boundaries_and_clipping(self):
        rep = DomainReputation.from_ranks({
            'first.example.com': 1,
            'last.example.com': 1000000,
            'beyond.example.com': 10000000,
        }, snapshot_generated_at=GENERATED_AT)
        for host, expected in [('first.example.com', 1),
                               ('last.example.com', 0),
                               ('beyond.example.com', 0)]:
            with self.subTest(host=host):
                f = rep.features('https://' + host)
                self.assertEqual(f['rep_listed'], 1)
                self.assertEqual(f['rep_popularity'], expected)

    def test_hostname_case_trailing_dot_port_and_idna_are_normalized(self):
        canonical = self.rep.features('https://www.example.com/login')
        variant = self.rep.features('https://WWW.Example.COM.:8443/login')
        self.assertEqual(canonical, variant)
        d = self.rep.describe('https://BÜCHER.de./')
        self.assertEqual(d['host'], 'xn--bcher-kva.de')
        self.assertEqual(d['matched_domain'], 'xn--bcher-kva.de')
        self.assertEqual(d['rank'], 500)
        self.assertEqual(d['features'], self.rep.features('https://xn--bcher-kva.de/'))

    def test_spoofed_prefix_userinfo_path_and_query_do_not_supply_rank(self):
        for url in [
            'https://example.com.evil.test/login',
            'https://example.com@evil.test/login',
            'https://evil.test/example.com/login',
            'https://evil.test/?brand=example.com',
            'https://notexample.com/login',
        ]:
            with self.subTest(url=url):
                self.assertUnlisted(url)
        # Userinfo is ignored; the actual ranked destination still matches.
        self.assertEqual(self.rep.describe('https://evil.test@example.com/')['host'],
                         'example.com')

    def test_browser_backslash_authority_ambiguity_cannot_borrow_rank(self):
        for url in [r'https://evil.test\@example.com/login',
                    r'https://evil.test\anything@example.com/',
                    r'//evil.test\@example.com/']:
            with self.subTest(url=url):
                self.assertUnlisted(url)

    def test_nontransitional_idna_keeps_distinct_hosts_separate(self):
        rep = DomainReputation.from_ranks({'fass.de': 1, 'xn--fa-hia.de': 1000},
                                          snapshot_generated_at=GENERATED_AT)
        d = rep.describe('https://faß.de/')
        self.assertEqual(d['host'], 'xn--fa-hia.de')
        self.assertEqual(d['matched_domain'], 'xn--fa-hia.de')
        self.assertEqual(d['rank'], 1000)
        self.assertEqual(d['features'], rep.features('https://xn--fa-hia.de/'))
        only_other_site = DomainReputation.from_ranks({'fass.de': 1},
                                                      snapshot_generated_at=GENERATED_AT)
        self.assertEqual(only_other_site.features('https://faß.de/')['rep_listed'], 0)

    def test_unknown_ip_and_malformed_inputs_have_no_positive_popularity(self):
        for url in ['https://unranked.test/', 'http://127.0.0.1/',
                    'http://[2001:db8::1]/', '', 'https://[broken/',
                    'https://example.com:not-a-port/']:
            with self.subTest(url=url):
                self.assertUnlisted(url)
                d = self.rep.describe(url)
                self.assertIn('exclusion_reason', d)
                self.assertIn('match_scope', d)
                self.assertIn('rank', d)

    def test_private_tenants_do_not_inherit_provider_rank(self):
        for host in ['unknown-tenant.github.io', 'unknown-tenant.hf.space',
                     'www.unknown-tenant.github.io']:
            with self.subTest(host=host):
                f = self.assertUnlisted('https://' + host)
                self.assertEqual(f['rep_private_suffix'], 1)
        for host in ['known-tenant.github.io', 'known-tenant.hf.space']:
            with self.subTest(host=host):
                d = self.rep.describe('https://www.' + host)
                self.assertEqual(d['site_domain'], host)
                self.assertEqual(d['matched_domain'], host)
                self.assertEqual(d['features']['rep_listed'], 1)
                self.assertEqual(d['features']['rep_private_suffix'], 1)

    def test_shared_content_surfaces_do_not_receive_positive_popularity(self):
        for host in ['docs.google.com', 'drive.google.com', 'sites.google.com',
                     'storage.googleapis.com', 'firebasestorage.googleapis.com',
                     'forms.gle', 'googleusercontent.com']:
            with self.subTest(host=host):
                f = self.assertUnlisted('https://' + host + '/synthetic-content')
                self.assertEqual(f['rep_shared_content_surface'], 1)
        # Not every subdomain of a popular provider is a shared-content surface.
        f = self.rep.features('https://www.google.com/')
        self.assertEqual(f['rep_shared_content_surface'], 0)
        self.assertEqual(f['rep_listed'], 1)

    def test_private_government_suffix_is_context_not_a_negative_verdict(self):
        d = self.rep.describe('https://view-immigration-status.service.gov.uk/')
        self.assertEqual(d['site_domain'], 'view-immigration-status.service.gov.uk')
        self.assertEqual(d['features']['rep_private_suffix'], 1)
        self.assertEqual(d['features']['rep_shared_content_surface'], 0)
        self.assertEqual(d['features']['rep_listed'], 1)
        self.assertEqual(d['rank'], 9000)
        # An unranked service cannot borrow service.gov.uk's rank either.
        self.assertUnlisted('https://unranked-service.service.gov.uk/')

    def test_storage_bucket_subdomains_cannot_inherit_shared_service_rank(self):
        rep = DomainReputation.from_ranks({'storage.googleapis.com': 1,
                                           'attacker-bucket.storage.googleapis.com': 2},
                                          snapshot_generated_at=GENERATED_AT)
        for host in ['unknown-bucket.storage.googleapis.com',
                     'attacker-bucket.storage.googleapis.com']:
            with self.subTest(host=host):
                f = rep.features('https://' + host + '/login.html')
                self.assertEqual(f['rep_shared_content_surface'], 1)
                self.assertEqual(f['rep_listed'], 0)
                self.assertEqual(f['rep_popularity'], 0)

    def test_cross_site_redirect_query_is_flagged_without_changing_site_match(self):
        base = self.rep.describe('https://www.example.com/login')
        for key in ['target', 'url', 'redirect', 'redirect_uri', 'next']:
            url = 'https://www.example.com/login?' + urlencode({key: 'https://evil.test/path'})
            with self.subTest(parameter=key):
                d = self.rep.describe(url)
                self.assertEqual(d['features']['rep_external_redirect_hint'], 1)
                self.assertEqual(d['matched_domain'], base['matched_domain'])
                self.assertEqual(d['rank'], base['rank'])
                self.assertEqual(d['features']['rep_popularity'], base['features']['rep_popularity'])

    def test_redirect_hint_compares_private_aware_sites(self):
        for target in ['https://auth.example.com/finish', '/dashboard',
                       'mailto:someone@evil.test', 'not-a-url']:
            with self.subTest(target=target):
                url = 'https://www.example.com/?' + urlencode({'next': target})
                self.assertEqual(self.rep.features(url)['rep_external_redirect_hint'], 0)
        cross_tenant = 'https://known-tenant.github.io/?' + urlencode({
            'redirect_uri': 'https://unknown-tenant.github.io/finish'})
        self.assertEqual(self.rep.features(cross_tenant)['rep_external_redirect_hint'], 1)
        same_tenant = 'https://known-tenant.github.io/?' + urlencode({
            'redirect_uri': 'https://www.known-tenant.github.io/finish'})
        self.assertEqual(self.rep.features(same_tenant)['rep_external_redirect_hint'], 0)

    def test_snapshot_must_strictly_precede_capture_time(self):
        self.rep.assert_before('2024-07-02T00:00:00+00:00')
        for timestamp in ['2024-07-01T22:00:00+00:00',
                          '2024-07-01T21:59:59+00:00',
                          '2024-07-01T18:00:00-04:00']:
            with self.subTest(capture_time=timestamp):
                with self.assertRaises(ValueError):
                    self.rep.assert_before(timestamp)

    def test_feature_lookup_never_opens_a_network_socket(self):
        with patch('socket.socket') as socket_mock:
            self.rep.features('https://www.example.com/login')
            self.rep.describe('https://unknown-tenant.hf.space/')
        socket_mock.assert_not_called()


class ReputationSnapshotTests(unittest.TestCase):
    def setUp(self):
        temporary_root = Path(__file__).resolve().parents[1] / 'work'
        temporary_root.mkdir(exist_ok=True)
        # Normal inherited permissions work in the Windows sandbox; tempfile's
        # restrictive directory ACL prevents SQLite from opening its fixture.
        self.directory = temporary_root / ('domain-reputation-test-' + uuid4().hex)
        self.directory.mkdir()
        self.addCleanup(self.remove_fixture)
        database = self.directory / 'ranks.sqlite'
        connection = sqlite3.connect(database)
        try:
            connection.execute('CREATE TABLE domains(domain TEXT PRIMARY KEY, rank INTEGER NOT NULL) WITHOUT ROWID')
            connection.executemany('INSERT INTO domains VALUES (?, ?)',
                                   [('example.com', 1000), ('known-tenant.github.io', 10000)])
            connection.commit()
        finally:
            connection.close()
        self.metadata = {'schema_version': 1,
                         'snapshot_generated_at': GENERATED_AT,
                         'sqlite_sha256': hashlib.sha256(database.read_bytes()).hexdigest()}
        self.write_manifest()

    def remove_fixture(self):
        expected_root = (Path(__file__).resolve().parents[1] / 'work').resolve()
        if self.directory.resolve().parent != expected_root:
            raise ValueError('Fixture directory escaped project work directory')
        for name in ['snapshot_manifest.json', 'ranks.sqlite', 'ranks.sqlite-journal']:
            (self.directory / name).unlink(missing_ok=True)
        self.directory.rmdir()

    def write_manifest(self):
        (self.directory / 'snapshot_manifest.json').write_text(
            json.dumps(self.metadata), encoding='utf-8')

    def load_snapshot(self, **kwargs):
        rep = DomainReputation.from_snapshot(self.directory, **kwargs)
        # Windows cannot remove an open SQLite file; close before temp cleanup.
        self.addCleanup(rep.ranks.connection.close)
        return rep

    def test_sqlite_snapshot_matches_fixture_and_opens_read_only(self):
        rep = self.load_snapshot(capture_cutoff='2024-07-02T00:00:00+00:00')
        self.assertEqual(rep.describe('https://www.example.com/')['rank'], 1000)
        self.assertEqual(rep.features('https://unknown.test/')['rep_listed'], 0)
        self.assertEqual(rep.features('https://other-tenant.github.io/')['rep_listed'], 0)
        with self.assertRaises(sqlite3.OperationalError):
            rep.ranks.connection.execute("INSERT INTO domains VALUES ('injected.test',1)")

    def test_snapshot_checksum_mismatch_is_rejected(self):
        self.metadata['sqlite_sha256'] = '0' * 64
        self.write_manifest()
        with self.assertRaises(ValueError):
            self.load_snapshot()

    def test_snapshot_equal_or_later_than_capture_is_rejected(self):
        for cutoff in [GENERATED_AT, '2024-07-01T21:00:00+00:00']:
            with self.subTest(capture_cutoff=cutoff):
                with self.assertRaises(ValueError):
                    self.load_snapshot(capture_cutoff=cutoff)

    def test_missing_manifest_is_an_error_not_unknown_rank(self):
        (self.directory / 'snapshot_manifest.json').unlink()
        with self.assertRaises(FileNotFoundError):
            self.load_snapshot()

    def test_missing_database_is_an_error_not_unknown_rank(self):
        (self.directory / 'ranks.sqlite').unlink()
        with self.assertRaises(FileNotFoundError):
            self.load_snapshot()

    def test_unsupported_schema_and_invalid_timestamp_are_rejected(self):
        self.metadata['schema_version'] = 999
        self.write_manifest()
        with self.assertRaises(ValueError):
            self.load_snapshot()
        self.metadata['schema_version'] = 1
        self.metadata['snapshot_generated_at'] = 'not-a-timestamp'
        self.write_manifest()
        with self.assertRaises(ValueError):
            self.load_snapshot()


if __name__ == '__main__':
    unittest.main()
