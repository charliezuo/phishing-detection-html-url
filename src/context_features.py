"""Versioned, offline URL/HTML context measurements for a tabular ablation.

The original 35 feature names are retained. Only visible_log_chars,
title_log_chars and login_terms_per_1k_chars change meaning: their text now has
all whitespace runs collapsed. Their exact previous values are also returned
as legacy_* metadata, allowing the original feature view without another parse.

The 24 added fields describe capture coverage, hostname and static page/form
context. They are evidence, not decisions about safety. No content is executed,
no network is used, and the parsed prefix never exceeds 262144 UTF-8 bytes.
External CSS, JavaScript-created controls and browser DOM repair are outside
this static parser's coverage. Normalized text/group hashes are metadata only.
"""
from collections import Counter
import ipaddress
import math
import re
from urllib.parse import urljoin

if __package__:
    from . import features as legacy
    from .domain_reputation import ICANN, PRIVATE, parsed_host
else:
    import features as legacy
    from domain_reputation import ICANN, PRIVATE, parsed_host


FEATURE_VERSION = 'normalized_context_v2'
MAX_HTML_BYTES = 262144
HOST_CONTEXT_FEATURES = [
    'ctx_host_label_count', 'ctx_icann_subdomain_count', 'ctx_private_suffix',
    'ctx_tenant_label_log_chars', 'ctx_tenant_digit_ratio', 'ctx_tenant_entropy',
]
PAGE_CONTEXT_FEATURES = [
    'ctx_word_log_count', 'ctx_text_density', 'ctx_html_missing',
    'ctx_html_truncated', 'ctx_html_parse_failed', 'ctx_body_seen',
    'ctx_app_mount_hint', 'ctx_challenge_hint', 'ctx_search_form_count',
    'ctx_contact_form_count', 'ctx_password_form_count',
    'ctx_active_password_input_count', 'ctx_cross_site_password_form_count',
    'ctx_same_site_password_form_count', 'ctx_hidden_password_input_count',
    'ctx_disabled_password_input_count', 'ctx_formless_password_input_count',
    'ctx_capture_fraction',
]
URL_FEATURES = legacy.URL_FEATURES + HOST_CONTEXT_FEATURES
HTML_FEATURES = legacy.HTML_FEATURES + PAGE_CONTEXT_FEATURES
FEATURES = legacy.FEATURES + HOST_CONTEXT_FEATURES + PAGE_CONTEXT_FEATURES
NORMALIZED_FEATURES = ['visible_log_chars', 'title_log_chars', 'login_terms_per_1k_chars']
VOID_TAGS = frozenset(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input',
                       'link', 'meta', 'param', 'source', 'track', 'wbr'])
WORD = re.compile(r"(?u)\b\w+(?:['’]\w+)*\b")
HIDDEN_STYLE = re.compile(r'(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\b', re.I)
CHALLENGE = re.compile(
    r'\b(?:captcha|verify (?:that )?you are human|checking your browser|'
    r'just a moment|access denied|enable javascript|security check|'
    r'too many requests|service unavailable)\b', re.I)
SEARCH_NAME = re.compile(r'^(?:q|s|search|query|keywords?|search[_-]?query)$', re.I)
CONTACT_NAME = re.compile(r'\bcontact\b', re.I)
APP_IDS = frozenset(['app', 'root', '__next', '__nuxt', 'svelte'])


def normalized_text(value):
    return ' '.join(value.split())


def url_features(value):
    result = legacy.url_features(value)
    context = dict.fromkeys(HOST_CONTEXT_FEATURES, 0)
    _, host = parsed_host(value)
    result['ctx_site_group'] = ''
    if host:
        try:
            ipaddress.ip_address(host)
            result['ctx_site_group'] = legacy.fingerprint(host)
        except ValueError:
            private = PRIVATE(host)
            public = ICANN(host)
            site = private.top_domain_under_public_suffix or host
            label = private.domain
            counts = Counter(label)
            context.update(
                ctx_host_label_count=len(host.split('.')),
                ctx_icann_subdomain_count=len(public.subdomain.split('.')) if public.subdomain else 0,
                ctx_private_suffix=int(private.is_private),
                ctx_tenant_label_log_chars=math.log1p(len(label)),
                ctx_tenant_digit_ratio=sum(c.isdigit() for c in label)/max(1, len(label)),
                ctx_tenant_entropy=-sum((n/len(label))*math.log2(n/len(label))
                                        for n in counts.values()) if label else 0.,
            )
            result['ctx_site_group'] = legacy.fingerprint(site)
    result.update(context)
    return result


def _is_hidden(attrs):
    # aria-hidden affects accessibility, not whether a control submits data.
    return 'hidden' in attrs or bool(HIDDEN_STYLE.search(attrs.get('style') or ''))


def _site(value):
    _, host = parsed_host(value)
    return (PRIVATE(host).top_domain_under_public_suffix or host) if host else None


def _resolve_url(base, value):
    try:
        return urljoin(base, value)
    except (ValueError, UnicodeError):
        return None


class ContextPage(legacy.StaticPage):
    """Extend the v1 counters in the same parser pass, then resolve form IDs.

    A credential form has at least one active password control. Hidden means
    HTML hidden or inline display/visibility, including ancestors. Disabled
    includes disabled fieldsets, with the first-legend exception. Form ownership
    honors explicit form=id even when the form appears after its controls.
    """
    def __init__(self, page_url):
        super().__init__(page_url)
        self.scopes = []
        self.forms = []
        self.controls = []
        self.first_base = None
        self.body_seen = False
        self.app_mount = False
        self.challenge_markup = False

    def handle_starttag(self, tag, attrs):
        super().handle_starttag(tag, attrs)
        attrs = dict(attrs)
        parent = self.scopes[-1] if self.scopes else None
        inherited_hidden = parent['hidden'] if parent else False
        inherited_disabled = parent['disabled'] if parent else False
        if tag == 'legend' and parent and parent['tag'] == 'fieldset' and not parent['legend_seen']:
            parent['legend_seen'] = True
            inherited_disabled = parent['disabled_before']
        hidden = inherited_hidden or _is_hidden(attrs)
        own_disabled_fieldset = tag == 'fieldset' and 'disabled' in attrs
        scope = dict(tag=tag, hidden=hidden,
                     disabled=inherited_disabled or own_disabled_fieldset,
                     disabled_before=inherited_disabled, legend_seen=False,
                     form_index=None)
        if tag == 'body':
            self.body_seen = True
        if tag == 'base' and self.first_base is None and 'href' in attrs:
            candidate = _resolve_url(self.page_url, attrs.get('href') or '')
            self.first_base = candidate if parsed_host(candidate)[1] else self.page_url
        if ((attrs.get('id') or '').lower() in APP_IDS and tag in ('div', 'main', 'section')) or tag in ('app-root', 'app-shell'):
            self.app_mount = True
        resource = str(attrs.get('src') or '') + ' ' + str(attrs.get('href') or '')
        if '/cdn-cgi/challenge' in resource.lower():
            self.challenge_markup = True
        if tag == 'form':
            scope['form_index'] = len(self.forms)
            self.forms.append(dict(attrs=attrs, controls=[]))
        if tag in ('input', 'textarea', 'select', 'button'):
            owner = next((entry['form_index'] for entry in reversed(self.scopes)
                          if entry['form_index'] is not None), None)
            kind = (attrs.get('type') or ('submit' if tag == 'button' else 'text')).lower()
            self.controls.append(dict(tag=tag, kind=kind, attrs=attrs,
                                      owner=owner, explicit_owner=attrs.get('form'),
                                      has_explicit_owner='form' in attrs,
                                      hidden=hidden or kind == 'hidden',
                                      disabled=inherited_disabled or 'disabled' in attrs))
        if tag not in VOID_TAGS:
            self.scopes.append(scope)

    def handle_endtag(self, tag):
        super().handle_endtag(tag)
        for index in range(len(self.scopes)-1, -1, -1):
            if self.scopes[index]['tag'] == tag:
                del self.scopes[index:]
                break

    def _action_site(self, action):
        # A missing/empty action submits to the document URL, even with <base>.
        destination = _resolve_url(self.first_base or self.page_url, action) if action else self.page_url
        return _site(destination)

    def form_context(self):
        result = dict.fromkeys([
            'ctx_search_form_count', 'ctx_contact_form_count', 'ctx_password_form_count',
            'ctx_active_password_input_count', 'ctx_cross_site_password_form_count',
            'ctx_same_site_password_form_count', 'ctx_hidden_password_input_count',
            'ctx_disabled_password_input_count', 'ctx_formless_password_input_count'], 0)
        by_id = {}
        for index, form in enumerate(self.forms):
            identifier = form['attrs'].get('id')
            if identifier and identifier not in by_id:
                by_id[identifier] = index
        for control in self.controls:
            owner = by_id.get(control['explicit_owner']) if control['has_explicit_owner'] else control['owner']
            password = control['tag'] == 'input' and control['kind'] == 'password'
            if owner is not None:
                self.forms[owner]['controls'].append(control)
            if password:
                result['ctx_hidden_password_input_count'] += int(control['hidden'])
                result['ctx_disabled_password_input_count'] += int(control['disabled'])
                result['ctx_active_password_input_count'] += int(not control['hidden'] and not control['disabled'])
                result['ctx_formless_password_input_count'] += int(owner is None)
        page_site = _site(self.page_url)
        for form in self.forms:
            attrs = form['attrs']
            active = [c for c in form['controls'] if not c['hidden'] and not c['disabled']]
            passwords = [c for c in form['controls'] if c['tag'] == 'input' and c['kind'] == 'password']
            result['ctx_password_form_count'] += int(bool(passwords))
            search = (attrs.get('role') or '').lower() == 'search' or any(
                c['kind'] == 'search' or SEARCH_NAME.fullmatch(c['attrs'].get('name') or '')
                for c in active)
            result['ctx_search_form_count'] += int(search)
            has_email = any(c['kind'] == 'email' or (c['attrs'].get('name') or '').lower() in ('email', 'email_address')
                            for c in active)
            has_message = any(c['tag'] == 'textarea' for c in active)
            contact_hint = CONTACT_NAME.search(' '.join(str(attrs.get(k) or '') for k in ('id', 'name', 'action')))
            result['ctx_contact_form_count'] += int(has_email and (has_message or bool(contact_hint)))
            active_password = any(c['tag'] == 'input' and c['kind'] == 'password' for c in active)
            if not active_password or (attrs.get('method') or '').lower() == 'dialog':
                continue
            destinations = [self._action_site(attrs.get('action') or '')]
            for control in active:
                if control['kind'] in ('submit', 'image') and 'formaction' in control['attrs']:
                    destinations.append(self._action_site(control['attrs']['formaction'] or ''))
            known = [site for site in destinations if site is not None]
            if page_site:
                # Both may be set for a form with alternative submit targets.
                result['ctx_cross_site_password_form_count'] += int(any(site != page_site for site in known))
                result['ctx_same_site_password_form_count'] += int(any(site == page_site for site in known))
        return result


def html_features(value, page_url, max_html_bytes=MAX_HTML_BYTES):
    value = str(value or '')
    if isinstance(max_html_bytes, bool) or not isinstance(max_html_bytes, int) or max_html_bytes < 1:
        raise ValueError('max_html_bytes must be a positive integer')
    cap = min(max_html_bytes, MAX_HTML_BYTES)
    encoded = value.encode('utf-8', errors='replace')
    bounded = encoded[:cap].decode('utf-8', errors='ignore')
    parser = ContextPage(page_url)
    parse_failed = 0
    try:
        parser.feed(bounded)
        parser.close()
    except (ValueError, AssertionError, RecursionError):
        parse_failed = 1
    raw_visible = ' '.join(parser.text)
    raw_title = ' '.join(parser.title)
    visible = normalized_text(raw_visible)
    title = normalized_text(raw_title)
    c = parser.counts
    result = {k: int(c[k]) for k in [
        'tag_count', 'form_count', 'password_input_count', 'hidden_input_count',
        'external_form_count', 'link_count', 'script_count', 'iframe_count', 'meta_refresh']}
    result.update(
        html_log_chars=math.log1p(len(value)),
        visible_log_chars=math.log1p(len(visible)),
        title_log_chars=math.log1p(len(title)),
        external_form_ratio=c['external_form_count']/max(1, c['form_count']),
        external_link_ratio=c['external_links']/max(1, c['link_count']),
        empty_link_ratio=c['empty_links']/max(1, c['link_count']),
        script_char_ratio=parser.script_chars/max(1, len(bounded)),
        login_terms_per_1k_chars=1000*len(legacy.WORD.findall(visible))/max(1, len(visible)),
        legacy_visible_log_chars=math.log1p(len(raw_visible)),
        legacy_title_log_chars=math.log1p(len(raw_title)),
        legacy_login_terms_per_1k_chars=1000*len(legacy.WORD.findall(raw_visible))/max(1, len(raw_visible)),
        html_missing=int(not value.strip()), html_truncated=int(len(encoded) > cap),
        html_parse_failed=parse_failed, html_bytes=len(encoded),
        html_group=legacy.fingerprint(value) if value.strip() else '',
        html_prefix_group=legacy.fingerprint(bounded) if bounded.strip() else '',
        ctx_normalized_text_group=legacy.fingerprint(visible) if len(visible) >= 100 else '',
        ctx_word_log_count=math.log1p(len(WORD.findall(visible))),
        ctx_text_density=min(1., len(visible)/max(1, len(normalized_text(bounded)))),
        ctx_html_missing=int(not value.strip()), ctx_html_truncated=int(len(encoded) > cap),
        ctx_html_parse_failed=parse_failed, ctx_body_seen=int(parser.body_seen),
        ctx_app_mount_hint=int(parser.app_mount),
        ctx_challenge_hint=int(parser.challenge_markup or bool(CHALLENGE.search(visible))),
        ctx_capture_fraction=min(len(encoded), cap)/max(1, len(encoded)),
    )
    result.update(parser.form_context())
    return result


def extract_page_features(url, html, max_html_bytes=MAX_HTML_BYTES):
    """Measure one static page without labels; retain diagnostic/group metadata."""
    return {**url_features(url), **html_features(html, url, max_html_bytes)}


def extract_features(row, shard, index, max_html_bytes=MAX_HTML_BYTES):
    label = str(row.get('label', '')).strip().lower()
    if label not in ('phish', 'benign'):
        raise ValueError('Unexpected dataset label')
    url = str(row.get('url') or '')
    record = extract_page_features(url, row.get('html'), max_html_bytes)
    record.update(y=int(label == 'phish'), label=label, sample_id=str(row.get('sha256') or ''),
                  source_shard=shard, source_row=index, collection_date=str(row.get('date') or ''),
                  language=str(row.get('lang') or 'unknown'),
                  target_available=int(bool(str(row.get('target') or '').strip())),
                  language_score=row.get('lang_score'), feature_version=FEATURE_VERSION)
    return record
