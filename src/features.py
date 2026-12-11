"""Offline URL/HTML measurements. Never visit a page or execute its content."""
from collections import Counter
from hashlib import sha256
from html.parser import HTMLParser
import ipaddress
import math
import re
from urllib.parse import parse_qsl,unquote,urljoin,urlsplit,urlunsplit

import tldextract

# Use the package's bundled PSL snapshot, without contacting publicsuffix.org.
SUFFIX=tldextract.TLDExtract(suffix_list_urls=(),cache_dir=None,include_psl_private_domains=True)
URL_FEATURES=['url_log_chars','host_log_chars','path_log_chars','query_log_chars','path_depth',
    'subdomain_count','url_digit_ratio','host_digit_ratio','host_entropy','hyphen_count',
    'percent_escape_count','query_parameter_count','has_https','has_ip_host','has_punycode',
    'has_nonascii_host','has_userinfo','auth_keyword_count']
HTML_FEATURES=['html_log_chars','visible_log_chars','title_log_chars','tag_count','form_count',
    'password_input_count','hidden_input_count','external_form_count','external_form_ratio',
    'link_count','external_link_ratio','empty_link_ratio','script_count','script_char_ratio',
    'iframe_count','meta_refresh','login_terms_per_1k_chars']
FEATURES=URL_FEATURES+HTML_FEATURES
AUTH=re.compile(r'(?i)(?:login|log-in|signin|sign-in|verify|account|password|secure|bank|wallet|update)')
WORD=re.compile(r'(?i)\b(?:log\s*in|sign\s*in|password|verify|account|authenticate)\b')


def fingerprint(value):
    return sha256(value.encode('utf-8',errors='replace')).hexdigest()


def parsed_url(value):
    value=str(value or '').strip()
    try:
        p=urlsplit(value if '://' in value else 'https://'+value)
        host=(p.hostname or '').lower().rstrip('.')
        # Accessing .port can raise for malformed strings. Keep that in audit.
        _=p.port
        return p,host,False
    except (ValueError,UnicodeError):
        return urlsplit(''),'',True


def registered(host):
    if not host:return ''
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        try:host=host.encode('idna').decode('ascii')
        except UnicodeError:pass
        result=SUFFIX(host)
        return result.top_domain_under_public_suffix or host


def canonical_url(value):
    p,host,invalid=parsed_url(value)
    if invalid:return str(value or '').strip()
    port=p.port
    if port is not None and (p.scheme,port) not in {('http',80),('https',443)}:
        host+=':'+str(port)
    return urlunsplit((p.scheme.lower(),host,p.path or '/',p.query,''))


def url_features(value):
    value=str(value or '')
    p,host,invalid=parsed_url(value)
    try:ipaddress.ip_address(host); is_ip=1
    except ValueError:is_ip=0
    suffix=SUFFIX(host) if host else None
    counts=Counter(host)
    entropy=-sum((n/len(host))*math.log2(n/len(host)) for n in counts.values()) if host else 0.
    return {'url_log_chars':math.log1p(len(value)),'host_log_chars':math.log1p(len(host)),
        'path_log_chars':math.log1p(len(p.path)),'query_log_chars':math.log1p(len(p.query)),
        'path_depth':len([s for s in p.path.split('/') if s]),
        'subdomain_count':len(suffix.subdomain.split('.')) if suffix and suffix.subdomain else 0,
        'url_digit_ratio':sum(c.isdigit() for c in value)/max(1,len(value)),
        'host_digit_ratio':sum(c.isdigit() for c in host)/max(1,len(host)),
        'host_entropy':entropy,'hyphen_count':value.count('-'),
        'percent_escape_count':len(re.findall(r'%[0-9A-Fa-f]{2}',value)),
        'query_parameter_count':len(parse_qsl(p.query,keep_blank_values=True,max_num_fields=10000)) if p.query.count('&')<10000 else 10000,
        'has_https':int(p.scheme.lower()=='https'),'has_ip_host':is_ip,
        'has_punycode':int(any(s.startswith('xn--') for s in host.split('.'))),
        'has_nonascii_host':int(any(ord(c)>127 for c in host)),'has_userinfo':int(p.username is not None),
        'auth_keyword_count':len(AUTH.findall(unquote(p.path+'?'+p.query))),
        'url_invalid':int(invalid),'domain_group':fingerprint(registered(host) or canonical_url(value)),
        'url_group':fingerprint(canonical_url(value)),'suffix':suffix.suffix if suffix else ''}


class StaticPage(HTMLParser):
    def __init__(self,page_url):
        super().__init__(convert_charrefs=True)
        self.page_url=page_url
        self.domain=registered(parsed_url(page_url)[1])
        self.counts=Counter()
        self.text=[]
        self.title=[]
        self.script_depth=0
        self.style_depth=0
        self.title_depth=0
        self.script_chars=0

    def external(self,value):
        if not value:return False
        p,host,invalid=parsed_url(urljoin(self.page_url,value))
        return bool(not invalid and p.scheme in ('http','https') and host and registered(host)!=self.domain)

    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        self.counts['tag_count']+=1
        if tag=='script':self.script_depth+=1;self.counts['script_count']+=1
        if tag=='style':self.style_depth+=1
        if tag=='title':self.title_depth+=1
        if tag=='form':
            self.counts['form_count']+=1
            self.counts['external_form_count']+=int(self.external(attrs.get('action','')))
        if tag=='input':
            kind=(attrs.get('type') or 'text').lower()
            self.counts['password_input_count']+=int(kind=='password')
            self.counts['hidden_input_count']+=int(kind=='hidden')
        if tag=='iframe':self.counts['iframe_count']+=1
        if tag=='a':
            self.counts['link_count']+=1
            href=(attrs.get('href') or '').strip()
            self.counts['empty_links']+=int(not href or href=='#' or href.lower().startswith('javascript:'))
            self.counts['external_links']+=int(self.external(href))
        if tag=='meta' and (attrs.get('http-equiv') or '').lower()=='refresh':self.counts['meta_refresh']=1

    def handle_startendtag(self,tag,attrs):
        self.handle_starttag(tag,attrs)
        self.handle_endtag(tag)

    def handle_endtag(self,tag):
        if tag=='script':self.script_depth=max(0,self.script_depth-1)
        if tag=='style':self.style_depth=max(0,self.style_depth-1)
        if tag=='title':self.title_depth=max(0,self.title_depth-1)

    def handle_data(self,value):
        if self.script_depth:self.script_chars+=len(value)
        elif not self.style_depth:
            self.text.append(value)
            if self.title_depth:self.title.append(value)


def html_features(value,page_url,max_html_bytes=262144):
    value=str(value or '')
    encoded=value.encode('utf-8',errors='replace')
    bounded=encoded[:max_html_bytes].decode('utf-8',errors='ignore')
    parser=StaticPage(page_url)
    parse_failed=0
    try:parser.feed(bounded);parser.close()
    except (ValueError,AssertionError,RecursionError):parse_failed=1
    visible=' '.join(parser.text)
    c=parser.counts
    result={k:int(c[k]) for k in ['tag_count','form_count','password_input_count','hidden_input_count',
        'external_form_count','link_count','script_count','iframe_count','meta_refresh']}
    result.update(html_log_chars=math.log1p(len(value)),visible_log_chars=math.log1p(len(visible)),
        title_log_chars=math.log1p(len(' '.join(parser.title))),
        external_form_ratio=c['external_form_count']/max(1,c['form_count']),
        external_link_ratio=c['external_links']/max(1,c['link_count']),
        empty_link_ratio=c['empty_links']/max(1,c['link_count']),
        script_char_ratio=parser.script_chars/max(1,len(bounded)),
        login_terms_per_1k_chars=1000*len(WORD.findall(visible))/max(1,len(visible)),
        html_missing=int(not value.strip()),html_truncated=int(len(encoded)>max_html_bytes),
        html_parse_failed=parse_failed,html_bytes=len(encoded),
        html_group=fingerprint(value) if value.strip() else '',
        html_prefix_group=fingerprint(bounded) if bounded.strip() else '')
    return result


def extract_features(row,shard,index,max_html_bytes=262144):
    label=str(row.get('label','')).strip().lower()
    if label not in ('phish','benign'):raise ValueError('Unexpected dataset label')
    url=str(row.get('url') or '')
    record={**url_features(url),**html_features(row.get('html'),url,max_html_bytes)}
    record.update(y=int(label=='phish'),label=label,sample_id=str(row.get('sha256') or ''),
        source_shard=shard,source_row=index,collection_date=str(row.get('date') or ''),
        language=str(row.get('lang') or 'unknown'),
        target_available=int(bool(str(row.get('target') or '').strip())),
        language_score=row.get('lang_score'))
    return record
