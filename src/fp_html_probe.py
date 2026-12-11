"""Offline, label-free diagnostic features; not part of the frozen classifier."""
from collections import Counter
from functools import lru_cache
from html.parser import HTMLParser
import re
from urllib.parse import parse_qsl,urljoin,urlsplit,urlunsplit,urlencode

from features import registered,parsed_url

OAUTH_KEYS={'client_id','redirect_uri','response_type','scope','state','nonce','code_challenge','code_challenge_method',
            'samlrequest','samlresponse','relaystate','oauth_token'}
CSRF=re.compile(r'csrf|xsrf|authenticity.?token|requestverificationtoken',re.I)
AUTH=re.compile(r'log\s*in|sign\s*in|webmail|password|authenticate|single.sign.on|sso\b',re.I)
ERROR=re.compile(r'\b(?:403|404|401|500|502|503)\b|access denied|not found|just a moment|captcha|verify you are human|security check|checking your browser|cloudflare|robot',re.I)
PARKED=re.compile(r'domain.{0,30}(?:for sale|parked)|coming soon|under construction|default (?:web|site)|index of /|welcome to nginx',re.I)
COMMERCE=re.compile(r'add to cart|shopping cart|checkout|product details|shipping|woocommerce|shopify',re.I)
CONTENT=re.compile(r'\b(?:article|blog|documentation|tutorial|read more|published|encyclopedia|news)\b',re.I)


@lru_cache(maxsize=65536)
def domain_for_url(value):
    return registered(parsed_url(value)[1])


class ProbeParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.forms=[];self.inputs=[];self.current=None;self.base=None
        self.script_depth=0;self.style_depth=0;self.title_depth=0
        self.title=[];self.text=[];self.text_chars=0;self.text_chunks=0;self.normalized_chars=0
        self.stored_normalized_chars=0;self.scripts=[];self.script_chars=0
        self.body_seen=False;self.body_closed=False;self.html_closed=False
        self.assets=set();self.mount=False;self.noscript=False;self.noscript_depth=0;self.noscript_text=[]

    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='base' and self.base is None and a.get('href'):self.base=a['href']
        if tag=='body':self.body_seen=True
        if tag=='script':self.script_depth+=1
        if tag=='style':self.style_depth+=1
        if tag=='title':self.title_depth+=1
        if tag=='noscript':self.noscript=True;self.noscript_depth+=1
        if tag in ('div','main') and (a.get('id') or '').lower() in ('root','app','__next','__nuxt'):self.mount=True
        if tag in ('script','img','iframe','link'):
            source=a.get('src') or (a.get('href') if tag=='link' else None)
            if source and len(self.assets)<500:self.assets.add(source)
        if tag=='form':
            self.forms.append(dict(id=a.get('id'),action=a.get('action') or '',method=(a.get('method') or 'get').lower()))
            self.current=len(self.forms)-1
        if tag=='input':
            kind=(a.get('type') or 'text').lower()
            hidden='hidden' in a or (a.get('aria-hidden') or '').lower()=='true' or bool(re.search(r'display\s*:\s*none|visibility\s*:\s*hidden',a.get('style') or '',re.I))
            self.inputs.append(dict(kind=kind,name=a.get('name') or '',autocomplete=(a.get('autocomplete') or '').lower(),
                disabled='disabled' in a,hidden=hidden,form_id=a.get('form'),form_index=self.current))

    def handle_startendtag(self,tag,attrs):
        self.handle_starttag(tag,attrs);self.handle_endtag(tag)

    def handle_endtag(self,tag):
        if tag=='script':self.script_depth=max(0,self.script_depth-1)
        if tag=='style':self.style_depth=max(0,self.style_depth-1)
        if tag=='title':self.title_depth=max(0,self.title_depth-1)
        if tag=='noscript':self.noscript_depth=max(0,self.noscript_depth-1)
        if tag=='form':self.current=None
        if tag=='body':self.body_closed=True
        if tag=='html':self.html_closed=True

    def handle_data(self,value):
        if self.script_depth:
            if self.script_chars<32768:self.scripts.append(value[:32768-self.script_chars])
            self.script_chars+=len(value)
        elif not self.style_depth:
            cleaned=' '.join(value.split())
            if self.title_depth and cleaned:self.title.append(cleaned)
            if self.noscript_depth and cleaned:self.noscript_text.append(cleaned)
            if cleaned:
                if self.normalized_chars:self.normalized_chars+=1
                self.normalized_chars+=len(cleaned)
                if self.stored_normalized_chars<32768:
                    piece=cleaned[:32768-self.stored_normalized_chars]
                    self.text.append(piece);self.stored_normalized_chars+=len(piece)+1
            self.text_chars+=len(value)
            self.text_chunks+=1


def diagnostic_features(url,html,cap=262144):
    url=str(url or '');html=str(html or '')
    encoded=html.encode('utf-8',errors='replace')
    bounded=encoded[:cap].decode('utf-8',errors='ignore')
    parser=ProbeParser();failed=False
    try:parser.feed(bounded);parser.close()
    except (ValueError,AssertionError,RecursionError):failed=True
    host=parsed_url(url)[1];domain=domain_for_url(url)
    base=urljoin(url,parser.base) if parser.base else url
    idmap={f['id']:i for i,f in enumerate(parser.forms) if f['id']}
    grouped=[[] for _ in parser.forms]
    for field in parser.inputs:
        i=idmap.get(field['form_id']) if field['form_id'] else field['form_index']
        if i is not None and 0<=i<len(grouped):grouped[i].append(field)
    counts=Counter();targets=set()
    for form,fields in zip(parser.forms,grouped):
        action=urljoin(base,form['action']) if form['action'].strip() else url
        old_action=urljoin(url,form['action']) if form['action'].strip() else url
        destination=domain_for_url(action)
        external=bool(destination and destination!=domain and urlsplit(action).scheme in ('http','https'))
        legacy_external=bool(domain_for_url(old_action) and domain_for_url(old_action)!=domain and urlsplit(old_action).scheme in ('http','https'))
        password=any(f['kind']=='password' and not f['disabled'] and not f['hidden'] for f in fields)
        email=any(f['kind']=='email' or re.search(r'username|user_name|email|login',f['name'],re.I) for f in fields)
        search=any(f['kind']=='search' or re.fullmatch(r'q|query|search|searchterm',f['name'],re.I) for f in fields)
        csrf=any(CSRF.search(f['name']) for f in fields)
        counts['password_forms']+=int(password)
        counts['same_site_password_forms']+=int(password and not external)
        counts['cross_site_password_forms']+=int(password and external)
        counts['cross_site_nonpassword_forms']+=int(not password and external)
        counts['legacy_cross_site_nonpassword_forms']+=int(not password and legacy_external)
        counts['password_post_forms']+=int(password and form['method']=='post')
        counts['password_get_forms']+=int(password and form['method']=='get')
        counts['csrf_password_forms']+=int(password and csrf)
        counts['csrf_nonpassword_forms']+=int(not password and csrf)
        counts['search_forms']+=int(search and not password)
        counts['email_only_forms']+=int(email and not password)
        counts['base_changes_external']+=int(external!=legacy_external)
        if destination:targets.add(destination)
    text=' '.join(parser.text);title=' '.join(parser.title).strip();script=' '.join(parser.scripts)
    keys={k.lower() for k,_ in parse_qsl(urlsplit(url).query,keep_blank_values=True,max_num_fields=10000)}
    body=re.search(br'<body\b',encoded,re.I)
    tail=encoded[-65536:].decode('utf-8',errors='ignore') if len(encoded)>cap else ''
    corpus=title+' '+text[:8192]
    tokens=[t for t in re.split(r'[^a-z0-9]+',domain.lower().split('.')[0]) if len(t)>=3]
    lexical=(title+' '+text[:8192]).lower()
    asset_domains={domain_for_url(urljoin(base,a)) for a in parser.assets}
    asset_domains.discard('')
    record=dict(host=host,registered_domain=domain,title=title[:240],visible_excerpt=text[:700],
        display_url=redacted_url(url),form_target_domains=';'.join(sorted(targets)),
        probe_parse_failed=int(failed),probe_form_count=len(parser.forms),probe_password_inputs=sum(f['kind']=='password' for f in parser.inputs),
        probe_hidden_or_disabled_password_inputs=sum(f['kind']=='password' and (f['hidden'] or f['disabled']) for f in parser.inputs),
        probe_current_password_autocomplete=sum('current-password' in f['autocomplete'] for f in parser.inputs),
        probe_username_autocomplete=sum('username' in f['autocomplete'] for f in parser.inputs),
        probe_csrf_fields=sum(bool(CSRF.search(f['name'])) for f in parser.inputs),
        probe_oauth_query_keys=len(keys&OAUTH_KEYS),probe_auth_hint=int(bool(AUTH.search(corpus))),
        probe_error_challenge_hint=int(bool(ERROR.search(corpus))),probe_parked_hint=int(bool(PARKED.search(corpus))),
        probe_commerce_hint=int(bool(COMMERCE.search(corpus))),probe_content_hint=int(bool(CONTENT.search(corpus))),
        probe_body_seen=int(parser.body_seen),probe_body_closed=int(parser.body_closed),probe_html_closed=int(parser.html_closed),
        probe_prefix_ends_in_script=int(parser.script_depth>0),probe_body_beyond_cap=int(bool(body and body.start()>=cap)),
        probe_html_truncated=int(len(encoded)>cap),probe_parse_coverage_ratio=min(len(encoded),cap)/max(1,len(encoded)),
        probe_tail_password_tag_hint=int(bool(re.search(r'<input\b[^>]{0,2048}\btype\s*=\s*[\x27\x22]?password\b',tail,re.I))),
        probe_base_href=int(parser.base is not None),probe_spa_mount=int(parser.mount),
        probe_noscript_javascript_hint=int(bool(re.search(r'enable.{0,25}javascript|javascript.{0,25}(?:required|enabled)', ' '.join(parser.noscript_text),re.I))),
        probe_javascript_redirect_hint=int(bool(re.search(r'(?:window\.)?location(?:\.href)?\s*=|location\.(?:replace|assign)\s*\(',script))),
        probe_domain_text_overlap=float(sum(t in lexical for t in tokens)/len(tokens)) if tokens else 0.,
        probe_unique_asset_domains=len(asset_domains),probe_cross_site_asset_domains=sum(d!=domain for d in asset_domains),
        probe_text_chars=parser.text_chars,
        probe_raw_visible_chars=parser.text_chars+max(0,parser.text_chunks-1),
        probe_normalized_text_chars=parser.normalized_chars,
        probe_formatting_whitespace_fraction=1-min(1,parser.normalized_chars/max(1,parser.text_chars+max(0,parser.text_chunks-1))))
    for name in ('password_forms','same_site_password_forms','cross_site_password_forms','cross_site_nonpassword_forms',
                 'legacy_cross_site_nonpassword_forms','password_post_forms','password_get_forms','csrf_password_forms',
                 'csrf_nonpassword_forms','search_forms','email_only_forms','base_changes_external'):
        record['probe_'+name]=int(counts[name])
    record['probe_spa_shell_hint']=int((parser.mount or record['probe_noscript_javascript_hint']) and counts['password_forms']==0 and parser.normalized_chars<1000)
    return record


def redacted_url(url):
    try:
        parsed=urlsplit(url)
        keys=[(key,'[redacted]') for key,_ in parse_qsl(parsed.query,keep_blank_values=True,max_num_fields=10000)]
        # Also omit userinfo and fragments from case-review output.
        return urlunsplit((parsed.scheme,parsed.hostname or '',parsed.path,urlencode(keys),''))[:1600]
    except (ValueError,UnicodeError):return '[unparseable URL]'
