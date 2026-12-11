"""Bounded, static-input serving for the frozen V4 bundle. No URL fetching."""
from functools import lru_cache
from threading import Lock
from time import perf_counter
from urllib.parse import urlsplit

MAX_HTML_BYTES = 2 * 1024 * 1024
MAX_URL_CHARS = 8192
MODEL_LOCK = Lock()


class InputError(ValueError):
    pass


@lru_cache(maxsize=1)
def get_detector():
    from phishing_detector import PhishingDetector
    return PhishingDetector()


def prepare_inputs(url, pasted_html, uploaded_html, source):
    if not isinstance(url, str) or not url.strip():
        raise InputError('Enter the full URL of the captured page, including https:// or http://.')
    url = url.strip()
    if len(url) > MAX_URL_CHARS or any(ord(c) < 32 or ord(c) == 127 for c in url) or any(c.isspace() for c in url):
        raise InputError('Use a URL without whitespace or control characters, up to 8,192 characters.')
    try:
        parts = urlsplit(url)
        valid = parts.scheme.lower() in ('http', 'https') and bool(parts.hostname)
        port = parts.port
    except ValueError:
        valid = False
    if not valid:
        raise InputError('Use an absolute http:// or https:// URL with a hostname.')
    if source == 'Paste HTML':
        if not isinstance(pasted_html, str):
            raise InputError('Paste the captured HTML as text.')
        html = pasted_html
        if len(html) > MAX_HTML_BYTES:
            raise InputError('HTML exceeds the 2 MiB request limit.')
        try:
            size = len(html.encode('utf-8'))
        except UnicodeEncodeError:
            raise InputError('HTML must contain valid UTF-8 text.') from None
    elif source == 'Upload HTML file':
        if not isinstance(uploaded_html, bytes):
            raise InputError('Upload one UTF-8 .html, .htm or .txt file.')
        size = len(uploaded_html)
        if size > MAX_HTML_BYTES:
            raise InputError('HTML exceeds the 2 MiB request limit.')
        try:
            html = uploaded_html.decode('utf-8-sig')
        except UnicodeDecodeError:
            raise InputError('Save the HTML file as UTF-8 and upload it again.') from None
    else:
        raise InputError('Choose Paste HTML or Upload HTML file.')
    if size > MAX_HTML_BYTES:
        raise InputError('HTML exceeds the 2 MiB request limit.')
    if not html.strip():
        raise InputError('Provide captured HTML. This model requires URL and HTML together.')
    return url, html, size


def evaluate(url, pasted_html, uploaded_html, source, *, detector=None):
    url, html, size = prepare_inputs(url, pasted_html, uploaded_html, source)
    model = detector if detector is not None else get_detector()
    # Also protects direct Python callers from overlapping threadpool-limit scopes.
    with MODEL_LOCK:
        start = perf_counter()
        result = dict(model.predict(url, html))
        elapsed_ms = (perf_counter() - start) * 1000
    warnings = []
    if result['html_truncated']:
        warnings.append('Only the first 256 KiB of UTF-8 HTML was parsed. Content beyond that prefix may change the decision.')
    if result['html_missing']:
        warnings.append('The extractor found no HTML content.')
    if result['html_parse_failed']:
        warnings.append('The HTML parser reported a failure. Treat this result as unreliable.')
    if not result['body_seen']:
        warnings.append('No <body> element was observed in the parsed prefix. The capture may be incomplete.')
    result.update(input_html_bytes=size, server_inference_ms=round(elapsed_ms, 3), warnings=warnings)
    decision = 'Flagged as phishing' if result['is_phishing'] else 'Not flagged as phishing'
    summary = f'### {decision}\n\nClassifier score **{result["score"]:.4f}** · threshold **{result["threshold"]:.2f}**'
    summary += '\n\nThe score is uncalibrated. A negative result does not establish that a page is safe.'
    quality = '\n'.join('- ' + warning for warning in warnings) if warnings else 'No truncation, missing-HTML, parser-failure or missing-body flags were raised.'
    return summary, quality, result
