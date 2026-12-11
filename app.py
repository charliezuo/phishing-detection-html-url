"""Gradio CPU interface for the byte-verified LightGBM V4 release."""
import logging
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')

import gradio as gr
from app_backend import InputError, evaluate, get_detector

PROJECT_URL = 'https://github.com/charliezuo/phishing-detection-html-url'
ZERO_GPU_HOST = os.getenv('SPACES_ZERO_GPU') == '1'


def analyze(url, html, file_bytes, source):
    try:
        return evaluate(url, html, file_bytes, source)
    except InputError as error:
        raise gr.Error(str(error)) from None
    except Exception:
        # Do not log submitted URLs, HTML, exception text or capture contents.
        logging.getLogger(__name__).error('V4 inference failed; request contents omitted.')
        raise gr.Error('Inference could not complete. Please retry later.') from None


# ZeroGPU requires a registered decorated event handler. The frozen LightGBM
# implementation remains CPU-only; this wrapper supplies the hosting contract.
if ZERO_GPU_HOST:
    import spaces
    analyze = spaces.GPU(duration=10)(analyze)


def create_demo():
    with gr.Blocks(title='Phishing detection · LightGBM V4', analytics_enabled=False,
                   delete_cache=(300, 300)) as demo:
        gr.Markdown('# Phishing detection with HTML and URL\n'
                    'Test the frozen **LightGBM V4** model on a page URL and captured HTML. '
                    + ('**CPU model · ZeroGPU hosting.** GPU allocation, queueing and quota apply.'
                       if ZERO_GPU_HOST else '**Runs on CPU.**'))
        gr.Markdown('The app parses submitted text without opening the URL or rendering the page. '
                    'Use public or synthetic captures; remove passwords, tokens and personal data before submitting.')
        url = gr.Textbox(label='Page URL', placeholder='https://example.org/account', max_lines=2)
        source = gr.Radio(['Paste HTML', 'Upload HTML file'], value='Paste HTML', label='HTML input')
        html = gr.Textbox(label='Captured HTML', lines=12, max_lines=22,
                          placeholder='Paste the HTML source for this URL. JavaScript is not executed.')
        upload = gr.File(label='UTF-8 HTML file · maximum 2 MiB', file_types=['.html', '.htm', '.txt'],
                         type='binary', visible=False)
        source.change(lambda mode: (gr.update(visible=mode == 'Paste HTML'),
                                    gr.update(visible=mode == 'Upload HTML file')),
                      inputs=source, outputs=[html, upload], queue=False, api_name=False)
        with gr.Row():
            run = gr.Button('Analyze page', variant='primary')
            clear = gr.Button('Clear')
        summary = gr.Markdown()
        quality = gr.Markdown(label='Capture quality')
        with gr.Accordion('Prediction details and server timing', open=False):
            result = gr.JSON(label='V4 result')
        run.click(analyze, inputs=[url, html, upload, source], outputs=[summary, quality, result],
                  api_name='analyze', concurrency_limit=1, concurrency_id='v4_cpu')
        clear.click(lambda: ('', '', None, '', '', None), outputs=[url, html, upload, summary, quality, result],
                    queue=False, api_name=False)
        gr.Markdown('**Limits:** 2 MiB per submission; the model parses the first **256 KiB UTF-8** and reports truncation. '
                    'The source selector determines which input is used. Uploaded files are temporary and periodically cleaned. '
                    'The app does not save prediction history; this is not a confidential service.\n\n'
                    '**Historical benchmark:** 95.18% precision, 85.57% recall on 168,060 previously inspected test pages at threshold 0.5. '
                    'False positives remain on benign hosted apps and login pages. Static HTML cannot verify domain ownership or page legitimacy.\n\n'
                    f'[Source, model card and evaluation]({PROJECT_URL}) · Research and testing demo.')
    return demo.queue(max_size=16, default_concurrency_limit=1)


demo = create_demo()

if __name__ == '__main__':
    get_detector()  # Verify the frozen bundle and dependencies before serving requests.
    demo.launch(server_name=os.getenv('GRADIO_SERVER_NAME', '0.0.0.0' if os.getenv('SPACE_ID') else '127.0.0.1'),
                server_port=int(os.getenv('PORT', '7860')), share=False, show_error=False,
                max_file_size='2mb', run_history=False,
                blocked_paths=[os.path.dirname(__file__) + '/.git'])
