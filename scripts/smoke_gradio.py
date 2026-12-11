"""Exercise paste, upload and invalid inputs over real local Gradio HTTP routes."""
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED','False')
from app import demo
from app_backend import get_detector
from gradio_client import Client,handle_file


def main():
    url='https://example.org/documentation'
    path=ROOT/'examples/documentation.html'
    html=path.read_text(encoding='utf-8')
    expected=get_detector().predict(url,html)
    try:
        _,local_url,_=demo.launch(server_name='127.0.0.1',server_port=7861,share=False,
            prevent_thread_lock=True,quiet=True,show_error=False,max_file_size='2mb',run_history=False)
        assert demo.run_history is False
        client=Client(local_url,verbose=False)
        paste=client.predict(url,html,None,'Paste HTML',api_name='/analyze')
        upload=client.predict(url,'ignored',handle_file(str(path)),'Upload HTML file',api_name='/analyze')
        assert paste[2]['score']==upload[2]['score']==expected['score']
        assert paste[2]['model_release']=='lightgbm-v4'
        try:
            client.predict(url,'',None,'Paste HTML',api_name='/analyze')
        except Exception as error:
            assert 'captured HTML' in str(error)
        else:
            raise AssertionError('URL-only request incorrectly succeeded')
        print('PASS: HTTP paste/upload parity, frozen V4 model parity, URL-only rejection')
    finally:
        demo.close()


if __name__=='__main__':
    main()
