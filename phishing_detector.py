"""Offline serving entry point for the owner's selected frozen LightGBM v4."""
import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parent

class PhishingDetector:
    def __init__(self,model_dir=None):
        directory=Path(model_dir).resolve() if model_dir else ROOT/'model'
        # Use the release runtime so research-module changes cannot alter serving.
        path=directory/'runtime/context_runtime.py'
        spec=importlib.util.spec_from_file_location('_selected_v4_runtime',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.runtime=module.ContextPhishingModel(directory)
        if self.runtime.family!='lightgbm' or len(self.runtime.columns)!=59 or self.runtime.threshold!=.5:
            raise ValueError('Expected the selected59-input LightGBM v4 policy at0.5')

    def predict(self,url,html):
        if not isinstance(url,str) or not isinstance(html,str):raise TypeError('url and html must be strings')
        result=self.runtime.predict_page(url,html)
        result['model_release']='lightgbm-v4'
        return result
