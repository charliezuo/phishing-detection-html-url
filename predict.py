"""Classify a local captured HTML file; no URL fetch or script execution."""
import argparse,json
from pathlib import Path
from phishing_detector import PhishingDetector

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url',required=True,help='The URL associated with the capture; it is not fetched.')
    p.add_argument('--html-file',type=Path,required=True,help='Trusted local path to captured/synthetic HTML.')
    args=p.parse_args()
    html=args.html_file.read_text(encoding='utf-8',errors='replace')
    print(json.dumps(PhishingDetector().predict(args.url,html),indent=2,allow_nan=False))

if __name__=='__main__':main()
