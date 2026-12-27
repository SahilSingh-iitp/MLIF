import argparse
from pathlib import Path
from src.data_pipeline.cohorts import COHORTS,template,ingest
from src.governance import encode

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    commands=parser.add_subparsers(required=True,dest="action")
    t=commands.add_parser("template")
    t.add_argument("cohort",choices=COHORTS)
    t.add_argument("path",type=Path)
    i=commands.add_parser("ingest")
    for k in ["source","mapping","out"]: i.add_argument(k)
    a=parser.parse_args()
    if a.action=="template":
        with a.path.open("x",encoding="utf8") as f: f.write(encode(template(a.cohort)))
    else: ingest(a.source,a.mapping,a.out)
