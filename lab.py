from pathlib import Path
from src.evaluation.laboratory import experiment,BUILTINS,encode
if __name__=="__main__":
    out=Path("experiments")
    out.mkdir(exist_ok=True)
    for name in BUILTINS:
        result=experiment(Path("models")/name)
        (out/(name+".json")).write_text(encode(result))
        print(name,result["eligible"],result["full"]["f1"],flush=True)
