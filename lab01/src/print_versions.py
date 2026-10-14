import sys
import importlib.metadata
import pathlib as pLib

if __name__ == "__main__":
    print(sys.version)
    req = pLib.Path(__file__).resolve().parents[2] / "requirements.txt"
    content = ""
    with open(req, "r", encoding="utf-8") as file:
        content = file.read()
    print(content)
    for i in content.splitlines() :
        i = i.rsplit("==")[0]
        try:
            importlib.metadata.version(i)
        except(importlib.metadata.PackageNotFoundError):
            print(i," not found")
