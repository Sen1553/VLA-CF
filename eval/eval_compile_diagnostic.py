"""Run the evaluator with an explicit MuJoCo compiler mode and per-compile logging."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import runpy
import sys
import time
import xml.etree.ElementTree as ET

REPO = Path(__file__).resolve().parents[1]


def configure_compiler(xml, usethread):
    root = ET.fromstring(xml)
    compilers = root.findall("compiler")
    if not compilers:
        compiler = ET.Element("compiler")
        root.insert(0, compiler)
        compilers = [compiler]
    for compiler in compilers:
        compiler.set("usethread", usethread)
    return ET.tostring(root, encoding="unicode")


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--diagnostic-usethread", choices=("true", "false"), required=True)
    options, remaining = parser.parse_known_args()
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "eval"))
    from robosuite.utils.binding_utils import MjSim
    original = MjSim.from_xml_string.__func__
    sequence = 0

    def compile_scene(cls, xml):
        nonlocal sequence
        sequence += 1
        changed = configure_compiler(xml, options.diagnostic_usethread)
        config = {
            "diagnostic_run": True,
            "mujoco_compiler_usethread": options.diagnostic_usethread == "true",
            "purpose": "Full evaluation comparison; compiler threading is the only deliberate setting change",
        }
        for handler in logging.getLogger().handlers:
            if isinstance(handler, logging.FileHandler):
                path = Path(handler.baseFilename).parent / "diagnostic_compiler.json"
                if not path.exists():
                    path.write_text(json.dumps(config, indent=2) + "\n")
        digest = hashlib.sha256(changed.encode()).hexdigest()
        logging.info("[Compile diagnostic] BEGIN index=%d usethread=%s xml_sha256=%s", sequence, options.diagnostic_usethread, digest)
        started = time.monotonic()
        result = original(cls, changed)
        logging.info("[Compile diagnostic] END index=%d elapsed=%.3fs", sequence, time.monotonic() - started)
        return result

    MjSim.from_xml_string = classmethod(compile_scene)
    target = REPO / "eval/main_cf.py"
    sys.argv = [str(target), *remaining]
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
