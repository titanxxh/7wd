"""Build the pinned DinoBoard extension and stage the two local-play models."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
LOCAL_PLAY = HERE.parents[1] / "artifacts/local-play"
REVISION = "c7d6b46bb86fa65859ba6370a55e54bc768593ab"
ARCHIVE_SHA256 = "35960953a3f74fe7ca98080957650346a1fa601c203842d789713b044667b158"
RUNTIME = "libonnxruntime.so.1.18.1"


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: expected SHA-256 {expected}, got {actual}")


def prepare(archive, build):
    verify(archive, ARCHIVE_SHA256)
    src = build / f"DinoBoard-{REVISION}"
    session = src / "bindings/py_session.cpp"
    core = src / "games/sevenwondersduel/core/swd_core.cpp"
    belief = src / "games/sevenwondersduel/swd_v2_belief.cpp"
    with tarfile.open(archive) as tar:
        member = tar.getmember(str(session.relative_to(build)))
        text = tar.extractfile(member).read().decode()
        rules = tar.getmember(str(core.relative_to(build)))
        source = tar.extractfile(rules).read().decode()
        tracker = tar.getmember(str(belief.relative_to(build)))
        sampler = tar.extractfile(tracker).read().decode()
        tar.extractall(build, members=(m for m in tar if m not in (member, rules, tracker)), filter="data")

    # Upstream disables its payment node. Re-enable it under the same
    # condition as RequiresPaymentChoice in cpp/game/seven_wonders_duel.cc.
    start = source.index("  // BGA PaymentPlan.php deterministically")
    end = source.index("\n}", start)
    source = source[:start] + """  return plans.size() > 1 &&
         IsOwnedBy(data, Material(MaterialKind::kProgress, 3), 1 - actor);""" + source[end:]

    # Resample future card backs after the belief tracker fills unseen slots.
    candidate = "    DuelState candidate(std::move(data), /*validate=*/false);"
    if sampler.count(candidate) != 1:
        raise ValueError("unexpected DinoBoard belief tracker")
    sampler = '#include "future_draft.h"\n' + sampler.replace(
        candidate, "    local_future_draft(data, &rng);\n" + candidate)

    for anchor, addition in [
        ('#include "py_common.h"', '#include "../games/sevenwondersduel/future_draft.h"'),
        ("class GameSessionWrapper {\n public:", '#include "local_replay.inc"'),
        ('  py::class_<GameSessionWrapper>(m, "GameSession")',
         '      .def("local_replay", &GameSessionWrapper::local_replay)'),
    ]:
        if text.count(anchor) != 1:
            raise ValueError(f"unexpected DinoBoard binding at {anchor}")
        text = text.replace(anchor, f"{anchor}\n{addition}")
    for path, data in [(core, source.encode()), (session, text.encode()), (belief, sampler.encode()),
                       (belief.with_name("future_draft.h"), (HERE / "future_draft.h").read_bytes()),
                       (session.with_name("local_replay.inc"), (HERE / "local_replay.inc").read_bytes())]:
        if not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)
    return src


def compile_module(src, build, ort):
    # Follow the pinned Python extension's source list instead of registering
    # the unrelated games. GameSession.solve_endgame links four solver units.
    os.environ.update(BOARD_AI_ONNXRUNTIME_ROOT=str(ort), BOARD_AI_WITH_ONNX="1")
    with patch("setuptools.setup") as setup:
        runpy.run_path(str(src / "setup.py"))
    ext, = setup.call_args.kwargs["ext_modules"]
    sources = [Path(f).relative_to(src) for f in ext.sources]
    sources = [p for p in sources if p.parts[0] != "games" or p.parts[1] == "sevenwondersduel"]
    sources.remove(Path("heuristic/castlecombo_heuristic.cpp"))
    sources.extend(Path(f"games/carcassonne/carcassonne_{unit}.cpp")
                   for unit in ["state", "tiles", "rules", "endgame_solver"])
    includes = shlex.join(["-I" + i for i in [sysconfig.get_path("include"), *ext.include_dirs]])
    flags = shlex.join(["-D" + k + "=" + v for k, v in ext.define_macros])
    library = shlex.quote(str(ort / "lib" / RUNTIME))
    ninja = f"""rule compile
  command = clang++-17 -std=c++20 -O2 -DNDEBUG -fPIC -fvisibility=hidden {includes} {flags} -MMD -MF $out.d -c $in -o $out
  depfile = $out.d
  deps = gcc
  description = Compiling $out
rule link
  command = clang++-17 -shared -o $out $in {library} -Wl,-rpath,'$$ORIGIN'
  description = Linking $out
"""
    for path in sources:
        ninja += f"build {path}.o: compile {src / path}\n"
    ninja += "build dinoboard_engine.so: link " + " ".join(f"{s}.o" for s in sources) + "\n"
    (build / "build.ninja").write_text(ninja)
    subprocess.run(["ninja", "-j4", "dinoboard_engine.so"], cwd=build, check=True)


def install(inputs, output, ort):
    build = LOCAL_PLAY / "dino-build"
    build.mkdir(parents=True, exist_ok=True)
    src = prepare(inputs / "dino.tar.gz", build)
    manifest = json.loads((src / "models/manifest.json").read_text())
    models = [m for m in manifest["models"] if m["game"] == "sevenwondersduel" and m["role"] == "online"]
    if len(models) != 2:
        raise ValueError("expected policy and belief models")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary)
        for model in models:
            dest = Path(shutil.copyfile(inputs / "source" / model["path"], stage / Path(model["path"]).name))
            verify(dest, model["sha256"])
        compile_module(src, build, ort)
        shutil.copyfile(src / "LICENSE", stage / "LICENSE.DinoBoard")
        shutil.copyfile(ort / "LICENSE", stage / "LICENSE.onnxruntime")
        shutil.copyfile(ort / "ThirdPartyNotices.txt", stage / "ThirdPartyNotices.onnxruntime.txt")
        shutil.copyfile(ort / "lib" / RUNTIME, stage / RUNTIME)
        shutil.copyfile(build / "dinoboard_engine.so", stage / "dinoboard_engine.so")
        subprocess.run([sys.executable, "-c", "import dinoboard_engine as d; d.GameSession.local_replay"],
                       cwd=stage, check=True)
        output.mkdir(exist_ok=True)
        for path in stage.iterdir():
            path.chmod(0o444)
            path.replace(output / path.name)
    print(f"Installed DinoBoard {REVISION} in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="directory with dino.tar.gz and source/games/.../model")
    parser.add_argument("--ort", type=Path, default=Path("/opt/onnxruntime"))
    parser.add_argument("--output", type=Path, default=LOCAL_PLAY / "models/dinoboard")
    args = parser.parse_args()
    install(args.inputs.resolve(), args.output.resolve(), args.ort.resolve())
