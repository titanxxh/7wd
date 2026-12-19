"""Seal the input contract before collecting the independent pilot."""

import os
from pathlib import Path
import time

import pyspiel
import torch

from ..model import ACTIONS, INFORMATION, OBSERVATION
from ..ppo_growth import frozen
from ..rollouts import _ladder
from ..s3a import check, check_weights, save, sha256
from . import MODEL_HASH, PPO, ROOT, domains, exported, read, runtime
from .games import collect

SCHEMA = "781149a105b60c9179fd67ad07c884b2d5e1d5888481e36324d7a0ea5257eb81"
OLD_SCHEMA = "63e396b617e8857eb0893db68d4d7eb3562390c612550190be39090e057de265"


def contract():
    runtime()
    check((ROOT/"checks/before.json").exists(), "verify source archives first")
    manifest = Path("cpp/generated/schema_manifest.json")
    old = ROOT/"checks/corpus-schema.json"
    check(sha256(manifest) == SCHEMA and sha256(old) == OLD_SCHEMA, "schema checksum")
    a,b = read(manifest),read(old)
    check(a.keys() == b.keys() and {k for k in a if a[k]!=b[k]} == {"input_sha256","input_files"}
          and a["input_files"].keys()==b["input_files"].keys()
          and {k for k in a["input_files"] if a["input_files"][k]!=b["input_files"][k]}
          == {"local/php/BgaRuntime.php"}, "unexpected rule difference")
    check((a["schema_version"], a["action_count"]) == (1,4506), "unexpected schema")
    game = pyspiel.load_game("seven_wonders_duel")
    check((game.num_distinct_actions(),game.observation_tensor_size(),
           game.information_state_tensor_size()) == (ACTIONS,OBSERVATION,INFORMATION)
          == (4512,1236,18134), "action or projection shape")
    bots = (*_ladder.reply_opponent_hashes(), _ladder.strategist_hash())
    check(bots == ("a35b785804e78525","770259415840d80e","54278a74ffed0952"),
          "rule bot policy changed")
    for arm in ("control","senate"):
        lock = read(PPO/arm/"locked.json")
        gate = read(PPO/arm/"verified.json")
        check(lock["actor"] == MODEL_HASH[arm] == gate["actor"] and gate["verified"]
              and gate["report"] == sha256(PPO/arm/"result.json")
              and lock["update"] == 1417 and lock["next_seed"] == 2026125327520,
              "unverified read-only model")
    return dict(schema=SCHEMA, corpus_schema=OLD_SCHEMA, scope=domains(), models=MODEL_HASH, bots=bots,
                pyspiel=sha256(Path(pyspiel.__file__)), runner=sha256(Path(os.environ["DUEL_AI_RUNNER"])),
                torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                checksums={k:a[k] for k in ("material_sha256","action_sha256","wonder_contract_sha256")})


def pilot():
    start = time.monotonic()
    record = contract()
    net = frozen()
    for name in MODEL_HASH:
        actor = exported(name, "cpu")
        if name == "1289":
            check(len(list(net.parameters())) == 38, "wrong learner")
            check_weights(actor.state_dict(), {k:v.cpu() for k,v in net.state_dict().items()})
    save(ROOT/"checks/contract.json",record)
    print("verified",record["scope"]["new"],record["bots"],flush=True)
    file = ROOT/"games/pilot.jsonl.gz"
    outputs = [collect(net,"pilot",f) for f in (file,file.with_name("pilot-repeat.jsonl.gz"))]
    check(outputs[0] == outputs[1],"pilot is not reproducible")
    save(ROOT/"checks/pilot.json", dict(games=64, sha256=outputs[0], seconds=time.monotonic()-start))
    print("pilot", read(ROOT/"checks/pilot.json"))


if __name__ == "__main__":
    pilot()
