"""Second calculation of external point estimates from row-level numeric outputs."""

from collections import Counter
import csv
import sys

import numpy as np
from scipy.stats import rankdata

from ..s3a import check, save, sha256
from . import MODEL_HASH, REASONS, read
from .external import FOLDER, SOURCES


def verify_source(name):
    with np.load(FOLDER/(name+".npz")) as loaded:
        x = dict(loaded)
    table = read(FOLDER/(name+"-metrics.json"))
    index = read(FOLDER/(name+".json"))["index"]
    check(Counter(x["game"]) == {i:r["length"] for i,r in enumerate(index)}, "missing row")
    check(all(row["cluster"] == index[i - i%2]["cluster"] and row["seat"] == i%2
              for i,row in enumerate(index)) if name != "bc_holdout" else True, "missing seat pair")
    active = x["primary"] == 1
    check(np.all(active == ((x["leg"] == x["seat"]) | (x["leg"] == -1) | (name == "self"))),
          "wrong player subset")
    for i,row in enumerate(index):
        m = np.flatnonzero(x["game"]==i)
        n = len(m)
        check(np.array_equal(x["index"][m], np.arange(n)) and
              np.array_equal(x["last_global"][m], np.arange(n,0,-1)) and
              np.all(x["reason"][m] == REASONS.index(row["reason"])) and
              len(np.unique(x["z"][m]*(1-2*x["seat"][m]))) == 1, "outcome indexing")
        for p in (0,1):
            j = m[x["seat"][m]==p]
            check(np.array_equal(x["last_own"][j], np.arange(len(j),0,-1)), "last-k indexing")
    z = x["z"][active].astype(np.float64)
    for key in MODEL_HASH:
        v = x[key+"_value"][active].astype(np.float64)
        pred = (v+1)/2
        valid = z!=0
        ranks = rankdata(v[valid])
        wins, lost = int(sum(z>0)), int(sum(z<0))
        auc = (ranks[z[valid]>0].sum() - wins*(wins+1)/2) / (wins*lost)
        mse = np.mean((v-z)**2)
        bins = np.digitize(pred,np.arange(1,10)/10)
        ece = sum(abs((v-z)[bins==j].sum()) for j in range(10))/(2*len(v))
        expected = dict(value=v.mean(),mse=mse,r2=1-mse/z.var(),auc=auc,ece=ece,
                        bias=(v-z).mean(),sign_error=np.mean(np.sign(v)!=z))
        if name == "bc_holdout":
            expected.update({k:x[key+"_"+k].astype(float).mean() for k in ("top1","top3","nll")})
        for k,target in expected.items():
            check(abs(table["overall"]["models"][key][k]["point"] - target)<1e-9,
                  f"point estimate disagreement {name}/{key}/{k}")
    cells = table["cells"]
    for cell in cells:
        match = active & (x["age"] == cell["age"]) & (x["seat"] == cell["seat"]) & (
                x["reason"] == REASONS.index(cell["reason"]))
        check(match.sum()==cell["n"],"coverage of stratum")
        for key, metrics in cell["models"].items():
            val = x[key+"_value"][match].astype(float)
            check(abs(metrics["mse"]["point"]-np.mean((val-x["z"][match])**2))<1e-9,
                  "wrong strata")
    return table


def export(names, stem):
    path = FOLDER/(stem+".csv")
    stats = {}
    with path.open("w", newline="") as f:
        dst = csv.writer(f)
        dst.writerow(["origin","age","terminal","seat","games","groups","decisions","model",
                      "metric","estimate","lo95","hi95","valid_draws"])
        for name in names:
            table = verify_source(name)
            stats[name] = dict(cells=len(table["cells"]),
                               nonempty=sum(t["n"]>0 for t in table["cells"]),
                               games=table["metadata"]["games"], decisions=table["overall"]["n"])
            for cell in table["cells"]:
                group = [name] + [cell[k] for k in ("age","reason","seat","games","groups","n")]
                if not cell["n"]:
                    dst.writerow(group+[""]*6)
                for key,metrics in cell["models"].items():
                    for k,m in metrics.items():
                        dst.writerow(group+[key,k,m["point"],m["low"],m["high"],m["valid"]])
    save(FOLDER/(stem+".json"),dict(sha256=sha256(path),coverage=stats))
    print(stats)


if __name__ == "__main__":
    if sys.argv[1:] == ["self"]:
        export(["self"],"self-strata")
    else:
        export(SOURCES,"strata")
