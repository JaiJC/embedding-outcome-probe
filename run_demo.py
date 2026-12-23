"""Run the full demo on real TCGA-LIHC data.

    python run_demo.py                       # modality ablation + leakage canary
    python run_demo.py --embeddings my.csv   # score YOUR embeddings with the same protocol

my.csv: first column patient_id (TCGA-xx-xxxx, see data/patient_ids.txt), remaining columns = embedding dims.
Embeddings must be computed from baseline (pre-outcome) data only.
"""
import argparse, json, time as _t
import numpy as np
import outcome_probe as sp


def load(path="data/tcga_lihc.npz"):
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def fmt(x):
    return "  n/a" if x is None or np.isnan(x) else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--boot", type=int, default=400)
    a = ap.parse_args()
    D = load()
    t, e = D["time"].astype(float), D["event"].astype(int)
    n = len(t)
    print(f"TCGA-LIHC: {n} patients, {e.sum()} deaths, median follow-up {np.median(t):.1f} mo")
    for h in sp.HORIZONS:
        print(f"  horizon {h:>2} mo: {int(((t<=h)&(e==1)).sum())} died, {int((t>h).sum())} alive past h, "
              f"{int(((t<=h)&(e==0)).sum())} censored before h (kept via IPCW, excluded from head training)")
    kw = dict(repeats=a.repeats)

    if a.embeddings:
        import pandas as pd
        df = pd.read_csv(a.embeddings, index_col=0)
        Z = df.reindex(D["ids"]).values
        if np.isnan(Z).any():
            raise SystemExit("missing patients in embeddings: need all ids in data/patient_ids.txt")
        res = sp.evaluate(sp.precomputed_embedder(Z), t, e, **kw)
        print("\nYour embeddings:", Z.shape[1], "dims")
        for h in sp.HORIZONS:
            lo, hi = sp.bootstrap_auc(t, e, res[h]["risk"], h, a.boot)
            print(f"  {h:>2} mo  AUC {fmt(res[h]['auc'])} [{lo:.3f}, {hi:.3f}]   Brier {fmt(res[h]['brier'])}")
        return

    M = {
        "clinical": sp.Modality("clinical", D["clin"]),
        "mutation": sp.Modality("mutation", np.hstack([D["mut"], D["tmb"][:, None]])),
        "copy-number": sp.Modality("copy-number", D["cna"], pca=10),
        "RNA-seq": sp.Modality("RNA-seq", D["rna"], pca=10),
        "noise (null ref.)": sp.Modality("noise", np.random.default_rng(7).normal(size=(n, 10))),
    }
    combos = {
        "noise (null ref.)": ["noise (null ref.)"],
        "clinical": ["clinical"], "mutation": ["mutation"], "copy-number": ["copy-number"], "RNA-seq": ["RNA-seq"],
        "clinical+mutation": ["clinical", "mutation"], "clinical+RNA-seq": ["clinical", "RNA-seq"],
        "fused (all four)": ["clinical", "mutation", "copy-number", "RNA-seq"],
    }
    R, t0 = {}, _t.time()
    for name, parts in combos.items():
        R[name] = sp.evaluate(sp.build_embedder([M[p] for p in parts]), t, e, **kw)
    print(f"\n[1] Modality ablation: out-of-fold Uno IPCW AUC, 95% bootstrap CI  ({_t.time()-t0:.0f}s)")
    print(f"{'embedding':<22}" + "".join(f"{f'{h} mo':>22}" for h in sp.HORIZONS))
    out = {}
    for name in combos:
        row = f"{name:<22}"
        out[name] = {}
        for h in sp.HORIZONS:
            lo, hi = sp.bootstrap_auc(t, e, R[name][h]["risk"], h, a.boot)
            row += f"{R[name][h]['auc']:>9.3f} [{lo:.2f},{hi:.2f}]  "
            out[name][h] = dict(auc=R[name][h]["auc"], lo=lo, hi=hi, brier=R[name][h]["brier"])
        print(row)
    fused = sp.build_embedder([M[p] for p in combos["fused (all four)"]])
    print("\n    Paired difference vs clinical-only (same bootstrap resamples):")
    for name in ("clinical+mutation", "clinical+RNA-seq", "fused (all four)"):
        row = f"    {name:<20}"
        for h in sp.HORIZONS:
            d, lo, hi = sp.paired_bootstrap(t, e, R[name][h]["risk"], R["clinical"][h]["risk"], h, a.boot)
            flag = "*" if lo > 0 or hi < 0 else " "
            row += f"  {d:+.3f} [{lo:+.2f},{hi:+.2f}]{flag}"
        print(row)
    print("    (* = paired CI excludes 0)")

    # ---- leakage canary -------------------------------------------------------------------
    h, K = 24, 5
    perms = [np.random.default_rng(100 + i).permutation(n) for i in range(K)]  # survival shuffled across patients
    print(f"\n[2] Leakage canary at {h} mo. Pipeline: pick top-10 of {D['rna'].shape[1]} RNA genes, then cross-validate.")
    print(f"    Shuffled rows = mean of {K} permutations of (time, event) across patients: no real signal exists.")

    def pipe(tt, ee, leaky):
        if leaky:
            return sp.leaky_selection_auc(D["rna"], tt, ee, h, repeats=a.repeats)
        return sp.uno_auc(tt, ee, sp.oof_risk(sp.honest_selection_embedder(D["rna"], tt, ee, h), tt, ee, h, repeats=a.repeats), h)

    canary = {}
    for label, leaky in (("selection INSIDE folds (correct)", False), ("selection on ALL patients (leaky)", True)):
        real = pipe(t, e, leaky)
        shuf = float(np.mean([pipe(t[p], e[p], leaky) for p in perms]))
        canary[label] = dict(real=real, shuffled=shuf)
        print(f"    {label:<36} real labels AUC {real:.3f}    shuffled labels AUC {shuf:.3f}")
    fz = float(np.mean([sp.uno_auc(t[p], e[p], sp.oof_risk(fused, t[p], e[p], h, repeats=a.repeats), h) for p in perms]))
    canary["fused pipeline, shuffled"] = fz
    print(f"    fused pipeline from [1], shuffled labels AUC {fz:.3f}   (null reference: a no-signal pipeline sits at or slightly below 0.5)")

    json.dump({"ablation": out, "canary": canary, "n": int(n), "deaths": int(e.sum())}, open("results.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
