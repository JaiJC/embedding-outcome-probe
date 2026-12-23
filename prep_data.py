"""Build the compact TCGA-LIHC multimodal table used by the demo.

Reads the raw cBioPortal datahub files (lihc_tcga) and writes data/tcga_lihc.npz.
The compact file ships in this repo, so you only need this script to rebuild it:

    python prep_data.py --raw /path/to/raw     # or let it download (needs internet)

Everything selected here is LABEL-FREE (variance / frequency only), so it cannot leak survival.
"""
import argparse, os, sys, urllib.request
import numpy as np, pandas as pd

BASE = "https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/lihc_tcga/"
FILES = ["data_clinical_patient.txt", "data_clinical_sample.txt", "data_mutations.txt",
         "data_cna.txt", "data_mrna_seq_v2_rsem_zscores_ref_all_samples.txt"]
STAGE = {"I": 1, "II": 2, "III": 3, "IV": 4}
NONSILENT = {"Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins",
             "Splice_Site", "In_Frame_Del", "In_Frame_Ins", "Translation_Start_Site", "Nonstop_Mutation"}
N_RNA, N_CNA, N_MUT = 2000, 300, 20


def stage_num(s):
    s = str(s).replace("Stage ", "").strip()
    for k in ("IV", "III", "II", "I"):
        if s.startswith(k):
            return STAGE[k]
    return np.nan


def main(raw, out):
    os.makedirs(raw, exist_ok=True)
    for f in FILES:
        p = os.path.join(raw, f)
        if not os.path.exists(p):
            print("downloading", f, file=sys.stderr)
            urllib.request.urlretrieve(BASE + f, p)
    cl = pd.read_csv(os.path.join(raw, "data_clinical_patient.txt"), sep="\t", comment="#")
    cl = cl.replace("[Not Available]", np.nan).replace("[Not Applicable]", np.nan)
    cl["time"] = pd.to_numeric(cl["OS_MONTHS"], errors="coerce")
    cl["event"] = cl["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    cl["age"] = pd.to_numeric(cl["AGE"], errors="coerce")
    cl["male"] = (cl["SEX"] == "Male").astype(float)
    cl["stage"] = cl["AJCC_PATHOLOGIC_TUMOR_STAGE"].map(stage_num)
    cl["grade"] = pd.to_numeric(cl["GRADE"].astype(str).str.extract(r"G(\d)")[0], errors="coerce")
    cl = cl[cl["time"] > 0].set_index("PATIENT_ID")

    rna = pd.read_csv(os.path.join(raw, "data_mrna_seq_v2_rsem_zscores_ref_all_samples.txt"), sep="\t", index_col=0)
    rna = rna.drop(columns=["Entrez_Gene_Id"]).groupby(level=0).first()
    cna = pd.read_csv(os.path.join(raw, "data_cna.txt"), sep="\t", index_col=0)
    cna = cna.drop(columns=["Entrez_Gene_Id"]).groupby(level=0).first()
    mut = pd.read_csv(os.path.join(raw, "data_mutations.txt"), sep="\t", usecols=[
        "Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode"], low_memory=False)

    pid = lambda cols: [c[:12] for c in cols]
    # keep primary tumour samples only (-01); drops matched-normal (-11) columns that would duplicate a patient
    rna = rna[[c for c in rna.columns if c.endswith("-01")]]
    cna = cna[[c for c in cna.columns if c.endswith("-01")]]
    rna.columns, cna.columns = pid(rna.columns), pid(cna.columns)
    assert not rna.columns.duplicated().any() and not cna.columns.duplicated().any()
    mut["pid"] = mut["Tumor_Sample_Barcode"].str[:12]
    ids = sorted(set(cl.index) & set(rna.columns) & set(cna.columns) & set(mut["pid"]))
    cl = cl.loc[ids]
    print("patients with all four modalities and OS:", len(ids), "events:", int(cl.event.sum()))

    ns = mut[mut["Variant_Classification"].isin(NONSILENT)]
    freq = ns.groupby("Hugo_Symbol")["pid"].nunique().sort_values(ascending=False)
    genes = list(freq.index[:N_MUT])
    M = np.zeros((len(ids), N_MUT), dtype=np.int8)
    idx = {p: i for i, p in enumerate(ids)}
    for g, p in ns[ns["Hugo_Symbol"].isin(genes)][["Hugo_Symbol", "pid"]].drop_duplicates().itertuples(index=False):
        if p in idx:
            M[idx[p], genes.index(g)] = 1
    tmb = np.log1p(ns.groupby("pid").size().reindex(ids).fillna(0).values)

    R = rna[ids].dropna(thresh=len(ids))
    R = R.loc[R.var(axis=1).sort_values(ascending=False).index[:N_RNA]]
    C = cna[ids].dropna(thresh=len(ids))
    C = C.loc[C.var(axis=1).sort_values(ascending=False).index[:N_CNA]]

    clin = cl[["age", "male", "stage", "grade"]].astype(float)
    clin = clin.fillna(clin.median())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(
        out, ids=np.array(ids), time=cl["time"].values.astype(float), event=cl["event"].values.astype(int),
        clin=clin.values.astype(np.float32), clin_cols=np.array(clin.columns),
        mut=M, mut_genes=np.array(genes), tmb=tmb.astype(np.float32),
        cna=C.T.values.astype(np.float32), cna_genes=np.array(C.index),
        rna=R.T.values.astype(np.float32), rna_genes=np.array(R.index))
    assert R.shape[1] == C.shape[1] == len(ids) == M.shape[0]
    print("wrote", out, f"{os.path.getsize(out)/1e6:.1f} MB; top mutated:", genes[:8])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="raw")
    ap.add_argument("--out", default="data/tcga_lihc.npz")
    a = ap.parse_args()
    main(a.raw, a.out)
