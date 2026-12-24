import mne, glob, os
mne.set_log_level("ERROR")
D=os.path.expanduser("~/Downloads/drive-download-20261224T072306Z-1-001")
S="/tmp/claude-1000/s/053495260609/scratchpad/fx"
ones=sorted(glob.glob(D+"/Subject*_1.edf"))
raws=[mne.io.read_raw_edf(f,preload=True) for f in ones]
def build(name, secs):
    parts=[]; tot=0; i=0
    while tot<secs:
        r=raws[i%len(raws)].copy(); parts.append(r); tot+=r.times[-1]; i+=1
    big=mne.concatenate_raws(parts); big.crop(0,secs)
    big.export(f"{S}/{name}.edf",fmt="edf",overwrite=True); print(name,round(big.times[-1]),os.path.getsize(f"{S}/{name}.edf")//1024,"KB")
for n,s in [("m_300s",300),("l_900s",900),("xl_1800s",1800)]: build(n,s)
