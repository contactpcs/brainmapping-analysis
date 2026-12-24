"""Build the load-test fixtures from your real recordings. Usage: EDF_DIR=/path/to/edfs [WORK=...] python mkfx.py
Writes WORK/fx: m_300s, l_900s, xl_1800s (real *_1.edf files joined end to end), real_182s, real_62s, empty.edf, corrupt.edf."""
import glob, os, shutil, sys
import mne
mne.set_log_level("ERROR")
D = os.environ.get("EDF_DIR") or sys.exit("set EDF_DIR to the folder with your .edf recordings")
FX = os.path.join(os.environ.get("WORK", os.path.expanduser("~/qeeg-loadtest")), "fx")
os.makedirs(FX, exist_ok=True)
files = sorted(glob.glob(os.path.join(D, "*.edf")))
long_files = sorted(f for f in files if f.endswith("_1.edf")) or files   # the longer recordings
short_files = sorted(f for f in files if f.endswith("_2.edf")) or files
raws = [mne.io.read_raw_edf(f, preload=True) for f in long_files]

def build(name, secs):
    parts, tot, i = [], 0, 0
    while tot < secs:
        r = raws[i % len(raws)].copy(); parts.append(r); tot += r.times[-1]; i += 1
    big = mne.concatenate_raws(parts); big.crop(0, secs)
    out = os.path.join(FX, name + ".edf"); big.export(out, fmt="edf", overwrite=True)
    print(name, round(big.times[-1]), "s", os.path.getsize(out) // 1024, "KB")

for n, s in [("m_300s", 300), ("l_900s", 900), ("xl_1800s", 1800)]:
    build(n, s)
shutil.copy(long_files[0], os.path.join(FX, "real_182s.edf"))
shutil.copy(short_files[0], os.path.join(FX, "real_62s.edf"))
open(os.path.join(FX, "empty.edf"), "wb").close()
with open(long_files[0], "rb") as src, open(os.path.join(FX, "corrupt.edf"), "wb") as dst:
    dst.write(src.read(4096))
print("fixtures in", FX)
