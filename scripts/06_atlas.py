"""Fig. 6 + data/: the Pareto atlas sweep. Writes data/atlas_axisym.{csv,h5}
with a SHA-256 manifest, prints the Pareto set, and plots C_F vs length."""
import argparse

from _common import plt, savefig, DATADIR
from nozzlemoc.atlas import atlas_axisym, pareto_front
from nozzlemoc.dataio import save_dataset

parser = argparse.ArgumentParser()
parser.add_argument("--full", action="store_true",
                    help="paper-quality resolution (slower)")
args = parser.parse_args()

if args.full:
    cfg = dict(Me_list=(2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0),
               gammas=(1.2, 1.4), n_mln=80, n_axis_ideal=400)
else:
    cfg = dict(Me_list=(2.0, 2.5, 3.0, 3.5), gammas=(1.4,),
               n_mln=40, n_axis_ideal=240)

df = atlas_axisym(**cfg)
written = save_dataset(df, "atlas_axisym", outdir=DATADIR, config=cfg)
print(f"\nwrote {written}")
print(df.to_string(index=False,
                   columns=["family", "gamma", "Me_design", "truncation",
                            "length", "cf_vac", "eta_div", "exit_M_rms"]))

pf = pareto_front(df)
print("\nPareto front (min length, max CF):")
print(pf.to_string(index=False,
                   columns=["family", "Me_design", "truncation", "length",
                            "cf_vac"]))

fig, ax = plt.subplots(figsize=(6, 4))
for fam, gr in df.groupby("family"):
    ax.scatter(gr["length"], gr["cf_vac"], s=22, label=fam)
ax.plot(pf["length"], pf["cf_vac"], "k--", lw=0.8, label="Pareto front")
ax.set_xlabel("nozzle length L / r_t")
ax.set_ylabel("vacuum C_F")
ax.set_title("Contour-family atlas: thrust vs length")
ax.legend(fontsize=7)
savefig(fig, "fig06_atlas_pareto.png")
