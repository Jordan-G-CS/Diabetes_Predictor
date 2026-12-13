import pandas as pd
import matplotlib.pyplot as plt

res_df = pd.read_csv("results/advi_diag_grid.csv").sort_values("alpha")

fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(res_df["alpha"], res_df["val_logloss"], marker="o", label="ADVI (diagonal)")
ax.axhline(res_df["val_baseline_logloss"].iloc[0], ls="--", color="gray",
           label="Predict train mean")

ax.set_xscale("log")
ax.set_xlabel(r"Prior variance $\alpha$ (feature weights)")
ax.set_ylabel("Validation log loss")
ax.legend()
fig.tight_layout()
fig.savefig("logloss_vs_alpha.pdf")
plt.show()