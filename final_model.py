
# %% Cell 1: packages

# no optimization solver

import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

# %% Cell 2: parameters

HERE    = os.path.dirname(os.path.abspath(__file__))
GRID_DIR = os.path.join(HERE, "synthetic_PJM_grid")
DATA_DIR = os.path.join(HERE, "addl_data")   # upgrade_costs.csv lives here

TAU        = 0.05 # DFAX contribution cutoff
ISLAND_TOL = 1e-6 # LODF denominator: if smaller than this the branch is an islanding branch
TIE_TOL    = 1e-9 # relative slack for "equal s_j/W_j" as some projects may tie

# case of PJM grid studied
SIDE    = "internal" # only branches internal to PJM
LOAD_SCALE = 2.0 # PJM-internal load x2, a summer peak by PJM's load/capacity ratio
INTERCHANGE = 1427.0 # PJM net export, MW: 2026 summer peak case RTO net interchange.
KV_MON  = 100 # lines above this KV are monitored for upgrade requirements (PJM manual 14B)
KV_CONT = 100 # lines above this KV are considered in N-1 contingency cases (PJM manual 14B)

# proxy for transmission costs COST_MULT
COST_MULT = 40.0


# %% Cell 3: resource class + EEFORd
# Average EEFORds for classes based on https://www.pjm.com/-/media/DotCom/committees-groups/committees/teac/2024/20240206/20240206-item-14---2024-rtep-assumption-update.ashx

eeford = {
    "fossil_steam":       0.1165,
    "diesel":             0.1184,
    "nuclear":            0.0126,
    "combined_cycle":     0.0418,
    "combustion_turbine": 0.0600,
    "hydro":              0.0783,
    "pumped_storage":     0.0480,
    "wind":               0.0000,
    "solar":              0.0000,
    "battery":            0.0500
}

# Using EIA fuel_type and prime_mover to determine EEFORd for synthetic generators
# 1st try prime_mover, then fallback fuel_class
prime_mover_class = {
    "PV": "solar",              "WT": "wind",
    "BA": "battery",            "FW": "battery",
    "HY": "hydro",              "PS": "pumped_storage",
    "CC": "combined_cycle",     "CA": "combined_cycle",
    "CS": "combined_cycle",     "GT": "combustion_turbine",
    "CT": "combustion_turbine", "IC": "combustion_turbine",
    "FC": "combustion_turbine", "ST": "fossil_steam",
}
fuel_class = {
    "nuclear": "nuclear",      "coal":    "fossil_steam",
    "oil":     "fossil_steam", "gas":     "combined_cycle",
    "diesel":  "diesel",       "solar":   "solar",
    "wind":    "wind",         "battery": "battery",
    "hydro":   "hydro",        "biomass": "fossil_steam",
    "waste":   "fossil_steam", "biogas":  "combustion_turbine",
    "waste_heat": "fossil_steam", "gas_turbine": "combustion_turbine",
    "hvdc":    "hvdc",
}


def _str(v):
    """Missing-safe string: pandas hands back NaN for empty CSV cells."""
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)


def resource_class(fuel, prime_mover):
    # assigns resource classes to generators in the synthetic grid data
    f = _str(fuel).split(";")[0]
    p = _str(prime_mover)
    if f == "nuclear":
        return "nuclear"
    if p in prime_mover_class:
        return prime_mover_class[p]
    return fuel_class.get(f, "fossil_steam")


def as_bool(col):
    # normalizing True/False labeling in csvs as booleans
    if col.dtype == bool:
        return col.to_numpy()
    return col.astype(str).str.strip().str.upper().eq("TRUE").to_numpy()

# for reporting dollars correctly in 40x cost scenario (AI help)
def dollars(v):
    """Every dollar figure reported, scaled into the COST_MULT x cost world.
    The run itself divides W_j by COST_MULT and leaves c_v alone, so internal
    shares and upgrade costs are in real dollars while W_j is deflated. One
    multiply puts all of them on the same footing: costs and payments become
    COST_MULT x, and W_j comes back to the bid it was built from. Printouts and
    saved CSVs both go through this, so they agree. Ratios such as s_j/W_j are
    scale-free and so are left as computed."""
    return np.asarray(v, dtype=float) * COST_MULT


# %% Cell 4: loading grid data

print("=" * 78)
print("LOADING " + GRID_DIR)
print("=" * 78)

raw_bus    = pd.read_csv(os.path.join(GRID_DIR, "buses.csv"))
raw_branch = pd.read_csv(os.path.join(GRID_DIR, "branches.csv"))
raw_gen    = pd.read_csv(os.path.join(GRID_DIR, "gens.csv"))
raw_load   = pd.read_csv(os.path.join(GRID_DIR, "loads.csv"))
raw_queue  = pd.read_csv(os.path.join(GRID_DIR, "interconnection.csv"))
raw_bids   = pd.read_csv(os.path.join(DATA_DIR, "bids.csv"))

# buses (some rows empty so need bidx)
nbus     = len(raw_bus)
bus_id   = raw_bus["bus_id"].to_numpy()
bus_kv   = raw_bus["base_kv"].to_numpy(dtype=float)
bidx     = {int(b): n for n, b in enumerate(bus_id)}
bus_pjm  = as_bool(raw_bus["in_pjm"]) # bus sits inside PJM

# branches
nline    = len(raw_branch)
br_id    = raw_branch["branch_id"].to_numpy()
br_fr    = np.array([bidx[int(v)] for v in raw_branch["f_bus"]])
br_to    = np.array([bidx[int(v)] for v in raw_branch["t_bus"]])
br_x     = raw_branch["br_x"].to_numpy(dtype=float) # reactance
br_r     = raw_branch["rate_a_mw"].to_numpy(dtype=float) # base case line rating
br_remer = raw_branch["rate_b_mw"].to_numpy(dtype=float) # emergency line rating
br_len   = np.nan_to_num(raw_branch["length_km"].to_numpy(dtype=float)) # line length, km
br_xfmr  = as_bool(raw_branch["transformer"]) # transformer or not
br_rad   = as_bool(raw_branch["is_radial"]) # an island line
br_side  = raw_branch["pjm_side"].astype(str).to_numpy() #"internal" if so
beta     = 1.0 / br_x # susceptance, 1/x
# branch's voltage class = lower of the two terminal voltages
br_kv    = np.minimum(bus_kv[br_fr], bus_kv[br_to])

# costs (taken from MISO data)
# https://cdn.misoenergy.org/20260311%20PSC%20Item%2004%20MISO%20Transmission%20Cost%20Estimation%20Guide%20for%20MTEP26_Draft744888.pdf

KM_PER_MILE = 1.609344

# line upgrade costs
# dividing $/km by median MW of lines with that voltage in the PJM region (rough proxy)
raw_upg = pd.read_csv(os.path.join(DATA_DIR, "upgrade_costs.csv"),
                      encoding="utf-8-sig")
avg = raw_upg.loc[raw_upg.iloc[:, 0].astype(str).str.startswith("Average")]
avg = avg.iloc[0]
upg_mm_per_mile = {}
for col in raw_upg.columns:
    c = str(col).strip()
    if not c.endswith("kV"):
        continue
    v = pd.to_numeric(avg[col], errors="coerce")
    if pd.notna(v):
        upg_mm_per_mile[float(c[:-2].strip())] = float(v)

upg_per_mwkm = []
for v in sorted(upg_mm_per_mile, reverse=True):
    in_class = br_r[(br_kv == v) & (br_r > 0)]
    if len(in_class) == 0:
        continue
    mw_ref = float(np.median(in_class))
    upg_per_mwkm.append((v, upg_mm_per_mile[v] * 1e6 / KM_PER_MILE / mw_ref))
upg_per_mwkm.append((0.0, upg_per_mwkm[-1][1]))

br_cmw = np.array([
    br_len[l] *
    next(v for thresh, v in upg_per_mwkm if br_kv[l] >= thresh)
    for l in range(nline)
])

# transformers costs, assumed $/MVA = $/MW upgrade, from MISO MTEP26 Table 2.3-7
raw_xupg = pd.read_csv(os.path.join(DATA_DIR, "transformer_upgrade_costs.csv"),
                       header=None, encoding="utf-8-sig")
_hd = int(raw_xupg.index[raw_xupg[1].astype(str).str.strip() == "Voltage class"][0])
xupg_kv = np.array([float(str(c).replace("kV", "").strip())
                    for c in raw_xupg.iloc[_hd, 2:].dropna()])
xupg = np.array([[float(str(v).replace("$", "").replace(",", "").strip())
                  for v in raw_xupg.iloc[_hd + 1 + r, 2:2 + len(xupg_kv)]]
                 for r in range(len(xupg_kv))])
# each bus to its closest tabulated class: the grid's 100 and 120 kV buses -> 115 kV
kv_slot = np.argmin(np.abs(bus_kv[:, None] - xupg_kv[None, :]), axis=1)
xfmr0 = br_xfmr & (br_len == 0)
br_cmw[xfmr0] = xupg[kv_slot[br_fr[xfmr0]], kv_slot[br_to[xfmr0]]]

# load
dn0 = np.zeros(nbus) # nodal load as given, before any peak scaling
lb = raw_load["load_bus"].to_numpy()
lp = raw_load["pd_mw"].to_numpy(dtype=float)
ls = raw_load["status"].to_numpy()
for r in range(len(raw_load)):
    if ls[r] != 1: # if the load is not active, skip it
        continue
    dn0[bidx[int(lb[r])]] += lp[r]  # add the load to the bus demand array

# willingness to pay bids
bid_j = {str(k).strip(): float(v) for k, v in
         zip(raw_bids["Project ID"], raw_bids["Bid"])}

# naming convention for existing units and interconnection queue projects
# existing generators and their classification
ex_class = [resource_class(raw_gen["fuel_type"].iloc[g], raw_gen["prime_mover"].iloc[g])
            for g in range(len(raw_gen))]
ex_name = [f"E{raw_gen['gen_id'].iloc[g]}_{ex_class[g][:3]}@{raw_gen['gen_bus'].iloc[g]}"
           for g in range(len(raw_gen))]

# interconnection queue projects
q_all_class = [resource_class(raw_queue["fuel_type"].iloc[j], None)
                for j in range(len(raw_queue))]
qkeep = [j for j in range(len(raw_queue)) if raw_queue["pmax_mw"].iloc[j] > 0]
# keep projects with P_j > 0, dropping any with zero requested injection
qdrop_zero = len(raw_queue) - len(qkeep)
q_class = [q_all_class[j] for j in qkeep]
q_name = [_str(raw_queue["name"].iloc[j]) or f"Q{raw_queue['gen_id'].iloc[j]}"
          for j in qkeep] # queue project names
q_pid = [n.split()[0] for n in q_name] # "AG1-346 Mount Jackson DP 115 kV" -> "AG1-346"

# all generators
u_name  = np.array(ex_name + q_name, dtype=object) # rename all based on convention
u_bus   = np.array([bidx[int(v)] for v in raw_gen["gen_bus"]] +
                   [bidx[int(raw_queue["gen_bus"].iloc[j])] for j in qkeep])
# bus indices for each unit, mapping from raw bus numbers to internal bus index
u_class = np.array(ex_class + q_class, dtype=object)
u_pmax  = np.concatenate([raw_gen["pmax_mw"].to_numpy(dtype=float),
                          raw_queue["pmax_mw"].to_numpy(dtype=float)[qkeep]])
# pmax for existing projects and Pj requested interconnection for study projects
u_queued = np.concatenate([np.zeros(len(raw_gen), bool), np.ones(len(qkeep), bool)])
# set of generators that are queued

# number of generators TOTAL
nunit = len(u_name)
gidx = np.flatnonzero(~u_queued) # existing units
jidx = np.flatnonzero(u_queued) # study projects
nj = len(jidx) # number of study projects in the interconnection queue
jpos = np.full(nunit, -1, dtype=int) # queue position --> critical for procedure down the line!
jpos[jidx] = np.arange(nj)

u_q = np.zeros(nunit, dtype=int)
u_q[jidx] = np.arange(1, nj + 1) # assign queue positions to study projects, 1-based index
u_e = np.array([0.0 if u_queued[u] else eeford[u_class[u]] for u in range(nunit)]) # eefords

# SCALING OF WTP BIDS
# W_j = 10 * Bid (the bid is a 10% deposit): s_j <= W_j compares what project
# would need to pay against advancing to next study phase (0.1*s_j)
u_w = np.concatenate([np.zeros(len(raw_gen)),                      # W_j $
                      np.array([10.0 * bid_j.get(p, 0.0) for p in q_pid])]) / COST_MULT

# load scaling to a summer peak with a target interchange.
# PJM load is scaled by LOAD_SCALE to peak, external generators held at original pg_mw
# from the existing dispatch case, and external load scaled up to get to net export assumed
u_pjm = bus_pjm[u_bus] # unit sits inside PJM
cap = u_pmax * (1.0 - u_e) # derated
g_in, g_ex = gidx[u_pjm[gidx]], gidx[~u_pjm[gidx]] # generators inside and outside PJM
pg_ex = raw_gen["pg_mw"].to_numpy(dtype=float)[g_ex] # external generator o.g. outputs
k_ext = (pg_ex.sum() + INTERCHANGE) / dn0[~bus_pjm].sum() # scaling factor for external load
dn = dn0 * np.where(bus_pjm, LOAD_SCALE, k_ext) # scale appropriately (internal = by load scale,  external = by k_ext)

# PRINTOUTS
print(f"buses {nbus} | branches {nline} "
      f"({int(br_xfmr.sum())} transformers, {int(br_rad.sum())} radial)")
print(f"existing units {len(gidx)}, PMAX {u_pmax[gidx].sum():.0f} MW | "
      f"queue {nj} of {len(raw_queue)} rows, {u_pmax[jidx].sum():.0f} MW requested")
if qdrop_zero:
    print(f"  dropped {qdrop_zero} queue rows with P_j = 0 MW")
_nobid = sum(p not in bid_j for p in q_pid)
print(f"W_j = 10 x Bid from addl_data/bids.csv: {nj - _nobid} of {nj} projects "
      f"matched by project ID" + (f", {_nobid} with no bid row get W_j = 0"
                                  if _nobid else ""))
print(f"total load {dn.sum():.0f} MW at {int((dn > 0).sum())} buses "
      f"({dn[bus_pjm].sum():.0f} MW inside PJM at LOAD_SCALE = {LOAD_SCALE:g}, "
      f"{dn[~bus_pjm].sum():.0f} MW outside at k_ext = {k_ext:.4f})")
print(f"  k_ext holds external generation at its original {pg_ex.sum():.0f} MW and "
      f"lets the external area draw PJM's {INTERCHANGE:.0f} MW net export")
print("\nupgrade cost c_v from addl_data/upgrade_costs.csv "
      "(MISO MTEP26, $MM/mile), per MW added over each class's "
      "median rate_a:" + (f" c_v is shown at COST_MULT = {COST_MULT:g} times the "
                          f"guide, the $MM/mile column as published."
                          if COST_MULT != 1.0 else ""))
for _v, _c in upg_per_mwkm[:-1]:
    print(f"  {_v:5.0f} kV  ${upg_mm_per_mile[_v]:.3f}MM/mile  "
          f"MW_ref {np.median(br_r[(br_kv == _v) & (br_r > 0)]):7.0f} MW  "
          f"-> c_v ${dollars(_c):8.0f}/MW-km")
print(f"  below {upg_per_mwkm[-2][0]:.0f} kV priced at that class "
      f"({int(((br_kv < upg_per_mwkm[-2][0]) & (br_len > 0)).sum())} branches)")

_cl = br_cmw[br_cmw > 0]
_cx = br_cmw[xfmr0]
print(f"\ntransformer upgrade cost from addl_data/transformer_upgrade_costs.csv "
      f"(MISO MTEP26 Table 2.3-7, $/MVA read as $/MW), for the "
      f"{int(xfmr0.sum())} transformers with length_km = 0:")
print(f"  by terminal kV pair: min ${dollars(_cx.min())/1e3:.1f}k  "
      f"median ${dollars(np.median(_cx))/1e3:.1f}k  "
      f"max ${dollars(_cx.max())/1e3:.1f}k per MW added "
      f"({int((br_xfmr & (br_len > 0)).sum())} transformers have a length and "
      f"stay on the per-km formula)")
print(f"  c_v l, per branch  : min ${dollars(_cl.min())/1e3:.1f}k  "
      f"median ${dollars(np.median(_cl))/1e3:.0f}k  "
      f"max ${dollars(_cl.max())/1e6:.1f}M per MW added "
      f"({len(_cl)} of {nline} branches costed; "
      f"{int((br_cmw == 0).sum())} still cost 0)")

print("\nqueue by class:")
_qc = (pd.DataFrame({"class": u_class[jidx], "P_j": u_pmax[jidx],
                     "W_j": dollars(u_w[jidx])})
       .groupby("class", sort=False)
       .agg(n=("P_j", "size"), MW=("P_j", "sum"), W_M=("W_j", lambda w: w.sum() / 1e6))
       .sort_values("MW", ascending=False).reset_index())
print(_qc.to_string(index=False))


# %% Cell 5: PTDF

# A: nline x nbus, +1 at the from-bus, -1 at the to-bus
rows = np.concatenate([np.arange(nline), np.arange(nline)])
cols = np.concatenate([br_fr, br_to])
vals = np.concatenate([np.ones(nline), -np.ones(nline)])
ainc = sp.csr_matrix((vals, (rows, cols)), shape=(nline, nbus)) # used recommended package
bbus = (ainc.T @ sp.diags(beta) @ ainc).tocsc()

ref_bus = 0
t = time.time()
keepb = np.setdiff1d(np.arange(nbus), [ref_bus]) # buses other than the slack
btilde = np.asarray(bbus[keepb, :][:, keepb].todense())
binv = np.zeros((nbus, nbus))
binv[np.ix_(keepb, keepb)] = np.linalg.inv(btilde)
del btilde # large in memory
ptdf = beta[:, None] * (binv[br_fr, :] - binv[br_to, :])
del binv # large in memory

# %% Cell 6: I, K, LODF

# I: monitored branches
mon = np.flatnonzero((br_side == SIDE) & (br_kv >= KV_MON))
kcand = np.flatnonzero((br_side == SIDE) & (br_kv >= KV_CONT)) # contingency candidates, K

# LODF numerator and denominator for every branch i at once
pkd = ptdf[:, br_fr[kcand]] - ptdf[:, br_to[kcand]]
denom = 1.0 - pkd[kcand, np.arange(len(kcand))]

# K: contingency branches
keepc = np.flatnonzero(denom > ISLAND_TOL) # those with 0 denominator are islanding outages
kout  = kcand[keepc] # branch indices to keep in K

# PRINTOUT
print(f"monitored I: {len(mon)} branches ({SIDE}, >= {KV_MON:.0f} kV)")
print(f"contingencies K: {len(kout)} of {len(kcand)} candidates "
      f"({SIDE}, >= {KV_CONT:.0f} kV); {len(kcand) - len(kout)} bridges excluded")
_nxf = int(((br_side == SIDE) & (br_kv >= KV_CONT) & br_xfmr).sum())
print(f"  {_nxf} of those candidates are transformers")
_nrad = int(br_rad[kcand].sum())
print(f"  cross-check: branches.csv flags {_nrad} of those candidates is_radial -> "
      + ("agrees with the LODF denominator test" if _nrad == len(kcand) - len(kout)
         else "DISAGREES with the denominator test"))
nfg = len(mon) * (len(kout) + 1) - len(np.intersect1d(mon, kout))
print(f"flowgates |I| x (|K|+1): {nfg} (never materialized; see Cell 8)")

# LODF[i,k] for i in I and k in K only
lodf = pkd[np.ix_(mon, keepc)] / denom[keepc][None, :] # keeps only i, k pairs of interest
# below: manually set LODF[k,k] = -1 for the diagonal entries
_kpos = {int(kout[c]): c for c in range(len(kout))}
for _ii, _i in enumerate(mon):
    _ci = _kpos.get(int(_i))
    if _ci is not None:
        lodf[_ii, _ci] = -1.0 


# %% Cell 7: starting dispatch: uniformly scaled
# Existing INTERNAL units scaled uniformly to meet load derated by EEFORd
# Study projects start offline

p0 = np.zeros(nunit) # initialize starting dispatch vector; study projects stay offline
p0[g_ex] = pg_ex # external units keep their original output
# residual, so generation meets load exactly; equals (PJM load + INTERCHANGE) by k_ext
lam_in = (dn.sum() - p0[g_ex].sum()) / cap[g_in].sum()
p0[g_in] = lam_in * cap[g_in]
assert abs(p0[g_in].sum() - (dn[bus_pjm].sum() + INTERCHANGE)) < 1e-6 * dn.sum() # bus_pjm = only internal PJM units


# PRINTOUT
print(f"\nstarting dispatch: lambda = {lam_in:.4f} inside PJM of "
      f"{cap[g_in].sum():.0f} MW derated capability; outside PJM held at original "
      f"pg_mw ({p0[g_ex].sum():.0f} MW gen vs {dn[~bus_pjm].sum():.0f} MW load)")
print(f"  sum P^0 = {p0.sum():.0f} MW vs load {dn.sum():.0f} MW | "
      f"PJM generates {p0[g_in].sum():.0f} MW against {dn[bus_pjm].sum():.0f} MW of "
      f"load, so it exports {p0[g_in].sum() - dn[bus_pjm].sum():.0f} MW "
      f"(target {INTERCHANGE:.0f} MW)")
if lam_in > 1.0:
    print(f"  WARNING: lambda inside PJM is {lam_in:.3f} > 1: PJM units are dispatched "
          f"above their derated capability to serve LOAD_SCALE = {LOAD_SCALE:g}")

# %% Cell 8: Precomputed values: base flows, DFAX, D, screen

pj     = u_pmax[jidx]          # P_j, requested MW, indexed by position in J
wj     = u_w[jidx]             # W_j
qj     = u_q[jidx]             # q_j, the filing order
namej  = u_name[jidx]
classj = u_class[jidx]
busj   = u_bus[jidx]
allj   = np.ones(nj, dtype=bool) # all study projects are initially considered for admission

# Base flows from the scaled dispatch
inj0 = -dn.copy()
np.add.at(inj0, u_bus, p0)
f0 = ptdf @ inj0                                   # F^0_i, eq. (4)

# PRINTOUT
print(f"base flows F^0 from the lambda-scaled dispatch: "
      f"max |F^0| {np.abs(f0).max():.0f} MW")
_util = np.abs(f0[mon]) / br_r[mon]
print(f"  monitored-branch utilization at P^0: median {np.median(_util):.2f}, "
      f"p90 {np.quantile(_util, 0.9):.2f}, max {_util.max():.2f} of R")

# dfax for each line, computed as the difference between the project's bus column
# in the PTDF matrix and the alpha-weighted average over the dispatchable buses (sink)
_t = time.time()
alpha = np.zeros(nbus) # dfax is based on offset of existing generation-weighted sink
# sinks are online PJM-internal generation only
np.add.at(alpha, u_bus[g_in], p0[g_in] / p0[g_in].sum())
sink = ptdf @ alpha
dfax_line = ptdf[:, u_bus[jidx]] - sink[:, None]
t_dfax = time.time() - _t


# SCREENING PASS for every flowgate f = (i,k)
_t = time.time()
fg_nm, fg_nk = len(mon), len(kout)
# contiguous arrays for efficient vectorized operations (asked AI to make more efficient)
dfax_mon = np.ascontiguousarray(dfax_line[mon, :].T)
dfax_k   = np.ascontiguousarray(dfax_line[kout, :].T)
f0_mon, f0_k = f0[mon], f0[kout]
rate_n, rate_e = br_r[mon], br_remer[mon]  # normal and emergency ratings
kpos = {int(bb): c for c, bb in enumerate(kout)} # mapping contingency bus to contingency column index

# fi is admitted flowgate indices
# fk is corresponding contingency index for each admitted flowgate
# fflow is the flow value for each admitted flowgate
# fsig is the sign of the flow for each admitted flowgate
# frik is the normal rating for each admitted flowgate
# frp is the effective rate (max of normal rating and absolute flow) for each admitted flowgate
# fproj is the list of project indices contributing to the flowgate
# fimp is the list of signed impacts of those projects on the flowgate
fi, fk, fflow, fsig, frik, frp = [], [], [], [], [], []
fproj, fimp = [], []

for ii in range(fg_nm):
    fg_i_ = int(mon[ii]) # flowgate identifier
    fg_a = dfax_mon[:, ii] # DFAX_{i,.} for the current flowgate i

    # k = 0 case
    flow = f0_mon[ii]
    sg = -1.0 if flow < -1e-9 else 1.0 # sign
    rate_ik = rate_n[ii]
    fg_d = fg_a * (np.abs(fg_a) >= TAU) * pj # D_{f,j} = DFAX_{f,j} P_j 1[|DFAX_{f,j}| >= tau]
    rprime = max(rate_ik, abs(flow)) # R'_f = max(R_{i,k}, |F_f|)
    dminus = float(np.minimum(fg_d, 0.0).sum()) # D^-_f = sum_j min(D_{f,j}, 0)
    dplus  = float(np.maximum(fg_d, 0.0).sum()) # D^+_f = sum_j max(D_{f,j}, 0)
    if max(flow + dplus, -(flow + dminus)) > rprime: # if this flowgate is overloaded
        # record this flowgate as overloadable
        fi.append(fg_i_); fk.append(-1)
        fflow.append(float(flow)); fsig.append(float(sg))
        frik.append(float(rate_ik)); frp.append(float(rprime))
        tsel = np.flatnonzero(np.abs(fg_a) >= TAU)
        fproj.append(tsel)
        fimp.append(fg_a[tsel] * pj[tsel])

    # k >= 1
    lrow  = lodf[ii]
    flowk = f0_mon[ii] + lrow * f0_k # F_f = F^0_i + LODF_{i,k} F^0_k
    sgk   = np.where(flowk < -1e-9, -1.0, 1.0) # sign of flow
    rate_ik = rate_e[ii]
    vfg = fg_a[:, None] + lrow[None, :] * dfax_k # DFAX_{f,j} = DFAX_{i,j} + LODF_{i,k} DFAX_{k,j}
    dimp_f = vfg * (np.abs(vfg) >= TAU) * pj[:, None]  # D_{f,j} = DFAX_{f,j} P_j 1[|DFAX_{f,j}| >= tau]
    dplus  = np.maximum(dimp_f, 0.0).sum(axis=0) # D^+_f = sum_j max(D_{f,j}, 0)
    dminus = np.minimum(dimp_f, 0.0).sum(axis=0) # D^-_f = sum_j min(D_{f,j}, 0)
    rprime = np.maximum(rate_ik, np.abs(flowk)) # R'_f = max(R_{i,k}, |F_f|)
    keepf = np.maximum(flowk + dplus, -(flowk + dminus)) > rprime # keep only flowgates that can ever overload
    ci_self = kpos.get(fg_i_) # index of current flowgate in kout array
    if ci_self is not None: # i = k, don't keep
        keepf[ci_self] = False
    for ci in np.flatnonzero(keepf):
        # record this flowgate as overloadable
        fi.append(fg_i_); fk.append(int(kout[ci]))
        fflow.append(float(flowk[ci])); fsig.append(float(sgk[ci]))
        frik.append(float(rate_ik)); frp.append(float(rprime[ci]))
        vcol = vfg[:, ci]
        tsel = np.flatnonzero(np.abs(vcol) >= TAU)
        fproj.append(tsel)
        fimp.append(vcol[tsel] * pj[tsel])

# return dictionary of potentially overloadable flowagtes
sc = dict(i=np.array(fi, dtype=int), k=np.array(fk, dtype=int),
          flow=np.array(fflow), sigma=np.array(fsig),
          rik=np.array(frik), rprime=np.array(frp),
          proj=fproj, imp=fimp,
          nenum=fg_nm * (fg_nk + 1) - len(np.intersect1d(mon, kout)))
t_scr = time.time() - _t

# screened flowgate set only (updating indices)
nscr = len(sc["i"])
fg_i, fg_k = sc["i"], sc["k"]
ff, sig, rik, rp = sc["flow"], sc["sigma"], sc["rik"], sc["rprime"]
dimp = np.zeros((nscr, nj)) # D matrix for screened flowgates only
for f in range(nscr):
    dimp[f, sc["proj"][f]] = sc["imp"][f]
scr_lines = np.unique(fg_i)
scr_of_line = {int(i): np.flatnonzero(fg_i == i) for i in scr_lines}
nslack = int((rp > rik + 1e-9).sum()) # screened flowgates over R_{i,k} at baseline

# PRINTOUT
print(f"\nDFAX: {nj} PTDF columns in {t_dfax:.2f}s | screen: {sc['nenum']} flowgates "
      f"enumerated in {t_scr:.2f}s")
print(f"screen F^scr: {nscr} of {sc['nenum']} flowgates can ever overload, "
      f"on {len(scr_lines)} of {len(mon)} monitored branches")
_nnz = int((dimp != 0).sum())
_npos = int((sig[:, None] * dimp > 0).sum())
_nneg = int((sig[:, None] * dimp < 0).sum())
print(f"impact matrix D: {_nnz} nonzeros over the kept flowgates "
      f"({0.0 if nscr == 0 else _nnz/nscr:.1f} projects per flowgate); "
      f"{_npos} add flow in the base direction, {_nneg} relieve it")
_nxo = int((br_cmw[scr_lines] == 0).sum()) if nscr else 0
if _nxo:
    print(f"  WARNING: {_nxo} of the {len(scr_lines)} screened branches carry "
          f"c_v l = 0 (no length and not a transformer, so nothing prices them), so "
          f"eq. (16) does not cost their upgrades: an overload there enters "
          f"O(A) and is charged to nobody")
print(f"baseline: {nslack} of {nscr} kept flowgates already over R_{{i,k}} "
      f"at P^0 -> R'_f raised there")
if nscr == 0:
    print("WARNING: no flowgate can overload even with all of J admitted: "
          "no upgrades, no payments, nothing for the procedure to do")


# %% Cell 9: Study(A)

# A is a boolean mask over projects J

def study(x):
    """
    Study(A) for admitted mask `x`. Returns
      over   : overloaded branches
      fstar  : for each branch, its worst screened flowgate
      cost   : for each branch, C_o(A) in dollars
      shares : s_j(A) in dollars, length |J|, 0 off A
      fpost  : signed F^post over the screened flowgates
      exc    : |F^post| - R'_f; > 0 means overloaded
    """
    # post-admission flows and exceedances after study projects added
    fp  = ff + dimp @ x
    exc = np.abs(fp) - rp # exceedance

    over, fstar, cost = [], {}, {}
    for i in scr_lines:
        fs = scr_of_line[int(i)]
        vio = fs[exc[fs] > 0.0] # violation
        if vio.size == 0:
            continue # don't add the line to violations
        o = int(i)
        over.append(o)
        f = int(vio[np.argmax(exc[vio])]) # worst screened flowgate for this branch
        fstar[o] = f
        cost[o] = br_cmw[o] * exc[f] # cost of upgrading the branch to avoid worst screened flowgate

    # project contributors and cost allocation
    shares = np.zeros(nj)
    for o in over:
        f = fstar[o]
        spost = 1.0 if fp[f] >= 0.0 else -1.0 # flow direction post admission of projects
        ioj = spost * dimp[f] # MW impact of each project on worst screened flowgate in overload direction
        e_o = (ioj > 0.0) & x # admitted projects that contribute to overload in direction
        tot = ioj[e_o].sum() # total MW impact of admitted projects on the worst screened flowgate in the overload direction
        shares[e_o] += cost[o] * ioj[e_o] / tot  # divide cost by total MW impact of contributing projects

    return dict(over=over, fstar=fstar, cost=cost, shares=shares,
                fpost=fp, exc=exc)

def ratio_sw(sh, idx=None): # idx = subset of projects to consider
    """calcluates s_j / W_j. Equals +inf where W_j <= 0 (project not
    willing to pay anything, which could happen."""
    sh = np.asarray(sh, dtype=float)
    sh = sh if idx is None else sh[idx]
    w  = wj if idx is None else wj[idx]
    out = np.full(sh.shape, np.inf, dtype=float) # initialized with np.inf
    pos = w > 0
    out[pos] = sh[pos] / w[pos]
    return out # returns np.inf if W_j <= 0

# INITIALIZATION: study all of the cluster projects!
st = study(allj) # study all
rat = ratio_sw(st["shares"]) # calculate ratio of project's share to WTP
bill_j = sum(st["cost"].values()) # total cost of all projects in study
ratmax = "inf" if np.isinf(rat.max()) else f"{rat.max():.3f}" # label is "inf" or the number

# PRINTOUTS
print(f"\nat A = J: {len(st['over'])} branches overload, "
      f"${dollars(bill_j)/1e6:.1f}M of upgrades, max_j s_j/W_j = {ratmax}")
print(f"  {int((st['shares'] > 0).sum())} of {nj} projects pay anything; "
      f"{int((rat > 1.0).sum())} cannot afford their share")
_nw0 = int((wj <= 0).sum())
if _nw0:
    print(f"  {_nw0} of {nj} projects bid W_j = 0: admissible while they owe "
          f"nothing, excluded first (ratio +inf) the moment they owe anything; "
          f"{int(((wj <= 0) & (st['shares'] > 0)).sum())} owe something "
          f"at A = J")
print(f"  in comparable units: upgrades ${dollars(bill_j)/(pj.sum()*1e3):.0f}/kW "
      f"of requested MW vs W_j ${dollars(wj.sum())/(pj.sum()*1e3):.0f}/kW on average"
      + (f", at COST_MULT = {COST_MULT:g} times the guide's transmission costs"
         if COST_MULT != 1.0 else ""))
if rat.max() <= 1.0:
    print("WARNING: every share at A = J is affordable: Phase 1 will not fire. "
          "Scale up c_v l in upgrade_costs.csv to make the mechanism bite.")


# %% Cell 10: exclusion (Step 1 continued) + re-entry (Step 2)

def wtp_exclusion(q=None):
    if q is None:
        q = qj
    x = allj.copy() # boolean array of projects included in study
    removals, additions = [], []

    # Step 1: exclusion, one project per round
    while True:
        st = study(x)
        s = st["shares"]
        viol = np.flatnonzero(x & (s > wj))
        if viol.size == 0: # if there are no violators, this subset works
            break
        zero_w = viol[wj[viol] <= 0.0]
        # drop a zero violator if there is one
        if zero_w.size: # there are violators with WTP = 0, they are handled first
            t = int(zero_w[np.argmax(q[zero_w])]) # select project with WTP=0 and highest q position
            ratio_t = np.inf
        else:
            # otherwise drop violator with highest share to WTP ratio tiebroken by queue order
            ratio = ratio_sw(s, viol) # share to WTP ratio for violators
            hi = float(ratio.max())
            near = np.flatnonzero(ratio >= hi - TIE_TOL * max(abs(hi), 1.0)) # indices of violators that may be tied
            best = int(near[np.argmax(q[viol[near]])]) # take max queue position to break tie
            t = int(viol[best]) # the project that is selected for removal
            ratio_t = float(ratio[best]) # save the ratio that we removed at
        removals.append(dict(pos=t, name=namej[t], q=q[t], mw=pj[t],
                             share=s[t], w=wj[t], ratio=ratio_t))
        x[t] = False # boolean is now false

    # Phase 2: queue-order re-entry.
    while True:
        added = False
        out = np.flatnonzero(~x) # array of indices of projects that are excluded
        if out.size == 0: # if all projects included, skip this step
            break
        out = out[np.argsort(q[out])] # sort based on lowest position
        for t in out: # one iteration of trying to add each excluded
            # project back into a specific subset
            t = int(t) # index
            x[t] = True # add the project back in
            st = study(x) # study subset with project back inside
            if np.all(st["shares"][x] <= wj[x]): # if after adding project all shares are affordable
                added = True # we add the project successfully
                additions.append(dict(pos=t, name=namej[t], q=q[t], mw=pj[t],
                                      share=st["shares"][t], w=wj[t]))
            else:
                x[t] = False # don't add that project
        if not added: # if no projects added back in this iteration, stop iterating.
            break

    st = study(x) # x is the final subset of projects!
    # st has actual shares paid by each project, overflows, etc.
    return dict(x=x.copy(), over=st["over"], shares=st["shares"], study=st,
                removals=removals, additions=additions, q=q)


# %% Cell 11: FULL RUN

# saved in CSVs
# if cost was scaled save to scaled-cost folder
RESULTS_DIR = os.path.join(HERE, "run_results" if COST_MULT == 1.0
                                 else f"run_results_{COST_MULT:g}x")
os.makedirs(RESULTS_DIR, exist_ok=True)

_t = time.time()
res_base = wtp_exclusion()        # q = QJ, the queue as given
t_base = time.time() - _t
adm = res_base["x"]

print("\n" + "=" * 78)
print("FULL RUN  published order = q_j = filing order in interconnection.csv")
print("=" * 78)
print(f"writing results to {RESULTS_DIR}")

# projects = every queue project
_pays = np.where(adm, res_base["shares"], np.nan)
_frac = np.where(adm, ratio_sw(res_base["shares"]), np.nan)
_out = pd.DataFrame({
    "pos":        np.arange(nj),
    "q":          qj,
    "project":    namej,
    "bus":        [bus_id[b] for b in busj],
    "kV":         [bus_kv[b] for b in busj],
    "class":      classj,
    "MW":         pj,
    "W":          dollars(wj),
    "pays":       dollars(_pays),
    "frac_of_W":  _frac,
    "admitted":   adm,
    "excluded_phase1": np.isin(np.arange(nj), [r["pos"] for r in res_base["removals"]]),
    "readmitted_phase2": np.isin(np.arange(nj), [a["pos"] for a in res_base["additions"]]),
})
_out.to_csv(os.path.join(RESULTS_DIR, "projects.csv"), index=False, na_rep="N/A")
print(f"  projects.csv                 {len(_out):>5} rows")

# final set on its own
_adm = _out[_out["admitted"]].drop(columns=["admitted"])
_adm.to_csv(os.path.join(RESULTS_DIR, "admitted.csv"), index=False)
print(f"  admitted.csv                 {len(_adm):>5} rows")

# phase1_exclusions = projects excluded in phase 1
_out = pd.DataFrame([
    dict(order=n + 1, pos=r["pos"], project=r["name"], q=r["q"], MW=r["mw"],
         pays_at_exclusion=dollars(r["share"]), W=dollars(r["w"]),
         ratio_at_exclusion=r["ratio"])
    for n, r in enumerate(res_base["removals"])
], columns=["order", "pos", "project", "q", "MW", "pays_at_exclusion", "W",
            "ratio_at_exclusion"])
_out.to_csv(os.path.join(RESULTS_DIR, "phase1_exclusions.csv"), index=False)
print(f"  phase1_exclusions.csv        {len(_out):>5} rows")

# phase 2 readmissions = projects re-admitted in phase 2
_out = pd.DataFrame([
    dict(order=n + 1, pos=a["pos"], project=a["name"], q=a["q"], MW=a["mw"],
         pays_at_entry=dollars(a["share"]), W=dollars(a["w"]),
         frac_at_entry=(a["share"] / a["w"] if a["w"] > 0 else np.inf))
    for n, a in enumerate(res_base["additions"])
], columns=["order", "pos", "project", "q", "MW", "pays_at_entry", "W",
            "frac_at_entry"])
_out.to_csv(os.path.join(RESULTS_DIR, "phase2_readmissions.csv"), index=False)
print(f"  phase2_readmissions.csv      {len(_out):>5} rows")


# upgrades = branches that required upgrades
if res_base["over"]:
    fst = res_base["study"]["fstar"]
    _rows = []
    for i in res_base["over"]:
        f = fst[i]
        _sgn = 1.0 if res_base["study"]["fpost"][f] >= 0 else -1.0
        _rows.append(dict(
            branch_id=br_id[i],
            f_bus=bus_id[br_fr[i]], t_bus=bus_id[br_to[i]],
            kV=br_kv[i],
            transformer=bool(br_xfmr[i]),
            length_km=br_len[i],
            c_per_MW=dollars(br_cmw[i]),
            worst_k=0 if fg_k[f] < 0 else br_id[fg_k[f]],
            Rik_MW=rik[f], Rprime_MW=rp[f],
            base_MW=sig[f] * ff[f],
            load_MW=res_base["study"]["fpost"][f],
            over_MW=res_base["study"]["exc"][f],
            nsharers=int(((_sgn * dimp[f] > 0) & res_base["x"]).sum()),
            nrelief=int(((_sgn * dimp[f] < 0) & res_base["x"]).sum()),
            cost=dollars(res_base["study"]["cost"][i])))
    _upg = pd.DataFrame(_rows).sort_values("cost", ascending=False)
else:
    _upg = pd.DataFrame(columns=[
        "branch_id", "f_bus", "t_bus", "kV", "transformer", "length_km",
        "c_per_MW", "worst_k", "Rik_MW", "Rprime_MW", "base_MW", "load_MW",
        "over_MW", "nsharers", "nrelief", "cost"])
_out = _upg
_out.to_csv(os.path.join(RESULTS_DIR, "upgrades.csv"), index=False)
print(f"  upgrades.csv                 {len(_out):>5} rows")

# summary = high-level statistics and metrics for the entire run
_total_cost = sum(res_base["study"]["cost"].values()) if res_base["over"] else 0.0
_out = pd.DataFrame([
    ("queue_projects",        nj),
    ("admitted_projects",     int(adm.sum())),
    ("requested_MW",          pj.sum()),
    ("admitted_MW",           pj[adm].sum()),
    ("admitted_MW_frac",      pj[adm].sum() / pj.sum() if pj.sum() else 0.0),
    ("phase1_exclusions",     len(res_base["removals"])),
    ("phase2_readmissions",   len(res_base["additions"])),
    ("upgraded_branches",     len(res_base["over"])),
    ("total_upgrade_cost",    dollars(_total_cost)),
    ("total_payments",        dollars(res_base["shares"].sum())),
    ("budget_balance_resid",  dollars(res_base["shares"].sum() - _total_cost)),
    ("payers",                int((adm & (res_base["shares"] > 0)).sum())),
    ("max_frac_of_W",         float(ratio_sw(res_base["shares"], np.flatnonzero(adm)).max())),
    ("individual_rationality_ok",
     bool(np.all(res_base["shares"][adm] <= wj[adm]))),
    ("wtp_exclusion_seconds", t_base),
], columns=["quantity", "value"])
_out.to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)
print(f"  summary.csv                  {len(_out):>5} rows")

print(f"\nadmitted {int(adm.sum())} of {nj} projects, {pj[adm].sum():.0f} of "
      f"{pj.sum():.0f} MW requested ({100*pj[adm].sum()/pj.sum():.1f}%); "
      f"{len(res_base['over'])} upgrades, ${dollars(_total_cost)/1e6:.2f}M")
