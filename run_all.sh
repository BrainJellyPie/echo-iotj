#!/bin/sh
# All experiments in the order in which they depend on each other. sh run_all.sh
# Each command stores its runs in out/ and skips finished runs, so that the script can be stopped and started again.
# The commands within one block do not depend on each other and can also be started side by side.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
run() { echo "== $*"; "$PY" "$@"; }

# ---- 1 main comparison: Table III, Figs. 1 and 4, Tables S-IV to S-VI and S-XVII, Section S-V
NAMES='ECHO,wrap Chronos-2,Chronos-2,Chronos-Bolt,LightGBM,iTransformer,ModernTCN,GRU,NLinear,DLinear,TSMixer,TimeMixer,NBEATS,PatchTST,Yesterday,Last week,Damped updates,PerfGD,FPS,Linear plug-in,Inverse optimisation,Neural plug-in'
run run.py main0 main0 "$NAMES"
run run.py main1 main1 "$NAMES"
run run.py main2 main2 "$NAMES"
run run.py passive passive 'Chronos-2,Chronos-Bolt,NLinear,iTransformer,LightGBM'
for t in main0 main1 main2; do run run.py $t $t 'Neural risk minimisation'; done
run extra3.py week linc2
run extra6.py damp0 damp1 damp2
run extra9.py lin1 lin2

# ---- 2 parts of ECHO: Fig. 5, Tables S-VII and S-VIII, Section S-VI
run run.py main0 main0 'abl no equilibrium,abl yesterday response,abl quiet only,abl no echo removal,abl no trust gate,abl no run blocks,abl no feed-in classes,abl unstructured response,abl uniform replay,abl K2,abl K4,abl K8,abl K24'
run run.py main0 main0 'wrap Chronos-Bolt,wrap iTransformer,wrap GRU,wrap DLinear,wrap TSMixer,wrap TimeMixer,wrap NBEATS'
run extra6.py cn_main
run extra10.py
run extra14.py bolt42
run extra8.py damp_half
run extra2.py seeds
run extra11.py covariate

# ---- 3 physically modeled devices and earlier publication: Table III, Tables S-IX and S-XVII
run extra8.py phys
run extra9.py phys_a phys_b phys_c
run extra2.py hidden12
run extra11.py ahead_a ahead_b ahead_c

# ---- 4 changed conditions: Fig. 7, Table S-X
run robust.py growth shift price refit fleet notrust picky logs variety
run robust.py foundation_a foundation_b foundation_c foundation_d wrapped_a wrapped_b
run extra6.py dc_a dc_b dc_c dc_d dc_e
run extra6.py ce_a ce_b ce_c ce_d
run extra2.py rules missed
run extra3.py gauss second second_c2
run extra4.py early early_c2
run extra5.py net
run extra8.py small eig_noise
run extra9.py sharp hist_informed hist_chronos

# ---- 5 theory and the learned response: Fig. 3, Table S-XVI, Section S-XI
run theory.py expressive phase agents
run theory.py solver
run extra7.py
run extra12.py
run extra11.py terms
run extra14.py change_informed
run extra13.py linear
run extra13.py c2

# ---- 6 coordination: Table II, Table S-XIV
run extra4.py coordinate
run extra8.py protocol
run extra14.py sequential

# ---- 7 households: Fig. 6, Table S-XI, Section S-IX
run realresponse.py
run extra14.py homes_curvature symmetry

# ---- 8 selection of the settings with the Portuguese groups and device population 100: Tables S-I and S-III
run run.py dev dev 'n base,n blend,n K6,n K20,n lr1,n lr4,n L5,n 4000,n again500,n mix,n mix 1200,n mix wd,n K20 mix,n mix K20 1200'
run run.py dev dev 't NLinear 500,t NLinear 1500,t NLinear 4000,t DLinear 500,t DLinear 1500,t DLinear 4000,t TSMixer 500,t TSMixer 1500,t TSMixer 4000,t TimeMixer 500,t TimeMixer 1500,t TimeMixer 4000,t NBEATS 500,t NBEATS 1500,t NBEATS 4000,t GRU 500,t GRU 1500,t GRU 4000'
run run.py dev dev 't iTransformer 500,t iTransformer 1500,t PatchTST 500,t PatchTST 1500,t ModernTCN 500,t ModernTCN 1500,t FPS 500,t FPS 1500'
run run.py dev dev 't lin 0.1,t lin 0.3,t lin 1.0,t lin 3.0,t lin 10.0,t lin 30.0,t npl 400,t npl 1000,t npl 2000,t npl 4000,t pgd NLinear 0.03 0.3,t pgd NLinear 0.03 3.0,t pgd NLinear 0.1 0.3,t pgd NLinear 0.1 3.0,t pgd NLinear 0.3 0.3,t pgd NLinear 0.3 3.0,t damp iTransformer 0.1,t damp iTransformer 0.3,t io n,t io mix'
run extra2.py damp_dev
run extra3.py cnet_dev
run extra6.py cnet_dev2
run extra8.py damp_fine
run extra9.py damp_week fewer
run extra.py dev_early
run extra14.py past_only

# ---- 9 tables, figures and checks
run outcomes.py main0
run tables.py
run figure_data.py
run figures.py
run verify.py
