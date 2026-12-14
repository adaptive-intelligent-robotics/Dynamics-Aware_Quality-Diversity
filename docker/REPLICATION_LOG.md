---
venue: ICRA
year: 2022
repo: adaptive-intelligent-robotics__Dynamics-Aware_Quality-Diversity
url: https://github.com/adaptive-intelligent-robotics/Dynamics-Aware_Quality-Diversity
commit: 7997f97
paper: Dynamics-Aware Quality-Diversity for Efficient Learning of Skill Repertoires
languages: Python
ros: none
upstream_docker: none (Singularity def based on a private-library image airl_env:base_2.0)
replication_files: Dockerfile, docker/run_demo.sh, docker/run_qd.py, docker/compare.py
base_image: ubuntu:20.04
gpu_required: optional
data: synthetic (DART/RobotDART hexapod simulation)
demo: DA-QD (online-trained probabilistic-ensemble dynamics model, QD in imagination) and vanilla MAP-Elites on the hexapod omni-directional task with 500 real evaluations each, then archive size / QD score at equal evaluation budgets
run_command: "docker build -t osrr/adaptive-intelligent-robotics__dynamics-aware_quality-diversity:demo . && docker run --rm osrr/adaptive-intelligent-robotics__dynamics-aware_quality-diversity:demo"
result: partial
result_detail: "Hexapod omni, 1 seed each, reduced budget (DA-QD 5.1k real evals vs paper 50k; MAP-Elites 26.1k vs paper 1M): DA-QD repertoire 294 skills / QD score 227.5 at 5.1k evals vs MAP-Elites 135 / 99 at 5k and 219 / 175.9 at 26.1k; DA-QD matches MAP-Elites' 26.1k-eval repertoire size after 3.5k evals (7.5x) and QD score after 4.0k (6.5x); paper: 738 skills at 50k, 20x; direction reproduced, 20x not tested at this budget"
fixes: Singularity def translated to a Dockerfile (DART 6.12.1 + dartpy and RobotDART built from source); RobotDART pinned to 789b476 (Dec 2020) because later versions removed rd.Descriptor and changed add_checkerboard_floor; waf run with python3; cma installed; numpy upgraded over the apt one for matplotlib; vanilla MAP-Elites baseline needs random_init 0.005 (released script has 0.99 = random search), set by a wrapper; optional GPU training of the dynamics model (CPU training took 70 s per call)
image_size: 8.2 GB
build_minutes: 12
work_minutes: 170
date: "2026-12-14"
---

## Summary

DA-QD runs MAP-Elites with an unstructured archive "in imagination": a probabilistic ensemble of
four 500-500 MLPs, trained online on every real rollout, predicts the outcome of mutated
sinusoid controllers for an 18-DoF hexapod, and only the solutions that the model predicts to be
novel or better are evaluated in the DART simulator. The paper claims about 20 times better
sample efficiency than vanilla QD: a median repertoire of 738 skills (QD score 694) after 5x10^4
evaluations, more than vanilla QD reaches with 10^6.

The repository ships only a Singularity definition built on a private-library image with
DART and RobotDART. I translated it to a Dockerfile that builds DART 6.12.1 (with dartpy) and a
RobotDART version whose Python API matches the environment code, then ran DA-QD and vanilla
MAP-Elites side by side on the laptop (14 cores; the dynamics model was trained on the GPU) for
about 2 h 20 min: DA-QD to 5.1k real evaluations and MAP-Elites to 26.1k. DA-QD had a bigger
repertoire and QD score at every budget from 2k evaluations on. It reached MAP-Elites' final
(26.1k-evaluation) repertoire size after 3.5k evaluations, 7.5 times fewer. The paper's 50k vs 10^6
comparison did not fit in the time box (DA-QD slows down as the imagination loop needs more model
rollouts per generation), so the 20x figure itself is not tested: result `partial`.

## Repository

- `run_scripts/hexapod_omni_daqd_main.py`: DA-QD (probabilistic ensemble, random emitter,
  retraining every 40 generations or 500 evaluations). `hexapod_omni_qd_main.py`: QD baseline
  (released with `random_init` 0.99, the random-exploration variant).
- `src/map_elites/mbqd.py` (`ModelBasedQD`), `qd.py`, `unstructured_container.py`; hexapod env in
  `src/envs/hexapod_dart/` (RobotDART, 1 kHz, 100 Hz control, 3 s rollouts, BD = final x-y,
  fitness = -|yaw error|); models and trainer adapted from lifelong_rl.
- `analysis.py` plots log files from the authors' HPC directories; `vis_repertoire*.py` need a GUI.
- No pretrained models or result logs are released. Everything runs on the CPU: `ptu.set_gpu_mode`
  is never called.

## Steps

1. Read the Singularity def: `From: airl_lab/default/airl_env:base_2.0` (Sylabs library, Ubuntu
   20.04 with sferes2 and RobotDART), plus pip numpy/torch/sklearn/cma. That image is not available
   without Singularity, so I rebuilt the stack in Docker.
2. Dockerfile: Ubuntu 20.04 apt dependencies (from RobotDART's CI scripts), DART v6.12.1 from source
   with `DART_BUILD_DARTPY=ON`. `install-dartpy` is not a target in 6.12 (the regular install already
   puts `dartpy.so` in `/usr/local/lib/python3/dist-packages`, added to `PYTHONPATH`).
3. RobotDART: `./waf` failed with `/usr/bin/env: 'python': No such file` (run as `python3 ./waf`).
   The first pin (efa8c7d, Feb 2022, the month of the DA-QD release) built, but the env failed with
   `AttributeError: module 'RobotDART' has no attribute 'Descriptor'` (removed in Sep 2021). With
   1c56cb1 (Sep 2021) it failed with `add_checkerboard_floor(): incompatible function arguments`:
   the env calls `(20., 0.1, 1., pose6d, "floor")`, a signature that only existed until Dec 2020
   (later versions put colours, then an Isometry3, in 4th place). 789b476 (8 Dec 2020) matches all
   calls the env makes (`Robot(path, name, False)`, `free_from_world`, `set_actuator_types('servo')`,
   `RobotControl(ctrl, bool)`, `Descriptor`, bullet collision) and builds against DART 6.12.1.
4. Python: `cma` missing (`ModuleNotFoundError`); pip did not upgrade the apt numpy 1.17
   (`Matplotlib requires numpy>=1.20`), fixed with `--upgrade "numpy>=1.21,<1.25"`.
5. `docker/run_qd.py` wraps the released scripts through `runpy` (no edit to tracked files):
   `daqd` runs the DA-QD script as released; `me` runs the QD script with `random_init` 0.005, which
   is the vanilla MAP-Elites setting (the committed 0.99 keeps sampling random controllers until 99 %
   of 5000 niches are filled, i.e. the paper's random-exploration baseline). `docker/compare.py`
   reads the `log_file.dat` files and reports archive size and the normalised QD score of the
   authors' `analysis.py` (`sum(1 + fitness/pi)`, each skill counts 0..1).
6. Smoke test with 400 evaluations each on 14 cores: PASS in 4.5 min.
7. Long run, both at once: DA-QD with 8 workers, MAP-Elites with 6. On the CPU, each dynamics-model
   training call already took 70 s at 500 evaluations (4 CPU threads while the other run used the
   rest), and it grows with the replay buffer. I added `DAQD_TRAIN_DEVICE=cuda` to `run_qd.py`: it
   moves the ensemble and Adam state to the GPU for `train_from_buffer` and back to the CPU afterwards,
   so the imagined rollouts in the worker pool are unchanged. This needed CUDA PyTorch (2.2.2 cu121)
   and the per-model holdout losses returned on the CPU, because the trainer calls `np.argsort` on
   them. Training then took 8-66 s per call (10 calls, 6.8 min in total over the run).
8. DA-QD was restarted with GPU training at 09:38 and stopped at 5072 real evaluations (11:35, 47
   generations, 59,000 imagined evaluations). The run slowed from about 110 to 35 evaluations per
   minute as the random emitter needed more model rollouts per generation (600 to 1800) to find 100
   model-novel solutions. MAP-Elites ran from 09:15 and was stopped at the same time at 26,100
   evaluations (2.2 evaluations/s on 6 workers).

## Result

Long run (one seed per method; the paper uses 10):

```
[compare] run | real evals | model evals | archive size | QD score (normalised)
[compare] daqd | 5072 | 59000 | 294 | 227.5
[compare] me | 26100 | 0 | 219 | 175.9
[compare] at equal real-evaluation budgets:
[compare]      1000 evals  size:qd  86:51  78:52
[compare]      2000 evals  size:qd  162:105  95:65
[compare]      5000 evals  size:qd  289:222  135:99
[compare]     10000 evals  size:qd  -  168:125
[compare]     20000 evals  size:qd  -  202:159
[compare] me never reaches the reference final archive size within 26100 evals (ratio > 5.1x)
[compare] me never reaches the reference final QD score within 26100 evals (ratio > 5.1x)
(reverse) daqd reaches the reference final archive size after 3476 evals (ratio 0.1x)
(reverse) daqd reaches the reference final QD score after 4000 evals (ratio 0.2x)
```

| metric | this run | paper |
|---|---|---|
| DA-QD repertoire / QD score | 294 / 227.5 at 5.1k evals | 738 / 694 (median of 10) at 50k |
| MAP-Elites repertoire / QD score | 135 / 99 at 5k, 219 / 175.9 at 26.1k | below 738 / 694 at 10^6 |
| evaluations saved by DA-QD | 7.5x (repertoire), 6.5x (QD score) vs MAP-Elites at 26.1k; ratio still growing | about 20x (50k vs 10^6) |

The per-skill quality is about the same for both methods (QD score / size: DA-QD 0.77, MAP-Elites
0.80), so DA-QD's advantage comes from coverage, which is what the paper reports. MAP-Elites grows
slowly (135 to 219 skills from 5k to 26k evaluations), DA-QD grows about linearly up to 5k, so the
gap widens with the budget.

Default demo (`docker run --rm <image>`, 500 real evaluations per method, 8 workers, CPU only):

```
[demo] RobotDART and dartpy import ok
[demo] DA-QD, 500 real evaluations, 8 cores -> /tmp/tmp.ZMUoCDTZYp/daqd
[demo] MAP-Elites, 500 real evaluations -> /tmp/tmp.ZMUoCDTZYp/me
[compare] run | real evals | model evals | archive size | QD score (normalised)
[compare] /tmp/tmp.ZMUoCDTZYp/daqd | 521 | 1600 | 61 | 37.0
[compare] /tmp/tmp.ZMUoCDTZYp/me | 600 | 0 | 57 | 37.8
[compare] at equal real-evaluation budgets:
[compare]       521 evals  size:qd  61:37  50:32
[demo] RESULT: PASS
```

5 min 23 s, as the non-root `daqd` user. At 500 evaluations the two methods are still close (the
model has seen only a few hundred rollouts); the separation appears from about 2k evaluations.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/adaptive-intelligent-robotics__Dynamics-Aware_Quality-Diversity.git
cd adaptive-intelligent-robotics__Dynamics-Aware_Quality-Diversity
docker build -t osrr/adaptive-intelligent-robotics__dynamics-aware_quality-diversity:demo .
# short demo (about 5 min on 8 cores)
docker run --rm osrr/adaptive-intelligent-robotics__dynamics-aware_quality-diversity:demo
# the comparison of this log (about 2 h 20 min on 14 cores + any CUDA GPU; stop DA-QD at ~5000 evals)
mkdir -p <out>/daqd <out>/me && chmod -R 777 <out>
IMG=osrr/adaptive-intelligent-robotics__dynamics-aware_quality-diversity:demo
docker run -d --rm --gpus all --name osrr_daqd_run -e DAQD_TRAIN_DEVICE=cuda -v <out>:/runs $IMG bash -c \
  "python3 -u docker/run_qd.py daqd --num_cores 8 --log_dir /runs/daqd --dump_period 2000 --max_evals 5000 > /runs/daqd/stdout.txt 2>&1"
docker run -d --rm --name osrr_daqd_me -v <out>:/runs $IMG bash -c \
  "python3 -u docker/run_qd.py me --num_cores 6 --log_dir /runs/me --dump_period 5000 --max_evals 26000 > /runs/me/stdout.txt 2>&1"
# when both are done
docker run --rm -v <out>:/runs $IMG python3 docker/compare.py /runs/daqd /runs/me
```

The paper's setting is the same command with `--max_evals 50000` (DA-QD) and `1000000`
(MAP-Elites), 10 seeds each.

## Limitations / notes

- Reduced budget and one seed: DA-QD 5.1k real evaluations (paper 50k), MAP-Elites 26.1k (paper
  10^6). The 20x ratio at the paper's budget is not tested. At the observed rates, DA-QD to 50k would take more than a day on this laptop and MAP-Elites to
  10^6 about 2 days even on all 14 cores.
- DA-QD's cost is dominated by the imagined rollouts, which the code runs one controller at a time
  on CPU workers (a 300-step ensemble rollout per candidate); 59k imagined evaluations for 5k real
  ones here.
- Training the dynamics model on the GPU (`DAQD_TRAIN_DEVICE=cuda`) is my addition for speed: same
  computation, different device. Without it, the upstream CPU training also works (the demo uses it).
- The released QD script is set to the random-exploration variant (`random_init` 0.99); the
  vanilla MAP-Elites baseline was obtained with 0.005 via the wrapper. The paper's other baselines
  (random exploration, M-QD with a direct surrogate) and the zero-shot / damage-recovery experiments
  were not run. `vis_repertoire*.py` needs RobotDART's Magnum GUI, which the image does not build.
- RobotDART is pinned to a Dec 2020 commit because the env uses APIs that changed later; DART
  6.12.1 is newer than what the authors' image probably had, so simulation details may differ.
- The image is 8.2 GB, mostly CUDA PyTorch; a CPU-only torch wheel works for the demo.
