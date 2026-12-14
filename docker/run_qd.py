#!/usr/bin/env python3
"""Run the upstream hexapod omni-directional scripts without editing them.

Usage: python3 docker/run_qd.py {daqd|me|random} [script arguments...]

  daqd    run_scripts/hexapod_omni_daqd_main.py as released (DA-QD, probabilistic ensemble).
  me      run_scripts/hexapod_omni_qd_main.py with random_init = 0.005 (vanilla MAP-Elites with an
          unstructured archive, the paper's baseline; the released script is set to 0.99, i.e.
          the random-search variant).
  random  run_scripts/hexapod_omni_qd_main.py as released (random_init = 0.99, random search).

Environment: DAQD_TRAIN_DEVICE=cuda trains the dynamics-model ensemble on the GPU (the model is moved back
to the CPU after every training call, so the imagined rollouts in the worker pool are unchanged). Upstream
trains on the CPU; the computation is the same, only faster.
"""
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = {
    "daqd": "run_scripts/hexapod_omni_daqd_main.py",
    "me": "run_scripts/hexapod_omni_qd_main.py",
    "random": "run_scripts/hexapod_omni_qd_main.py",
}


def _move_optimizer_state(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if hasattr(value, "to"):
                state[key] = value.to(device)


def train_on_device(device_name):
    import torch
    import src.torch.pytorch_util as ptu
    from src.trainers.mbrl import mbrl
    from src.models.dynamics_models import probabilistic_ensemble

    original_train = mbrl.MBRLTrainer.train_from_buffer
    original_get_loss = probabilistic_ensemble.ProbabilisticEnsemble.get_loss
    device = torch.device(device_name)
    cpu = torch.device("cpu")

    def train_from_buffer(self, *args, **kwargs):
        self.ensemble.to(device)
        _move_optimizer_state(self.optimizer, device)
        ptu.device = device
        try:
            return original_train(self, *args, **kwargs)
        finally:
            self.ensemble.to(cpu)
            _move_optimizer_state(self.optimizer, cpu)
            ptu.device = cpu

    def get_loss(self, x, y, split_by_model=False, return_l2_error=False):
        # the trainer calls np.argsort() on the per-model holdout losses: return them on the CPU
        out = original_get_loss(self, x, y, split_by_model=split_by_model, return_l2_error=return_l2_error)
        if not split_by_model:
            return out
        if return_l2_error:
            return tuple([t.detach().to(cpu) for t in part] for part in out)
        return [t.detach().to(cpu) for t in out]

    mbrl.MBRLTrainer.train_from_buffer = train_from_buffer
    probabilistic_ensemble.ProbabilisticEnsemble.get_loss = get_loss
    print("[run_qd] dynamics model trained on", device)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in SCRIPTS:
        sys.exit(__doc__)
    method = sys.argv[1]
    os.chdir(ROOT)  # the env loads the URDF from a path relative to the repository root
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    if method == "me":
        from src.map_elites import qd

        original_init = qd.QD.__init__

        def init_with_me_params(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            self.params["random_init"] = 0.005

        qd.QD.__init__ = init_with_me_params
    if method == "daqd" and os.environ.get("DAQD_TRAIN_DEVICE", "cpu") != "cpu":
        train_on_device(os.environ["DAQD_TRAIN_DEVICE"])
    script = os.path.join(ROOT, SCRIPTS[method])
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
