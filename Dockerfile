# Dynamics-Aware Quality-Diversity (DA-QD), ICRA 2022 -- Docker translation of singularity/singularity.def
#
# The upstream Singularity image builds on airl_lab/default/airl_env:base_2.0 (Sylabs library, which ships
# DART + RobotDART on Ubuntu 20.04). This Dockerfile rebuilds that stack from source:
#   DART v6.12.1 (with dartpy, bullet collision) + RobotDART (resibots/robot_dart @ 789b476, Dec 2020,
#   Python bindings, no Magnum GUI) + PyTorch 2.2.2 (CUDA 12.1). The algorithm runs on CPU (the code never moves
#   models to the GPU), parallelised over a multiprocessing pool; docker/run_qd.py can train the dynamics
#   model on the GPU (DAQD_TRAIN_DEVICE=cuda, needs --gpus all).
#
# Build:
#   docker build -t osrr/adaptive-intelligent-robotics__dynamics-aware_quality-diversity:demo .
# Demo (short DA-QD vs MAP-Elites run on the hexapod omni-directional task, prints [demo] RESULT):
#   docker run --rm --name osrr_daqd osrr/adaptive-intelligent-robotics__dynamics-aware_quality-diversity:demo
#   Environment: DEMO_EVALS (real-evaluation budget per method, default 500), DEMO_CORES (default 8),
#   DEMO_OUT (output dir, default a temporary dir; mount a volume to keep the logs).
# Paper experiment (long):
#   docker run --rm -v $PWD/results:/results osrr/...:demo \
#     python3 run_scripts/hexapod_omni_daqd_main.py --num_cores 14 --log_dir /results/daqd --dump_period 5000
FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake pkg-config git ca-certificates \
        libeigen3-dev libccd-dev libfcl-dev libboost-regex-dev libboost-system-dev libboost-filesystem-dev \
        libbullet-dev libode-dev liboctomap-dev libtinyxml-dev libtinyxml2-dev liburdfdom-dev \
        liburdfdom-headers-dev libassimp-dev libxi-dev libxmu-dev freeglut3-dev libopenscenegraph-dev \
        python3 python3-dev python3-pip python3-numpy python3-tk pybind11-dev \
    && rm -rf /var/lib/apt/lists/*

# DART 6.12.1 with Python bindings (dartpy is installed to /usr/local/lib/python3/dist-packages)
ENV PYTHONPATH=/usr/local/lib/python3/dist-packages:/usr/local/lib/python3.8/site-packages
RUN git clone --depth 1 -b v6.12.1 https://github.com/dartsim/dart.git /opt/dart \
    && cmake -S /opt/dart -B /opt/dart/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DDART_BUILD_DARTPY=ON -DDART_BUILD_EXTRAS=OFF -DBUILD_TESTING=OFF \
    && cmake --build /opt/dart/build -j"$(nproc)" \
    && cmake --build /opt/dart/build -j"$(nproc)" --target dartpy \
    && cmake --build /opt/dart/build --target install \
    && rm -rf /opt/dart && ldconfig \
    && python3 -c "import dartpy; print('dartpy ok')"

# RobotDART (headless, Python bindings), Dec 2020: last commit whose add_checkerboard_floor(width, height, size,
# pose, name) signature matches the env (later versions changed it; rd.Descriptor was removed in Sep 2021)
ARG ROBOT_DART_COMMIT=789b476da77a712f0f320779a1ee8b42266cc42f
RUN git clone https://github.com/resibots/robot_dart.git /opt/robot_dart \
    && cd /opt/robot_dart && git checkout "${ROBOT_DART_COMMIT}" \
    && python3 ./waf configure --prefix=/usr/local --python \
    && python3 ./waf -j"$(nproc)" && python3 ./waf install \
    && cd / && rm -rf /opt/robot_dart && ldconfig

RUN pip3 install --no-cache-dir --upgrade "numpy>=1.21,<1.25" "scipy<1.11" "scikit-learn<1.4" "pandas<2.1" "matplotlib<3.8" \
        "seaborn<0.13" cma tqdm \
    && pip3 install --no-cache-dir torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121

COPY . /workspace/daqd
WORKDIR /workspace/daqd
ENV PYTHONPATH=/workspace/daqd:/usr/local/lib/python3/dist-packages:/usr/local/lib/python3.8/site-packages

RUN useradd -m -u 1000 daqd && chown -R daqd /workspace/daqd
USER daqd
CMD ["bash", "docker/run_demo.sh"]
