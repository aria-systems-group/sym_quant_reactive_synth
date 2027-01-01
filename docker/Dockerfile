# Slim image (no ROS / RViz) for the planner of "Efficient Symbolic Approaches for
# Quantitative Reactive Synthesis with Finite Tasks" (IROS 2023).
#   docker build -t symquant:demo -f docker/Dockerfile .
#   docker run --rm --init symquant:demo
# The Dockerfile in the root folder (ROS Noetic, MoveIt, taskit, for the RViz simulation) is not changed or used.
# The four submodules are fetched here at the commits pinned by the repository.
FROM ubuntu:20.04
ENV DEBIAN_FRONTEND=noninteractive LD_LIBRARY_PATH=/usr/local/lib PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates curl bzip2 git automake python3-dev python3-pip mona graphviz \
 && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir "setuptools==59.8.0" "wheel==0.37.1" \
 && pip3 install --no-cache-dir "cython==0.29.36" "pyyaml==5.4.1" "numpy==1.23.5" "bidict==0.22.1" \
      "networkx==2.8.8" "graphviz==0.20.1" "ply==3.11" "pyperplan==1.3" "ipython==8.12.3" "svgwrite==1.4.3" \
      "matplotlib==3.6.3" "imageio==2.31.1" "lark-parser==0.9.0" "sympy==1.6.1"
# Spot (ltl2tgba, used for LTL formulas in the tests): the apt repository in the root Dockerfile is a flat
# Debian "stable" one that needs a newer libc than Ubuntu 20.04, so the conda-forge binary is used.
RUN curl -fsSL https://conda.anaconda.org/conda-forge/linux-64/micromamba-1.5.8-0.tar.bz2 \
      | tar -xj -C /usr/local bin/micromamba \
 && micromamba create -y -r /opt/mm -p /opt/spot -c conda-forge "spot=2.11.6" \
 && ln -s /opt/spot/bin/ltl2tgba /usr/local/bin/ltl2tgba

WORKDIR /opt/sqrs
COPY . .
RUN fetch() { rm -rf "$3" && git init -q "$3" && git -C "$3" fetch -q --depth 1 "$1" "$2" \
        && git -C "$3" checkout -q FETCH_HEAD && rm -rf "$3/.git"; } \
 && fetch https://github.com/MuvvalaKaran/cudd_and_wrapper.git 4481f146001f5885b89ef7db58ae888768d7b6d8 /opt/cudd_and_wrapper \
 && fetch https://github.com/aria-systems-group/regret_synthesis_toolbox.git 47ba2e33c9d7fce085928a4805b73f3439a57298 regret_synthesis_toolbox \
 && fetch https://github.com/whitemech/LTLf2DFA.git 4bcb482c4efff861ade0a64226fd8d629987939a src/LTLf2DFA \
 && fetch https://github.com/MuvvalaKaran/gridworld_visualizer.git bd6ed05b3e678abaa49251e4601b0d9599fd7acc src/gridworld_visualizer
RUN cd /opt/cudd_and_wrapper/cudd && ./configure --enable-shared --enable-obj --enable-dddmp >/dev/null \
 && make -j2 >/dev/null && make install >/dev/null && ldconfig \
 && cd ../PyDD && python3 setup.py install && cd /opt/sqrs/src/LTLf2DFA && pip3 install --no-cache-dir .
# LTLf2DFA writes its MONA input file inside its own package folder, so the demo user must own it.
# The regret code opens this RViz-simulation file on construction (path fixed in config.py). Empty stand-in: no simulator here.
RUN mkdir -p /root/ws/src/taskit/config && echo "{}" > /root/ws/src/taskit/config/objects.yaml && chmod 755 /root \
 && useradd -m -u 1001 demo && mkdir -p plots && chown -R demo /opt/sqrs /usr/local/lib/python3.8/dist-packages/ltlf2dfa
USER demo
CMD ["bash", "docker/demo.sh"]
