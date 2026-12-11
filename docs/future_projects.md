# Future projects

Projects to do after (or alongside) `local-llm`. They all follow the same approach: **build it from scratch, change one thing at a time, measure, and keep a journal.**

## Contents

| Track | Projects |
|---|---|
| [1. Machine learning and AI](#1-machine-learning-and-ai) | tiny-autograd, metal-kernels, llm-inference-engine, llm-serve, model-compression, tiny-diffusion, tiny-clip, tiny-asr, rag-from-scratch, agent-lab, grokking-and-interp, tiny-rl |
| [2. Chip design and computer architecture](#2-chip-design-and-computer-architecture) | nand-to-cpu, rv32i-core, rv-extensions, ooo-core, branch-predictor-lab, cache-and-memory-lab, systolic-accelerator, tiny-gpu, fpga-soc, rtl-to-gds, formal-and-verification, transistor-level |
| [3. Operating systems and distributed systems](#3-operating-systems-and-distributed-systems) | userland-systems, xv6-labs, kernel-from-scratch, tiny-vmm, mini-container, file-systems-lab, gossip-glomers, raft-kv, storage-engine, dynamo-kv, distributed-transactions, deterministic-sim-testing, stretch projects, distributed-training |
| [4. Embedded systems, hardware and robotics](#4-embedded-systems-hardware-and-robotics) | usb-power-meter, custom-keyboard, pico-logic-analyzer, sound-locator, satellite-ground-station, thermal-vision, haptic-knob, ball-balancing-plate, pen-plotter, micromouse, quadruped-rl, chess-robot |
| [How the tracks connect](#how-the-tracks-connect) | |

---

# 1. Machine learning and AI

## Foundations: understand what frameworks do for you

### 1.1 `tiny-autograd`: write your own deep-learning framework
- **Build:** a scalar autograd engine, then a numpy tensor version with broadcasting, matmul, softmax and cross-entropy. Finish by training a small MLP and then a tiny GPT with it.
- **Experiments:** check your gradients against finite differences and against PyTorch; compare speed with PyTorch and MLX; see what breaks in fp16.
- **Tools:** numpy, pytest, PyTorch as the reference.
- **You learn:** how backpropagation and computation graphs work, and why frameworks are designed the way they are.

### 1.2 `metal-kernels`: write GPU kernels for Apple Silicon
- **Build:** hand-written Metal kernels for matmul, softmax, LayerNorm and finally FlashAttention, using `mx.fast.metal_kernel` in MLX.
- **Experiments:** naive vs tiled vs simdgroup matmul, measured in GFLOPS and memory bandwidth against MLX's built-in operations; plot each kernel on a roofline chart.
- **Tools:** MLX, Metal, Xcode GPU profiler (Instruments).
- **You learn:** GPU performance engineering, one of the most sought-after ML skills.

## Systems: make models run fast

### 1.3 `llm-inference-engine`: a llama.cpp-style engine for your own model
- **Build:** a C++ or Rust program (or Zig) that loads the weights of your local-llm model and generates text with a KV cache, sampling and int8/int4 quantization.
- **Experiments:** your engine vs MLX vs PyTorch in tokens/s; quantization formats vs quality loss; how memory layout affects speed.
- **Tools:** C++ or Rust, Accelerate/BLAS, then Metal.
- **You learn:** how inference works at the lowest level, and memory-bound vs compute-bound performance.

### 1.4 `llm-serve`: your own serving system
- **Build:** an API server compatible with OpenAI's format, with streaming, a request queue, continuous batching and a prefix cache, running your model.
- **Experiments:** static vs continuous batching (throughput vs latency at the 50th and 99th percentile); how much prefix caching saves; load tests with many simulated users.
- **Tools:** FastAPI, asyncio, `locust` or `k6`, Prometheus + Grafana.
- **You learn:** how production LLM serving works, the ideas behind vLLM.

### 1.5 `model-compression`: make your model smaller without losing quality
- **Build:** distill your 30M local-llm model into a 5M student, plus pruning and quantization.
- **Experiments:** distillation vs training the small model from scratch; quantizing after training vs during training; structured vs unstructured pruning; plot quality against size.
- **Tools:** MLX/PyTorch, your local-llm evaluation setup.
- **You learn:** the techniques that make on-device AI possible.

## Other kinds of model

### 1.6 `tiny-diffusion`: generate images from scratch
- **Build:** a DDPM diffusion model on MNIST, then on CIFAR-10 or a pixel-art sprite dataset. Start with a UNet, then build a small Diffusion Transformer.
- **Experiments:** linear vs cosine noise schedule; predicting noise vs predicting the clean image; samplers (DDPM, DDIM, flow matching); classifier-free guidance strength; measure quality with FID.
- **Tools:** MLX/PyTorch, `torchmetrics` for FID, Manim to animate the denoising.
- **You learn:** generative modeling beyond text.

### 1.7 `tiny-clip`: connect images and text
- **Build:** a small CLIP model (image encoder plus text encoder) trained with a contrastive loss on Flickr8k or COCO captions. Reuse your local-llm tokenizer.
- **Experiments:** effect of batch size on contrastive learning; learned vs fixed temperature; CNN vs ViT image encoder; zero-shot classification accuracy.
- **You learn:** multimodal learning and embedding spaces.

### 1.8 `tiny-asr`: speech recognition from scratch
- **Build:** a keyword spotter on Google Speech Commands, then a small CTC-based model that transcribes LibriSpeech-clean.
- **Experiments:** raw audio vs mel spectrograms; CNN vs Conformer; data augmentation (SpecAugment); word error rate.
- **Tools:** `torchaudio` / `librosa`.
- **You learn:** audio signal processing and sequence alignment.

## Applications: build products on top of models

### 1.9 `rag-from-scratch`: search and answer over your own documents
- **Build:** train a small embedding model, write a brute-force vector index and then your own HNSW index, then build the retrieval pipeline and answer with a local LLM.
- **Experiments:** chunk size and overlap; your HNSW vs FAISS (recall vs speed); BM25 vs embeddings vs both combined; re-ranking; retrieval quality with recall@k and answer quality with an LLM judge.
- **Tools:** Ollama, FAISS, `hnswlib`, `rank_bm25`.
- **You learn:** the AI architecture most used in industry, and how vector databases work inside.

### 1.10 `agent-lab`: build and evaluate AI agents
- **Build:** an agent loop from scratch with tool calling (calculator, file search, Python execution), memory and planning, on a local model.
- **Experiments:** a simple reason-and-act loop vs plan-then-execute vs reflection; how the tool schema format affects reliability; small vs large model as the agent; task success rate on your own benchmark.
- **You learn:** agent design and, above all, how to evaluate it.

## Research: understand and steer models

### 1.11 `grokking-and-interp`: look inside a trained network
- **Build:** a tiny transformer trained on modular addition, which shows "grokking" (it suddenly generalizes long after memorizing). Then find induction heads in your local-llm model and train a sparse autoencoder on its activations.
- **Experiments:** how weight decay affects when grokking happens; reverse-engineering the learned algorithm; turning off individual attention heads; finding interpretable features with the sparse autoencoder.
- **Tools:** your own TransformerLens-style hooks, matplotlib, Manim.
- **You learn:** mechanistic interpretability.

### 1.12 `tiny-rl`: reinforcement learning, then reinforcement learning on an LLM
- **Build:** DQN and then PPO on Gymnasium (CartPole, LunarLander). Then train a tiny transformer on arithmetic and improve it with GRPO, using rewards that can be checked automatically.
- **Experiments:** PPO's clipping, advantage estimate and entropy; GRPO group size; reward hacking.
- **Tools:** Gymnasium, MLX/PyTorch.
- **You learn:** how reasoning models are trained, at tiny scale.

## Suggested order

| Phase | Projects | Why this order |
|---|---|---|
| Now | `local-llm` | The core project. Everything else builds on it |
| Next | 1.1 → 1.11 | Deepens fundamentals; interpretability reuses your trained models |
| Then | 1.3 → 1.5 → 1.4 | Systems track: engine, compression, serving |
| Branch out | 1.6 or 1.7 | A second kind of model |
| Apply | 1.9 → 1.10 | Retrieval and agents |
| Advanced | 1.2, 1.12 | GPU kernels and reinforcement learning |

---

# 2. Chip design and computer architecture

## Setup on Mac (Apple Silicon)

| Tool | Purpose | Install |
|---|---|---|
| **OSS CAD Suite** (YosysHQ) | Yosys, nextpnr, SymbiYosys, Icarus Verilog. Has macOS arm64 builds | GitHub releases |
| **Verilator** | Fast SystemVerilog simulation | `brew install verilator` |
| **cocotb** | Hardware testbenches in Python | `pip install cocotb` |
| **Surfer** or GTKWave | Waveform viewers | Surfer runs natively on Mac |
| **RISC-V GCC toolchain** | Compile C for your own CPU | `brew tap riscv-software-src/riscv && brew install riscv-tools` |
| **Docker** | Runs OpenLane (RTL → chip layout) | Docker Desktop / OrbStack |

> [!WARNING]
> AMD Vivado and Intel Quartus don't run on macOS. Pick FPGA boards with a fully open-source toolchain: Sipeed Tang Nano 9K/20K, iCEBreaker (iCE40), or ULX3S / OrangeCrab (ECP5).

### 2.0 `nand-to-cpu`: warm-up
- **Build:** Nand2Tetris parts 1–5 (NAND gates up to a working CPU), then the HDLBits Verilog exercises.
- **You learn:** how gates become adders, the ALU, registers and a CPU, plus basic Verilog.

## Track A: CPU design

### 2.1 `rv32i-core`: your own RISC-V CPU ⭐
- **Build:** an RV32I CPU in SystemVerilog: single-cycle → multi-cycle → 5-stage pipeline with hazard detection and forwarding.
- **Experiments:** CPI on CoreMark/Dhrystone for each design; forwarding on vs off; branch handling (stall vs predict not-taken vs a simple predictor); max clock frequency after Yosys synthesis.
- **Verification:** `riscv-tests`, cocotb testbenches, comparing every instruction against the Spike simulator.
- **You learn:** pipelining, hazards, control logic and verification.

### 2.2 `rv-extensions`: grow the core
- **Build:** the M extension (multiply/divide), CSRs and interrupts, then the C extension (compressed instructions). Run a small RTOS or a bare-metal program that prints to a UART.
- **Experiments:** single-cycle vs multi-cycle vs pipelined multiplier (area vs speed); code size with vs without compressed instructions.

### 2.3 `ooo-core`: an out-of-order superscalar CPU
- **Build:** a cycle-accurate C++ simulator (register renaming, reorder buffer, reservation stations, load/store queue), then RTL for the core parts.
- **Experiments:** IPC vs reorder buffer size, issue width and number of physical registers; where adding more stops helping.
- **You learn:** how modern CPUs such as Apple's M5 cores work.

## Track B: Architecture simulation

### 2.4 `branch-predictor-lab`
- **Build:** predictors in ChampSim with real traces: bimodal → gshare → tournament → perceptron → TAGE.
- **Experiments:** MPKI and IPC vs storage budget (8 KB vs 64 KB); which programs break which predictors.
- **You learn:** how architecture research is done, with results in minutes.

### 2.5 `cache-and-memory-lab`
- **Build:** replacement policies (LRU, SRRIP, Hawkeye); prefetchers (next-line, stride, Best-Offset); a multicore coherence simulator (MSI → MESI → MOESI).
- **Experiments:** miss rate vs associativity and policy; prefetcher accuracy and coverage; coherence traffic vs number of cores.
- **Bonus:** microbenchmarks that measure your M5's cache sizes and latencies, compared with your simulator.

## Track C: Accelerators

### 2.6 `systolic-accelerator`: a TPU-style matrix multiply unit ⭐
- **Build:** an int8 systolic array in RTL (4×4 → 16×16) with on-chip buffers and a DMA engine. Run matmuls from your local-llm model on it.
- **Experiments:** weight-stationary vs output-stationary vs row-stationary; array size vs utilization; buffer size vs bandwidth; roofline vs the M5 GPU.
- **You learn:** how AI chips are designed.

### 2.7 `tiny-gpu`: a small SIMT GPU
- **Build:** a GPU core in RTL with a warp scheduler, SIMT execution, a divergence mask stack and shared memory. Write your own instruction set and assembler.
- **Experiments:** cost of divergence; number of warps vs latency hiding; memory coalescing on vs off.

## Track D: Real hardware

### 2.8 `fpga-soc`: your design on a real board
- **Build:** RISC-V core + UART + timer + GPIO + systolic accelerator as an SoC on a Tang Nano 20K or ULX3S. Boot a C program, then run tiny-model inference.
- **Tools:** Yosys, nextpnr, openFPGALoader, optionally LiteX.
- **Experiments:** LUTs, block RAM and DSP use vs clock frequency; inference speed on the FPGA vs your Mac.

### 2.9 `rtl-to-gds`: design a real chip ⭐
- **Build:** the full ASIC flow with OpenLane 2 on SkyWater 130 nm: synthesis → floorplan → placement → clock tree → routing → DRC/LVS signoff → GDSII.
- **Experiments:** area and power vs target frequency; pipelining vs timing; synthesis strategies.
- **Real silicon:** submit a small design to **Tiny Tapeout** and get a fabricated chip back a few months later, for roughly a few hundred dollars.

## Track E: Verification and transistor level

### 2.10 `formal-and-verification`
- **Build:** formally verify a FIFO, an arbiter, then your CPU with SymbiYosys and riscv-formal; a UVM-style cocotb testbench with randomized tests and coverage.
- **Experiments:** how many planted bugs each method finds.
- **You learn:** verification, about half of all chip engineering jobs.

### 2.11 `transistor-level`: analog and custom circuits
- **Build:** on Sky130, an inverter, NAND gate, ring oscillator, 6T SRAM cell and sense amplifier, using Xschem, ngspice and Magic.
- **Experiments:** delay vs transistor sizing; SRAM noise margins; process corners and temperature.

## Suggested order

| Phase | Projects | Outcome |
|---|---|---|
| Month 1 | 2.0 → 2.1 | A working pipelined RISC-V CPU |
| Month 2 | 2.4 → 2.5 | Architecture research skills |
| Month 3 | 2.6 → 2.8 | An ML accelerator on a real FPGA |
| Month 4 | 2.9 + 2.10 | A verified design taped out on Tiny Tapeout |
| Advanced | 2.2, 2.3, 2.7, 2.11 | Out-of-order CPU, GPU, transistor level |

## Resources
- *Digital Design and Computer Architecture: RISC-V Edition* (Harris & Harris)
- *Computer Architecture: A Quantitative Approach* (Hennessy & Patterson)
- *Efficient Processing of Deep Neural Networks* (Sze et al.)
- Tiny Tapeout, OpenLane and ChampSim docs; the `tiny-gpu` and `riscv-formal` repos

---

# 3. Operating systems and distributed systems

## Setup on Mac (Apple Silicon)

| Tool | Purpose | Install |
|---|---|---|
| **QEMU** | Emulates RISC-V, x86 and ARM machines | `brew install qemu` |
| **RISC-V GCC + GDB** | For xv6 and your own kernel | `brew tap riscv-software-src/riscv && brew install riscv-tools` |
| **Rust** | Kernel in Rust, systems code | `brew install rustup` |
| **Go** | Distributed systems (MIT 6.5840 uses it) | `brew install go` |
| **Linux VM** (OrbStack, UTM or Lima) | Kernel modules, eBPF, containers, `tc netem` | `brew install orbstack` |
| **Maelstrom** (Jepsen) | Runs distributed code under simulated network failures | Needs Java, graphviz, gnuplot |
| **Docker / k3d** | Multi-node clusters locally | OrbStack includes Docker |

## Operating systems

### 3.1 `userland-systems`: warm-up, runs natively on Mac
- **Build:** a Unix shell (pipes, redirection, job control), your own `malloc`, a user-space threads library with a scheduler, a thread pool.
- **Experiments:** allocator designs (free list vs size classes vs slabs) vs the system allocator and mimalloc; green-thread vs OS-thread context-switch cost.

### 3.2 `xv6-labs`: hacking a teaching OS ⭐
- **Build:** the MIT 6.1810 labs on xv6-riscv in QEMU: system calls, page tables, traps, copy-on-write fork, multithreading, locks, file system, `mmap`, network driver.
- **Experiments:** one big lock vs per-CPU locks; memory saved by COW fork; buffer cache size.

### 3.3 `kernel-from-scratch`: your own OS
- **Build:** a RISC-V kernel in C or Rust: boot → UART → interrupts and timer → paging → processes and scheduler → system calls → simple file system → shell. (For x86, follow *Writing an OS in Rust*.)
- **Experiments:** round-robin vs MLFQ vs lottery vs EEVDF-like scheduling; page-replacement policies.
- **Connection:** run it on your own `rv32i-core` from the chip track.

### 3.4 `tiny-vmm`: your own hypervisor
- **Build:** a minimal VMM with Apple's **Hypervisor.framework** booting your arm64 kernel, with emulated UART and timer.
- **Experiments:** VM exit cost; trapping every device access vs a virtio-style queue.

### 3.5 `mini-container`: Docker from scratch (Linux VM)
- **Build:** a container runtime with namespaces, cgroups v2, overlayfs and `pivot_root`; pull and run real OCI images.
- **Experiments:** container vs VM startup time; cgroup limit enforcement under load.

### 3.6 `file-systems-lab`
- **Build:** a FUSE file system: simple → journaling → log-structured.
- **Experiments:** crash consistency (kill at random points, check corruption); small vs large files; write amplification.
- **Also:** observe the Linux kernel with eBPF (`bpftrace`).

## Distributed systems

### 3.7 `gossip-glomers`: quick start ⭐
- **Build:** Fly.io's Maelstrom challenges: echo, unique IDs, broadcast under partitions, grow-only counter, Kafka-style log, transactional KV.
- **Experiments:** flooding vs tree vs gossip broadcast (messages per op, latency); behavior under partitions.

### 3.8 `raft-kv`: consensus from scratch ⭐
- **Build:** MIT 6.5840 labs in Go: MapReduce → Raft (election, replication, persistence, snapshots) → fault-tolerant KV → sharded KV with migration.
- **Experiments:** election timeout vs recovery time; batching and pipelining vs throughput; reads through the log vs ReadIndex vs leases; run tests thousands of times.

### 3.9 `storage-engine`: a mini-RocksDB
- **Build:** WAL, skip-list memtable, SSTables, bloom filters, leveled vs size-tiered compaction; then a B+ tree.
- **Experiments:** read, write and space amplification for LSM vs B+ tree; bloom bits per key; compaction strategies.

### 3.10 `dynamo-kv`: an eventually consistent store
- **Build:** consistent hashing with virtual nodes, N/R/W quorums, vector clocks, hinted handoff, Merkle anti-entropy, SWIM membership.
- **Experiments:** latency vs consistency as R and W change; stale read rate; recovery after failures and partitions.

### 3.11 `distributed-transactions`
- **Build:** 2PC, then a Percolator/Spanner-style design with MVCC, snapshot isolation and a timestamp oracle. Check histories with Jepsen's **Elle**.
- **Experiments:** throughput vs conflict rate; deadlock detection vs wound-wait.

### 3.12 `deterministic-sim-testing`: break your own systems
- **Build:** a FoundationDB/TigerBeetle-style deterministic simulator controlling time, network, disk and randomness from one seed. Run your Raft and Dynamo stores in it.
- **Experiments:** seeds needed to find planted bugs; simulation speed vs real time.

### 3.13 Stretch projects
- **`crdt-editor`:** a local-first collaborative editor with CRDTs (RGA vs Fugue).
- **`mini-kafka`:** a partitioned, replicated log with consumer groups.
- **`mini-k8s`:** a scheduler plus reconciliation-loop controllers.

### 3.14 `distributed-training`: connects to local-llm ⭐
- **Build:** data-parallel training of local-llm across processes, then across two Macs (MLX distributed). Implement a parameter server, then ring all-reduce over sockets.
- **Experiments:** parameter server vs ring all-reduce; gradient compression; synchronous vs asynchronous updates.

## Suggested order

| Phase | Projects | Outcome |
|---|---|---|
| Month 1 | 3.1 → 3.2 | Strong OS fundamentals |
| Month 2 | 3.7 → 3.8 | Raft and a fault-tolerant KV store |
| Month 3 | 3.9 → 3.10 | Storage engine and a Dynamo-style store |
| Month 4 | 3.3 → 3.5 | Your own kernel and a container runtime |
| Month 5 | 3.11 → 3.12 | Transactions and deterministic simulation testing |
| Capstone | 3.4, 3.14 | Hypervisor and distributed training for local-llm |

## Resources
- *Operating Systems: Three Easy Pieces* (OSTEP, free online)
- The xv6 book and MIT 6.1810
- *Designing Data-Intensive Applications* (Kleppmann)
- MIT 6.5840, the Raft paper, *Database Internals* (Petrov)
- Papers: Dynamo, Spanner, Percolator, Bigtable, Chubby, FoundationDB simulation testing

---

# 4. Embedded systems, hardware and robotics

## Toolkit

**Software (runs on Mac):** PlatformIO / ESP-IDF / Arduino for firmware, KiCad for PCBs, PulseView (sigrok) for the logic analyzer, Fusion 360 / Onshape / FreeCAD for 3D models, Webots and ArduPilot SITL for simulation, Docker/OrbStack for ROS 2 and Gazebo, MuJoCo for robot simulation.

**Hardware to start:** ESP32-S3 and RP2040/Pico 2 dev boards, a multimeter, a Pinecil soldering iron, a cheap 8-channel logic analyzer, breadboards and a sensor kit. Later: a bench power supply, an oscilloscope and a 3D printer.

## Tier 1: Electronics, firmware, PCBs

### 4.1 `usb-power-meter`: measure the power your Mac uses while training
- **Build:** inline USB-C meter with an INA226 + RP2040 + OLED, logging over USB, decoding USB Power Delivery messages; then your own PCB.
- **Experiments:** calibration error vs a multimeter; sampling rate vs spikes caught; your Mac's power during local-llm training, MLX vs PyTorch, in joules per token.
- **Skills:** analog front-ends, ADCs, calibration, USB protocols, a first PCB.

### 4.2 `custom-keyboard`: a mechanical keyboard from scratch
- **Build:** KiCad PCB with key matrix, RP2040, hot-swap sockets, USB-C. Your own firmware: matrix scanning, debouncing, USB HID; then a split Bluetooth version.
- **Experiments:** debounce algorithms vs latency (measured with a photodiode and logic analyzer); scan rate vs power on the wireless version.
- **Skills:** PCB layout, USB HID, low-level firmware, product polish.

### 4.3 `pico-logic-analyzer`: build your own measurement tool
- **Build:** logic analyzer and simple oscilloscope using RP2040 PIO + DMA, streaming over USB to your own desktop UI, with I2C/SPI/UART decoders.
- **Experiments:** max sample rate before DMA or USB is the bottleneck; aliasing on a real signal.
- **Skills:** high-speed capture, DMA, USB bulk transfers, signal theory.

## Tier 2: Signals, RF and sensing

### 4.4 `sound-locator`: turns toward whoever is speaking
- **Build:** a 4-mic array estimating direction from arrival-time differences (GCC-PHAT), with a pan/tilt servo mount pointing a camera or laser.
- **Experiments:** mic spacing vs accuracy; sample rate vs angular resolution; effect of room echoes; an ML sound-type classifier.
- **Skills:** array DSP, cross-correlation, synchronized sampling.

### 4.5 `satellite-ground-station`: receive images from space
- **Build:** RTL-SDR + homemade QFH or V-dipole antenna; decode **Meteor-M** weather images (the older NOAA APT satellites are retired); ADS-B aircraft tracking; a motorized az/el rotator following TLE orbit predictions.
- **Experiments:** antenna designs vs SNR; fixed vs tracking antenna; LNA gain.
- **Skills:** radio and SDR, antennas, orbital mechanics, precise motor positioning.

### 4.6 `thermal-vision`: thermal camera with ML upscaling
- **Build:** MLX90640 (32×24) + ESP32-S3 + display; train a guided super-resolution model on your Mac; detect people or heat sources.
- **Experiments:** bilinear vs your model; fps vs accuracy on device; temperature accuracy vs a reference.
- **Skills:** multi-sensor fusion, TinyML, image processing.

## Tier 3: Motion and control

### 4.7 `haptic-knob`: a programmable motor-driven knob
- **Build:** BLDC motor + magnetic encoder + driver with your own **field-oriented control (FOC)**; software detents, end stops, springiness and friction. (Inspired by the open-source SmartKnob.)
- **Experiments:** trapezoidal drive vs FOC; current loop rate vs haptic crispness.
- **Skills:** brushless motor control, used in drones and robot joints.

### 4.8 `ball-balancing-plate`: vision plus control
- **Build:** a servo- or stepper-tilted plate with a camera above; vision tracks the ball, a controller centers it or traces patterns.
- **Experiments:** PID vs LQR vs MPC; camera fps and latency vs stability; RL controller (sim then real) vs classical.
- **Skills:** control theory, system identification, real-time vision.

### 4.9 `pen-plotter`: motion planning and a G-code interpreter
- **Build:** a 2-axis plotter or wall polargraph with steppers; your own G-code interpreter and motion planner; image-to-path software.
- **Experiments:** trapezoidal vs S-curve acceleration; microstepping vs resolution; path ordering (traveling salesman) vs drawing time.
- **Skills:** steppers, kinematics, trajectory planning.

## Tier 4: Robotics

### 4.10 `micromouse`: a maze-solving robot
- **Build:** a small robot on your own PCB with IR wall sensors, encoder gearmotors and an IMU; explores, maps, then races the fastest route.
- **Experiments:** flood-fill vs A*; straight vs diagonal paths; speed and acceleration limits vs crash rate.
- **Skills:** compact robot design, odometry, mapping, search.

### 4.11 `quadruped-rl`: a walking robot that learns its gait
- **Build:** an 8- or 12-servo quadruped (3D printed or Petoi-style); model it in **MuJoCo**, train a walking policy with RL, transfer to the real robot.
- **Experiments:** hand-tuned vs learned gait; domain randomization vs sim-to-real success; policy size vs onboard inference time.
- **Skills:** simulation, RL, sim-to-real transfer.

### 4.12 `chess-robot`: the capstone
- **Build:** camera reads the board, an engine (yours or Stockfish) picks a move, a robot arm or a hidden magnetic gantry makes it; add voice commands.
- **Experiments:** board recognition across lighting; IK accuracy vs servo quality; arm vs gantry speed and reliability.
- **Skills:** vision, ML, kinematics, mechanical design, system integration.

## Skills each project builds

| Skill | 4.1 | 4.2 | 4.3 | 4.4 | 4.5 | 4.6 | 4.7 | 4.8 | 4.9 | 4.10 | 4.11 | 4.12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PCB design | ● | ● | ● | | | | ● | | | ● | | |
| Low-level firmware | ● | ● | ● | ● | | ● | ● | | ● | ● | | |
| Signal processing | ● | | ● | ● | ● | | | | | | | |
| Radio and wireless | | ● | | | ● | | | | | | | |
| Machine learning | | | | ● | | ● | | ● | | | ● | ● |
| Control theory | | | | | ● | | ● | ● | ● | ● | ● | ● |
| Mechanical design | | ● | | ● | ● | | ● | ● | ● | ● | ● | ● |
| Robotics and planning | | | | | | | | | ● | ● | ● | ● |

## Suggested order

| Phase | Projects | Outcome |
|---|---|---|
| Month 1 | 4.1 → 4.3 | A first PCB and your own measurement tool |
| Month 2 | 4.2 → 4.7 | A product-quality PCB and brushless motor control |
| Month 3 | 4.4 → 4.6 | Signal processing and sensing |
| Month 4 | 4.8 → 4.9 | Control theory and motion planning |
| Month 5 | 4.5 → 4.10 | Radio and a competition robot |
| Month 6+ | 4.11 → 4.12 | A walking robot and the chess robot capstone |

## Resources
- *Practical Electronics for Inventors*; *The Art of Electronics* (Horowitz & Hill)
- *Making Embedded Systems* (Elecia White)
- Phil's Lab (YouTube) for KiCad and PCB design
- *Probabilistic Robotics* (Thrun et al.); Brian Douglas's control theory videos
- MuJoCo, ROS 2 and Hugging Face LeRobot docs

---

# How the tracks connect

- **ML ↔ chips:** run your `local-llm` matmuls on your `systolic-accelerator`, then the whole model on your `fpga-soc`.
- **Chips ↔ OS:** boot `kernel-from-scratch` on your own `rv32i-core`.
- **OS ↔ ML:** `distributed-training` trains `local-llm` across processes and Macs.
- **ML ↔ embedded:** `thermal-vision`, `sound-locator`, `quadruped-rl` and `chess-robot` reuse your model training and compression skills.
- **Embedded ↔ ML:** `usb-power-meter` measures the energy cost of your own training runs.

Taken together, that covers every layer, from transistors up to distributed AI and robots.
