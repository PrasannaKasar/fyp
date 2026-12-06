"""Chapter 6: Edge Device Simulation and Experimental Setup."""


def build(R, root):
    F = root / "report" / "figures"
    R.chapter_heading("Edge Device Simulation and Experimental Setup")
    R.para("Physical devices were not used. Instead, three classes of edge device were simulated with Docker "
           "containers whose memory and CPU are limited by the Linux kernel. This chapter describes the simulation, "
           "the benchmark run inside it, the technology stack and the experimental environment.")

    R.section("Why Docker Containers")
    R.para("The control-group profiles of Section 4.6 limit memory and cores but run in the host’s software "
           "environment, which contains PyTorch and every other library of the project. A real device would ship only "
           "what it needs. Docker [@docker] provides both properties at once: a container image holds exactly the "
           "runtime of one pipeline, and the same kernel mechanism (control groups version 2) enforces the memory "
           "and CPU limits. An image can also be rebuilt and run identically on any Linux machine, which makes the "
           "simulation reproducible by others.")

    R.section("Device Images")
    R.para("Two images were built from the same slim Python base image. The **edge image** (fyp-edge:ort) contains "
           "only ONNX Runtime, the tokenizers library, FAISS and NumPy; it is the runtime of the proposed pipeline. "
           "The **baseline image** (fyp-edge:torch) adds PyTorch (CPU build) and Hugging Face Transformers [@hftransformers] "
           "and runs the PyTorch encoders of the DPR and quantized-index pipelines. Library versions are pinned so "
           "that the images are reproducible. The edge image occupies 551 MB on disk and the baseline image 1.91 GB.",
           keep=True)
    R.code("""# edge/docker/Dockerfile.ort - edge runtime: ONNX Runtime + FAISS, no PyTorch
FROM python:3.14-slim
RUN pip install --no-cache-dir onnxruntime==1.32.0 tokenizers==0.23.3 \\
    faiss-cpu==1.16.0 numpy==2.5.5
COPY bench_edge.py /app/bench_edge.py
ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /app""")

    R.section("Resource Limits and Isolation")
    R.para("Each benchmark runs in a fresh container started with the limits of Table 6.1 (Figure 6.1). Setting the "
           "swap limit equal to the memory limit disables swapping, so a process that needs more memory than the "
           "device has is killed by the kernel instead of slowing down, exactly as on a phone or a board without "
           "swap. The container has no network, and the data folder (models and indexes) and the question file are "
           "mounted read-only.", keep=True)
    R.table("Docker settings of the three simulated devices.",
            ["Device", "--memory / --memory-swap", "--cpuset-cpus", "Threads"],
            [["iot-512m", "512m / 512m", "0", "1"], ["pi4-4g", "4g / 4g", "0-3", "4"],
             ["phone-6g", "6g / 6g", "0-7", "8"]],
            widths_mm=[30, 56, 36, 24], align="lccc")
    R.figure(F / "d7_docker_setup.png", "Docker edge-device simulation on the host laptop.", 150)
    R.para("The limits were verified before use. Inside a 512 MB container the kernel reported memory.max = "
           "536,870,912 bytes, memory.swap.max = 0 and a CPU quota of one core, and a test program that allocated "
           "700 MB was killed with exit status 137. The benchmark driver records any exit status of 137 as "
           "“out of memory”.")

    R.section("Benchmark Procedure")
    R.para("Inside each container a benchmark script runs one complete pipeline. It records the resident memory at "
           "start, loads the encoder (ONNX Runtime session or PyTorch model file) and the index, recording the "
           "memory after each step, and then processes questions one at a time as a user would type them: "
           "tokenisation, encoding and a top-100 search. After 20 warm-up questions, 300 NQ development questions "
           "are timed. For each run it reports the median encode time, the median search time, the median and 95th "
           "percentile of the total time per query, the peak resident set size of the process (VmHWM) and the "
           "control group’s peak memory. The number of threads of ONNX Runtime, PyTorch and FAISS equals the "
           "number of cores of the device.")

    R.section("Pipelines and Stand-In Indexes")
    R.para("Twelve pipelines were run on each of the three devices, 36 runs in total (Table 6.2): the four encoders "
           "alone, to isolate their cost, and eight complete pipelines over one million passages.", keep=True)
    R.table("Pipelines benchmarked in the Docker devices.",
            ["Pipeline", "Image", "Encoder", "Index (1M passages)"],
            [["DPR baseline", "torch", "PyTorch FP32", "Flat FP32"],
             ["Quantized index [@tan]", "torch", "PyTorch FP32", "QHNSW-PQ96"],
             ["Old INT8", "torch", "PyTorch INT8 (dynamic)", "QHNSW-PQ96"],
             ["ONNX FP32", "ort", "ONNX FP32", "QHNSW-PQ96"],
             ["Ours", "ort", "ONNX INT8-mixed2", "QHNSW-PQ96"],
             ["Ours + PQ", "ort", "ONNX INT8-mixed2", "PQ96 (exhaustive)"],
             ["Ours + HNSW", "ort", "ONNX INT8-mixed2", "HNSW-INT8"],
             ["Encoders alone (5)", "both", "each encoder above + INT8 per-channel", "none"]],
            widths_mm=[40, 18, 56, 46])
    R.para("The one-million-passage indexes of the baseline study were not available on the machine used for this "
           "part of the work. Stand-in indexes of exactly the same types and sizes were therefore built from "
           "synthetic vectors, drawn independently per dimension with the mean and standard deviation of 2,000 real "
           "DPR passage vectors. The memory an index needs, and its file size, depend only on its type and the "
           "number of vectors: the stand-ins match the real indexes to the byte per vector (3,072 bytes for the flat "
           "index, 96.8 for PQ96, 1,040 for HNSW-INT8 and 118.2 for QHNSW-PQ96). Search time is approximate, because "
           "it depends somewhat on how the data is distributed, and no accuracy is measured on these indexes.")

    R.section("Storage Accounting")
    R.para("Docker cannot cap a container’s disk usage on the ext4 file system of the host, so storage was "
           "measured rather than enforced. The storage a device needs for a pipeline is the unpacked runtime image "
           "plus the encoder file plus the index file.")

    R.section("Technology Stack")
    R.table("Technology stack.",
            ["Layer", "Technology", "Used for"],
            [["Language", "Python 3.12 (baseline), 3.14 (extension)", "All pipelines and analysis"],
             ["Models", "PyTorch [@pytorch], Hugging Face Transformers", "DPR encoders, FP16/INT8 baseline"],
             ["Edge inference", "ONNX 1.23, ONNX Runtime 1.32 [@onnxrt]", "Export, INT8 quantization, inference"],
             ["Tokenisation", "Hugging Face tokenizers 0.23", "Stand-alone tokenizer on the device"],
             ["Vector search", "FAISS 1.16 (CPU) [@faiss_lib]", "All index variants"],
             ["Numerics, plots", "NumPy 2.5, Matplotlib 3.11", "Evaluation, figures"],
             ["Corpus building", "pyahocorasick", "Answer-string matching (first subset version)"],
             ["GPU compute", "Kaggle notebooks (NVIDIA T4)", "Passage embedding"],
             ["Isolation", "Docker 29 (cgroup v2), systemd-run, taskset", "Device simulation"],
             ["Version control", "Git, GitHub", "Code and results"]],
            widths_mm=[30, 66, 64])

    R.section("Experimental Environment")
    R.table("Hardware and software environment.",
            ["Item", "Value"],
            [["Host CPU", "Intel Core Ultra 7 155H, 16 cores / 22 threads (hybrid performance and efficiency cores)"],
             ["Host RAM, OS", "14 GB; Ubuntu 26.04 LTS, Linux 7.0"],
             ["GPU (embedding)", "NVIDIA Tesla T4 on Kaggle, PyTorch 2.11 with CUDA 13.0"],
             ["Extension libraries", "torch 2.15.0 (CPU), transformers 5.25.1, onnxruntime 1.32.0, faiss-cpu 1.16.0"],
             ["Models", "facebook/dpr-question_encoder-single-nq-base, facebook/dpr-ctx_encoder-single-nq-base"],
             ["Data", "DPR Wikipedia passages (psgs_w100, 21,015,324 passages); NQ development set (6,489 "
              "questions, Tevatron); NQ test questions (3,610) for calibration and layer selection"]],
            widths_mm=[38, 122])

    R.section("Reproducibility")
    R.para("Every number in Chapter 7 is read from a file in the results/ folder, and the scripts that produce "
           "each file are listed in Appendix I. Random choices (subset sampling, training samples for the indexes, "
           "calibration and analysis questions) use fixed seeds. The Docker images are built from pinned "
           "versions, so the edge simulation can be repeated on another Linux machine with Docker. The baseline "
           "drivers and the Docker driver resume from their JSON Lines files and skip finished runs.")
