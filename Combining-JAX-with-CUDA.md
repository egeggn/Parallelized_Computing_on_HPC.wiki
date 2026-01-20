JAX is a XLA-accelarated python package, optimised for GPU usage. 

Start an interactive session within a GPU node,

`$ salloc --partition=gpu --gres=gpu:1 `

and check the CUDA version necessities of the hardware (of the installed Nvidia graphic cards)

`$ nvidia-smi` 

It should show something like this 

<img width="641" height="267" alt="image" src="https://github.com/user-attachments/assets/ef8132d8-690d-483c-b0fe-726abe22ce32" />


In our case, the CUDA versions that would be compatible with the mounted hardware would be CUDA versions 12.x. If you install _jax[cuda11]_ or _jax[cuda13]_ on your local device or your virtual environment, this will lead to several version clashes with the CUDA installed on the hardware. 

The cleanest way to deal with such problems is to start by creating a virtual environment from scratch and loading packages with specific versions only. One can specify the necessary packages with their corresponding versions all together listed in a .yml (yaml) script. In the following we will be using _conda_

`name: jax_gpu_train
channels:
  - nvidia
  - conda-forge
  - defaults
dependencies:
  - python=3.11
  - pip
  - nvidia::cuda-nvcc=12.4  # Matches your cluster's hardware capability
  - gxx_linux-64            # Essential for XLA to compile C++ kernels
  - pip:
      - --find-links https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
      - "jax[cuda12]"   # The "cuda12_pip" flag is the most robust for wheels
      - flax
      - optax
      - chex
      - numpy
      - scipy
      - pandas

      # Plotting / visualization
      - matplotlib
      - seaborn

      # Utilities
      - tqdm
      - qutip
      - git+https://github.com/BirkhoffG/jax-dataloader.git`
