JAX is a XLA-accelarated python package, optimised for GPU usage. 

Start an interactive session within a GPU node,

`$ salloc --partition=gpu --gres=gpu:1 `

and check the CUDA version necessities of the hardware (of the installed Nvidia graphic cards)

`$ nvidia-smi` 

It should show something like this 

<img width="641" height="267" alt="image" src="https://github.com/user-attachments/assets/ef8132d8-690d-483c-b0fe-726abe22ce32" />


In our case, the CUDA versions that would be compatible with the mounted hardware would be CUDA versions 12.x. If you install **jax[cuda11]** or **jax[cuda13]** on your local device or your virtual environment, this will lead to several version clashes with the CUDA installed on the hardware. 

The cleanest way to deal with such problems is to start by creating a virtual environment from scratch and loading packages with specific versions only. One can specify the necessary packages with their corresponding versions all together listed in a .yml (yaml) file. In the following we will be using **conda** to create a new environment based on the [jax_gpu_env.yml file](https://github.com/egeggn/Parallelized_Computing_on_HPC/blob/main/jax_gpu_env.yml) on this repo. 

There we specify the right jax-cuda version and the corresponding url for pip to download from. It is important that the url contains `https://storage.googleapis.com/jax-releases/jax_cuda_releases.html` and not `https://storage.googleapis.com/jax-releases/jax_releases.html` Because then pip might not be able to download some necessary jaxlib files that precisely connect JAX to the right CUDA version. 

Simply run `$ conda env create -f jax_gpu_env.yml ` on the terminal. This will automatically configure an environment with the right jax, jaxlib and CUDA packages. 

