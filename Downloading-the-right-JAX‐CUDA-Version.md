JAX is a XLA-accelarated python package, optimised for GPU usage. 

## Finding the Hardware CUDA version

Start an interactive session within a GPU node,

`$ salloc --partition=gpu --gres=gpu:1 `

and check the CUDA version necessities of the hardware (of the installed Nvidia graphic cards)

`$ nvidia-smi` 

It should show something like this 

<img width="641" height="267" alt="image" src="https://github.com/user-attachments/assets/ef8132d8-690d-483c-b0fe-726abe22ce32" />


In our case, the CUDA versions that would be compatible with the mounted hardware would be CUDA versions 12.x. If you install **jax[cuda11]** or **jax[cuda13]** on your local device or your virtual environment, this will lead to several version clashes with the CUDA installed on the hardware. 

## Creating a virtual environment using a .yaml file

The cleanest way to deal with such problems is to start by creating a virtual environment from scratch and loading packages with specific versions only. One can specify the necessary packages with their corresponding versions all together listed in a .yml (yaml) file. In the following we will be using **conda** to create a new environment based on the [jax_gpu_env.yml file](https://github.com/egeggn/Parallelized_Computing_on_HPC/blob/main/jax_gpu_env.yml) on this repo. 

By running `$ module avail` on the terminal, one can obtain a list of all the preinstalled modules on the HPC cluster. 

<img width="627" height="185" alt="image" src="https://github.com/user-attachments/assets/558f24ca-9141-4a41-bb2c-565a56153815" />

Here we see that anaconda is already installed on the cluster and can be used via `$ module load anaconda/2024-10`. Yet we also observe that there is a preinstalled CUDA package on the cluster. In our work flow, we will explicitly avoid using the preinstalled CUDA package, since it might contain subpackages that might clash with e.g. our local **jaxlib** sub package that we will install ourselves.

That is why in the yaml file, we explicitly define `- nvidia::cuda-nvcc=12.4` as a dependency. What this does is to download CUDA packages that match the hardware version, while possibly avoiding further version clashes with the jax libraries that we are also downloading.

In the yaml file we further specify the right jax-cuda version and the corresponding url for pip to download from. It is important that the url contains `https://storage.googleapis.com/jax-releases/jax_cuda_releases.html` and not `https://storage.googleapis.com/jax-releases/jax_releases.html` Because then pip might not be able to download some necessary jaxlib files that precisely connect JAX to the right CUDA version. 

Then simply run `$ conda env create -f jax_gpu_env.yml ` on the terminal. This will automatically create and configure an environment with the right jax and **jaxlib** packages. When installed correctly, **jaxlib** will contain the right libraries which enable the right communication between JAX and CUDA.  

## Checking the compatibilities

Now you can activate your conda environment 

`$ conda activate jax_gpu_env`

and check whether jax is installed according to the right version. 

`$ python 
 $ import jax
 $ jax.version()
`


