JAX is a XLA-accelarated python package, optimised for single or multiple GPU usage. 

## "What could possibly go wrong?"

Importing the latest JAX version using e.g. pip might end up in a version clash disaster. The reason for this is that many sub-packages on jaxlib and the CUDA end are very sensitive when it comes to version compatibilities. First and foremost, one has to install the jax version depending on the CUDA version of the Nvidia hardware installed on the cluster. Only then, the right jaxlib packages will be installed that assure the right communication between jax and the CUDA device. Otherwise usually jax cannot "see" any CUDA-devices or GPUs delivering a typical error like `jax._src.xla_bridge:791: An NVIDIA GPU may be present on this machine, but a CUDA-enabled jaxlib is not installed. Falling back to cpu.` or `CUDA Error: No CUDA-capable device is detected in line 77.
Error: A GPU was not found.` 

One should avoid having other jax versions installed on ones local library or at least limit the access to these versions while sending a job to a cluster node.

Another possible pitfall is on the CUDA backend. Having some pre-installed CUDA software on the cluster does not necessarily mean that the devices will work with that. Potentially some sub-packages of nvidia/cuda like `cudnn`, `cusparse` or `ptxas` might be missing in the cluster's CUDA package. In these cases one will receive errors like `RuntimeError: Unable to load cuSPARSE. Is it installed?` or I the case of `ptxas` jax might detect a CUDA device yet be unable to allocate any memory for the task: `The NVIDIA driver's CUDA version is 12.4 which is older than the ptxas CUDA version (12.9.86). Because the driver is older than the ptxas version, XLA is disabling parallel compilation, which may slow down compilation. You should update your NVIDIA driver or use the NVIDIA-provided CUDA forward compatibility packages. W external/tsl/tsl/framework/bfc_allocator.cc:291] Allocator (GPU_0_bfc) ran out of memory trying to allocate 17.37MiB with freed_by_count=0. The caller indicates that this is not a failure, but this may mean that there could be performance gains if more memory were available. jax.errors.SimplifiedTraceback: For simplicity, JAX has removed its internal frames from the traceback of the following exception. Set JAX_TRACEBACK_FILTERING=off to include these.` 

So in short: A disaster!

In the following tutorial I present a systematic way of detecting the compatible CUDA and jax-cuda versions and installing everything while avoiding version clashes. 

## Finding the right hardware CUDA version

Start an interactive session within a GPU node,

`$ salloc --partition=gpu --gres=gpu:1`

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

## Checking the jax-cuda compatibilities

Now you can activate your conda environment 

`$ conda activate jax_gpu_env`

and check whether jax is installed according to the right version. 

`$ python 
 $ import jax
 $ jax.version()
`

## Additional safety within your batch script


## Running a test program on the CUDA device

In order to make sure that your jax libraries not only can detect available CUDA devices but also can allocate the necessary memory and also run computationally intensive calculations on the GPU, let us run a test program on the GPU node. In [jax_cuda_minimal_test.py](https://github.com/egeggn/Parallelized_Computing_on_HPC/blob/main/jax_cuda_minimal_test.py) we detect the available CUDA devices, and define large random matrices and compute the matrix product on a GPU and on a CPU and compare the runtime. If this code can run on the cluster, this means we have done everything correctly and you are ready to go. Have fun.
