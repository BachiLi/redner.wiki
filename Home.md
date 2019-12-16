**Redner** is a differentiable renderer. It takes a 3D scene, including geometry, materials, camera, light sources, represented by PyTorch/TensorFlow tensors, and outputs an image, also represented as a PyTorch/TensorFlow tensor. It provides necessary machinery for correctly propagating the gradients of the output image to the scene parameters. For the theory behind redner, please consult our paper ["Differentiable Monte Carlo Ray Tracing through Edge Sampling"](https://people.csail.mit.edu/tzumao/diffrt/). This page is a tutorial for using redner. It is still work in progress. Please let us know what to improve through email (tzumao@mit.edu) or Github issues.

### [[Installation]]
## New Tutorials with Google Colab
### Hello redner!
![hello_redner](https://user-images.githubusercontent.com/951021/70835426-ec5a9e00-1db1-11ea-9a51-67ad0af1014b.png)  
How to load an object and render it in redner.  
[PyTorch](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/hello_redner.ipynb)
[TensorFlow](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/hello_redner_tensorflow.ipynb)

### Pose estimation
![pose_estimation](https://user-images.githubusercontent.com/951021/70459582-53eab380-1a69-11ea-90cf-c9db84b8f86c.png)  
How to optimize the pose of an object using redner.  
[PyTorch](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/pose_estimation.ipynb)
[TensorFlow](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/pose_estimation_tensorflow.ipynb)

### Fast local shading
![local_shading](https://user-images.githubusercontent.com/951021/70837405-6a21a800-1db8-11ea-80fe-8d5923a2947e.png)  
How to do local lighting using deferred rendering in redner.  
[PyTorch](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/fast_local_shading.ipynb)
[TensorFlow](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/fast_local_shading_tensorflow.ipynb)

### Background images and color spaces
![background](https://user-images.githubusercontent.com/951021/70837886-7dce0e00-1dba-11ea-962b-d0bdf8aa813d.png)  
How to blend the rendering output with a background image, and why you should do it in the linear color space.  
[PyTorch](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/background_and_color_space.ipynb)
[TensorFlow](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/background_and_color_space_tensorflow.ipynb)

### Physically-based rendering in redner
![pathtracing](https://user-images.githubusercontent.com/951021/70459978-2ce0b180-1a6a-11ea-9eb8-5e1d0e8003f7.png)  
How to do physically-based rendering using path tracing in redner.  
[PyTorch](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/pathtracing.ipynb)
[TensorFlow](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/pathtracing-tensorflow.ipynb)

### Materials, textures, and lighting in redner
![material](https://user-images.githubusercontent.com/951021/70836703-fb434f80-1db5-11ea-880e-0561997b21a0.png)  
Redner's material and light source models.  
[PyTorch](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/material_and_lights.ipynb)
[TensorFlow](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/material_and_lights_tensorflow.ipynb)

### Camera models in redner
![camera_model](https://user-images.githubusercontent.com/951021/70664131-a9b48c80-1c1e-11ea-90f3-7e84d83d952f.png)   
Redner's camera models.  
[PyTorch](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/camera_model.ipynb)
[TensorFlow](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/camera_model_tensorflow.ipynb)

### Batch rendering
![batch_rendering0](https://user-images.githubusercontent.com/951021/70836301-9dface80-1db4-11ea-8405-90dbdcdf4028.png) ![batch_rendering1](https://user-images.githubusercontent.com/951021/70836303-9f2bfb80-1db4-11ea-9f23-ace85faa98c7.png)  
Batch rendering in redner.  
[PyTorch](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/batch_rendering.ipynb)
[TensorFlow](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/batch_rendering_tensorflow.ipynb)

### 3DMM face fitting
![3dmm](https://user-images.githubusercontent.com/951021/70872537-b5c18680-1f5d-11ea-9e4d-31afa7fa6615.png)  
How to fit a face to a target image using a PCA-based 3D morphable model.  
This tutorial doesn't run on Colab since you'll need to agree with the Basel face model's license term.  
[PyTorch](https://nbviewer.jupyter.org/github/BachiLi/redner/blob/master/tutorials/3dmm.ipynb)
[TensorFlow](https://nbviewer.jupyter.org/github/BachiLi/redner/blob/master/tutorials/3dmm_tensorflow.ipynb)

## Documentation

https://redner.readthedocs.io/en/latest/

## Old Tutorials
### [[[Legacy] Tutorial 1: optimizing a single triangle]]
### [[[Legacy] Tutorial 2: pose estimation]]
### [[Tutorial 3: materials and textures]] (WIP)
### [[[Legacy] Tutorial 4: fast deferred rendering]]
### [[[Legacy] Tutorial 5: coarse-to-fine estimation]]
### [[Tutorial 6: adversarial examples]] (WIP)