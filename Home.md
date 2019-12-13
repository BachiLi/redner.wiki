**Redner** is a differentiable renderer. It takes a 3D scene, including geometry, materials, camera, light sources, represented by PyTorch/TensorFlow tensors, and outputs an image, also represented as a PyTorch/TensorFlow tensor. It provides necessary machinery for correctly propagating the gradients of the output image to the scene parameters. For the theory behind redner, please consult our paper ["Differentiable Monte Carlo Ray Tracing through Edge Sampling"](https://people.csail.mit.edu/tzumao/diffrt/). This page is a tutorial for using redner. It is still work in progress. Please let us know what to improve through email (tzumao@mit.edu) or Github issues.

### [[Installation]]
## New Tutorials with Google Colab
### Hello redner!
![hello_redner](https://user-images.githubusercontent.com/951021/70459469-184fe980-1a69-11ea-99b2-44157425c0c0.png)  
How to load an object and render it in redner.  
[PyTorch](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/hello_redner.ipynb)
[TensorFlow](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/hello_redner_tensorflow.ipynb)

### Pose estimation
![pose_estimation](https://user-images.githubusercontent.com/951021/70459582-53eab380-1a69-11ea-90cf-c9db84b8f86c.png)  
How to optimize the pose of an object using redner.  
[PyTorch](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/pose_estimation.ipynb)
[TensorFlow](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/pose_estimation_tensorflow.ipynb)

### Fast local shading
![fast_local_shading](https://user-images.githubusercontent.com/951021/70459648-7a105380-1a69-11ea-9aa0-7caed57be12b.png)  
How to do local lighting using deferred rendering in redner.  
[PyTorch](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/fast_local_shading.ipynb)
[TensorFlow](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/fast_local_shading_tensorflow.ipynb)

### Physically-based rendering in redner
![pathtracing](https://user-images.githubusercontent.com/951021/70459978-2ce0b180-1a6a-11ea-9eb8-5e1d0e8003f7.png)  
How to do physically-based rendering using path tracing in redner.  
[PyTorch](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/pathtracing.ipynb)
[TensorFlow](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/pathtracing-tensorflow.ipynb)

### Materials, textures, and lighting in redner
![material](https://user-images.githubusercontent.com/951021/70460028-48e45300-1a6a-11ea-8d27-7cd98cfca174.png)  
Explains redner's material and light source models.  
[PyTorch](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/material_and_lights.ipynb)
[TensorFlow](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/material_and_lights_tensorflow.ipynb)

### Camera models in redner
![camera_model](https://user-images.githubusercontent.com/951021/70664131-a9b48c80-1c1e-11ea-90f3-7e84d83d952f.png)   
Explains redner's camera models.  
[PyTorch](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/camera_model.ipynb)
[TensorFlow](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/camera_model_tensorflow.ipynb)

### Batch rendering
![batch_rendering_0](https://user-images.githubusercontent.com/951021/70777577-0013ef00-1d35-11ea-9625-9bae06c47d7e.png) ![batch_rendering_1](https://user-images.githubusercontent.com/951021/70777579-01451c00-1d35-11ea-8d83-07e94ed0e7fc.png)  
Batch rendering in redner.  
[PyTorch](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/batch_rendering.ipynb)
[TensorFlow](https://colab.research.google.com/github/BachiLi/redner/blob/master/tutorials/batch_rendering_tensorflow.ipynb)

## Documentation

https://redner.readthedocs.io/en/latest/

## Old Tutorials
### [[Tutorial 1: optimizing a single triangle]]
### [[Tutorial 2: pose estimation]]
### [[Tutorial 3: materials and textures]] (WIP)
### [[Tutorial 4: fast deferred rendering]]
### [[Tutorial 5: coarse-to-fine estimation]]
### [[Tutorial 6: adversarial examples]] (WIP)