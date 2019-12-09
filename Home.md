**Redner** is a differentiable renderer. It takes a 3D scene, including geometry, materials, camera, light sources, represented by PyTorch/TensorFlow tensors, and outputs an image, also represented as a PyTorch/TensorFlow tensor. It provides necessary machinery for correctly propagating the gradients of the output image to the scene parameters. For the theory behind redner, please consult our paper ["Differentiable Monte Carlo Ray Tracing through Edge Sampling"](https://people.csail.mit.edu/tzumao/diffrt/). This page is a tutorial for using redner. It is still work in progress. Please let us know what to improve through email (tzumao@mit.edu) or Github issues.

### [[Installation]]
## New Tutorials with Google Colab
### Hello redner!  
How to load an object and render it in redner.  
[PyTorch](https://colab.research.google.com/drive/1CmEcEZY6aSHxBxXneUoZbppv0XQhtTol)
[TensorFlow](https://colab.research.google.com/drive/1_5JHTPv8MP6AOICjfgywFGLunPM7Cxtb)

### Pose estimation
How to optimize the pose of an object using redner.  
[PyTorch](https://colab.research.google.com/drive/1mFX-xIajaRBHxpXA6xyulXoilIAKQKqV)
[TensorFlow](https://colab.research.google.com/drive/1hvAwlqDaSNnnLCDP8WGMpQRdbB37-jtU)

### Fast local shading
How to do local lighting using deferred rendering in redner.  
[PyTorch](https://colab.research.google.com/drive/1WISHGzoMGRpdcYOljPpHndNL2tgkUhtJ)
[TensorFlow](https://colab.research.google.com/drive/12ShZd4uEaKePQzomYfEFLwssKsR-R3AM)

### Physically-based rendering in redner
How to do physically-based rendering using path tracing in redner.  
[PyTorch](https://colab.research.google.com/drive/1DHFffk4WfkIor7sQao29YNNDUFbIDTmq)
[TensorFlow](https://colab.research.google.com/drive/1e8iHJg8TI1lOcyvdnBllgpUlnClNx1Rt)

### Materials, textures, and lighting in redner
Explains redner's material and light source models.  
[PyTorch](https://colab.research.google.com/drive/1GozZBF4WAX9gr0_Bz2QFut58Fo9kPH7Z)

## Documentation

https://redner.readthedocs.io/en/latest/

## Old Tutorials
### [[Tutorial 1: optimizing a single triangle]]
### [[Tutorial 2: pose estimation]]
### [[Tutorial 3: materials and textures]] (WIP)
### [[Tutorial 4: fast deferred rendering]]
### [[Tutorial 5: coarse-to-fine estimation]]
### [[Tutorial 6: adversarial examples]] (WIP)