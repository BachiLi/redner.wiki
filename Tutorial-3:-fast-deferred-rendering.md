Redner renders the images using the path tracing algorithm. While it generates physically-plausible results by simulating inter-surface reflections and occlusions, it is a slow algorithm. For some applications, it is desirable to have a fast approximation. We can achieve this through a technique called deferred rendering. Redner supports outputting not just the color, but various attributes of the intersections between camera ray and the scene. We can render these attributes into a "G-buffer" and perform lighting on the G-buffer in PyTorch.

This tutorial perform a similar task of the previous one. We again want to estimate the pose of a teapot. The target image is

![](https://user-images.githubusercontent.com/951021/52172348-8d60dd00-273b-11e9-9a7e-76dcc0cb6bd1.png)

where the initial guess is

![](https://user-images.githubusercontent.com/951021/52172354-a1a4da00-273b-11e9-9a8a-09e004b026fc.png)

The beginning of the 