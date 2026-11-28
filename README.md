# CSE 252A · Computer Vision

My coursework for UC San Diego's CSE 252A in Fall 2025, covering image processing, 3D vision, and image classification.

## Projects

### A0 · Image Manipulation with NumPy

Implemented basic image operations, including color channel manipulation, geometric transformations, and mask-based compositing. Compared vectorized NumPy operations with a pixel-by-pixel implementation.

**Tags** · `Python` `NumPy` `Image Processing` `Vectorization`

### A1 · Image Formation and Photometric Stereo

Modeled camera projection and surface lighting. Estimated surface normals, albedo, and depth from images captured under different lighting, and compared reconstructions before and after removing specular highlights.

**Tags** · `Camera Geometry` `Surface Rendering` `Photometric Stereo` `3D Reconstruction`

### A2 · Image Filtering and Calibrated Stereo

Implemented image filtering, edge and corner detection, and template matching. Rectified stereo images using known camera parameters and used epipolar constraints to match features across views.

**Tags** · `Image Filtering` `Feature Detection` `Template Matching` `Stereo Rectification`

### A3 · Uncalibrated Stereo and Optical Flow

Built multiscale image representations and used SIFT and RANSAC to estimate epipolar geometry from feature matches. Rectified uncalibrated stereo pairs and implemented single-scale Lucas–Kanade optical flow.

**Tags** · `OpenCV` `SIFT` `RANSAC` `Epipolar Geometry` `Optical Flow`

### A4 · Image Segmentation and Classification

Used a Bayesian classifier for foreground segmentation. Compared k-nearest neighbors, PCA-based classification, and PyTorch neural networks on MNIST.

**Tags** · `Bayesian Classification` `Image Segmentation` `PCA` `PyTorch` `MNIST`

## Academic Integrity

This work is just to present my individual efforts to solve some of cv problems. Before using any of these works, please refer to Academic Integrity policies of respective schools.

## Jupyter Notebooks

- [A0 · Image Manipulation with NumPy](A0/CSE252A_FA25_assignment_0.ipynb)
- [A1 · Image Formation and Photometric Stereo](A1/CSE252A_FA25_assignment_1.ipynb)
- [A2 · Image Filtering and Calibrated Stereo](A2/CSE252A_FA25_assignment_2.ipynb)
- [A3 · Uncalibrated Stereo and Optical Flow](A3/CSE252A_FA25_assignment_3.ipynb)
- [A4 · Image Segmentation and Classification](A4/CSE252A_FA25_assignment_4.ipynb)
