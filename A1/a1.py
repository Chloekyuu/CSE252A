# %% [markdown]
# # CSE 252A Computer Vision I, FA 2025 - Assignment 1

# %% [markdown]
# Instructor: Ben Ochoa
# 
# Assigment due: Wed, Oct 22, 11:59 PM

# %% [markdown]
# **Name:** Xinzi Huang
# 
# **PID:** A69045697

# %% [markdown]
# ## Instructions
# 
# Please answer the questions below using Python in the attached Jupyter notebook and follow the guidelines below:
# 
# - This assignment must be completed **individually**. For more details, please follow the Academic Integrity Policy and Collaboration Policy on [Canvas](https://canvas.ucsd.edu).
# 
# - All the solutions must be written in this Jupyter notebook.
# 
# - You may use basic algebra packages (e.g. `NumPy`, `SciPy`, etc) but you are not allowed to use the packages that directly solve the problems. Feel free to ask the instructor and the teaching assistants if you are unsure about the packages to use.
# 
# - It is highly recommended that you begin working on this assignment early.
# 
# - You must **submit 3 files: the Notebook, the PDF and the python file** (i.e. the `.ipynb`, the `.pdf` and the `.py` files) on Gradescope. **You must mark each problem on Gradescope in the pdf.**
#     - To convert the notebook to PDF, you can choose one way below:
# 
#         - You may first export the notebook as HTML, and then print the web page as PDF
# 
#             - e.g., in Chrome: File $\rightarrow$ Save and Export Notebook as $\rightarrow$ "HTML"; or in VScode: Open the Command Palette by pressing Ctrl+Shift+P (Windows/Linux) or Cmd+Shift+P (macOS), search for Jupyter: Export to HTML
#     
#             - Open the saved web page and right click $\rightarrow$ Print... $\rightarrow$ Choose "Destination: Save as PDF" and click "Save")
# 
#         - If you have XeTex installed on your machine, you may directly export the notebook as PDF: e.g., in Chrome, File $\rightarrow$ Save and Export Notebook as $\rightarrow$ "PDF"
# 
#         - You may use [nbconvert](https://nbconvert.readthedocs.io/en/latest/install.html) to convert the ipynb file to pdf using the following command
#         `jupyter nbconvert --allow-chromium-download --to webpdf filename.ipynb`
# 
#     - To convert the notebook to python file, you can choose one way below:
# 
#         - You may directly export the notebook as py: e.g., in Chrome, File $\rightarrow$ Save and Export Notebook as $\rightarrow$ "Executable script"; or in VScode: Open the Command Palette and search for Jupyter: Export to Python Script
# 
#         - You may use [nbconvert](https://nbconvert.readthedocs.io/en/latest/install.html) to convert the ipynb file to python file using the following command
#     `jupyter nbconvert --to script filename.ipynb --output output_filename.py`
# 
# - Please make sure the content in each cell (e.g. code, output images, printed results, etc.) are clearly visible and are not cut-out or partially cropped in your final PDF file.
# 
# - While submitting on gradescope, please make sure to assign the relevant pages in your PDF submission for each problem.
# 
# **Late Policy:** Assignments submitted late will receive a 15% grade reduction for each 12 hours late (i.e., 30% per day). Assignments will not be accepted 72 hours after the due date. If you require an extension (for personal reasons only) to a due date, you must request one as far in advance as possible. Extensions requested close to or after the due date will only be granted for clear emergencies or clearly unforeseeable circumstances.

# %% [markdown]
# ## Problem 1: Geometry (16 points)
# 
# **Note:** The solution **must be** typed using Markdown or Latex, handwritten answers will not be accepted.
# 
# Consider a line in the 2D plane, whose equation is given by $a \tilde{x} + b \tilde{y} + c = 0$, where $\boldsymbol{\mathrm{l}} = (a, b, c)^\top$ and $\boldsymbol{\mathrm{x}} = (\tilde{x}, \tilde{y}, 1)^\top$. Noticing that $\boldsymbol{\mathrm{x}}$ is a homogeneous representation of $\tilde{\boldsymbol{\mathrm{x}}} = (\tilde{x}, \tilde{y})^\top$, we can view $\boldsymbol{\mathrm{l}}$ as a homogeneous representation of the line $a \tilde{x} + b \tilde{y} + c = 0$.  We see that the line is also defined up to a scale since $(a, b, c)^\top$ and  $\lambda (a, b, c)^\top$ with $\lambda \neq 0$ represents the same line.
# 
# 
# - 1.1 Prove $\boldsymbol{\mathrm{x}}^\top \boldsymbol{\mathrm{l}} + \boldsymbol{\mathrm{l}}^\top \boldsymbol{\mathrm{x}} = 0$, if a point $\boldsymbol{\mathrm{x}}$ in homogeneous coordinates lies on the homogeneous line $\boldsymbol{\mathrm{l}}$. [4 points]

# %% [markdown]
# 
# Answer: A point $\boldsymbol{\mathrm{x}}$ in homogeneous coordinates lies on the homogeneous line $\boldsymbol{\mathrm{l}}$ if and only if $\boldsymbol{\mathrm{x}}^\top \boldsymbol{\mathrm{l}} = \boldsymbol{\mathrm{l}}^\top \boldsymbol{\mathrm{x}} = 0$. Therefore, $\boldsymbol{\mathrm{x}}^\top \boldsymbol{\mathrm{l}} + \boldsymbol{\mathrm{l}}^\top \boldsymbol{\mathrm{x}} = 0 + 0 =0$.
# 

# %% [markdown]
# - 1.2 What is the line, in homogenous coordinates, joining the inhomogeneous points $\tilde{\boldsymbol{\mathrm{x}}}_1 = (3, 2)^\top$ and $\tilde{\boldsymbol{\mathrm{x}}}_2 = (4,-1)^\top$. [4 points]

# %% [markdown]
# Answer: 2D line joining two points in general position is (right) null space of matrix. For 3-vectors, the cross product is the (right) null space. Therefore,
# \begin{align*}
# \boldsymbol{\mathrm{l}} = \boldsymbol{\mathrm{x}}_1 \times \boldsymbol{\mathrm{x}}_2 &= \boldsymbol{\mathrm{x}}_1 \boldsymbol{\mathrm{x}}_2^\top - \boldsymbol{\mathrm{x}}_2 \times \boldsymbol{\mathrm{x}}_1^\top  = \begin{bmatrix} 3 \\ 2 \\ 1 \end{bmatrix} \begin{bmatrix} 4 & -1 & 1 \end{bmatrix} - \begin{bmatrix} 4 \\ -1 \\ 1 \end{bmatrix} \begin{bmatrix} 3 & 2 & 1 \end{bmatrix} \\
# &= \begin{bmatrix} 12 & -3 & 3 \\ 8 & -2 & 2 \\ 4 & -1 & 1 \end{bmatrix} - \begin{bmatrix} 12 & 8 & 4 \\ -3 & -2 & -1 \\ 3 & 2 & 1 \end{bmatrix} = \begin{bmatrix} 0 & -11 & -1 \\ 11 & 0 & 3 \\ 1 & -3 & 0 \end{bmatrix} \end{align*}
# 
# and $$\boldsymbol{\mathrm{l}} = (-3, -1, 11)^\top.$$ The equation of the line is $3x + y - 11 = 0$.
# 
# 

# %% [markdown]
# - 1.3 Consider the intersection of two lines $\boldsymbol{\mathrm{l}}_1$ and $\boldsymbol{\mathrm{l}}_2$. Prove that the homogeneous point of intersection, $\boldsymbol{\mathrm{x}}$, of two homogeneous lines $\boldsymbol{\mathrm{l}}_1$ and $\boldsymbol{\mathrm{l}}_2$ is $\boldsymbol{\mathrm{x}} = \boldsymbol{\mathrm{l}}_1 \times \boldsymbol{\mathrm{l}}_2$, where $\times$ is the vector cross product. [4 points] 

# %% [markdown]
# Answer: Since $\boldsymbol{\mathrm{x}}$ lies on both $\boldsymbol{\mathrm{l}}_1$ and $\boldsymbol{\mathrm{l}}_2$, the dot product between the point and each line is 0: $\boldsymbol{\mathrm{x}}^\top \boldsymbol{\mathrm{l}}_1 = \boldsymbol{\mathrm{x}}^\top \boldsymbol{\mathrm{l}}_2 = 0$. The cross product $\boldsymbol{\mathrm{l}}_1 \times \boldsymbol{\mathrm{l}}_2$ is a vector which orthogonal to both $\boldsymbol{\mathrm{l}}_1$ and $\boldsymbol{\mathrm{l}}_2$: $(\boldsymbol{\mathrm{l}}_1 \times \boldsymbol{\mathrm{l}}_2)^\top \boldsymbol{\mathrm{l}}_1 = (\boldsymbol{\mathrm{l}}_1 \times \boldsymbol{\mathrm{l}}_2)^\top \boldsymbol{\mathrm{l}}_2 = 0$. Hence, $\boldsymbol{\mathrm{x}}$ must be parallel to the vector $\boldsymbol{\mathrm{l}}_1 \times \boldsymbol{\mathrm{l}}_2$. In homogeneous coordinates, a point multiplied by a non-zero scalar is still the same point (i.e., $\boldsymbol{\mathrm{x}} = \lambda \boldsymbol{\mathrm{x}}$ for non-zero $\lambda$). Therefore, $\boldsymbol{\mathrm{x}} = \boldsymbol{\mathrm{l}}_1 \times \boldsymbol{\mathrm{l}}_2$.
# 

# %% [markdown]
# - 1.4 Consider the two lines $\tilde{x} - 3 \tilde{y} + 1 = 0$ and $4 \tilde{x} - 2 \tilde{y} - 2 = 0$. Find their intersection in homogeneous coordinates. Next, convert this homogeneous point $\boldsymbol{\mathrm{x}}$ to inhomogeneous coordinates $\tilde{\boldsymbol{\mathrm{x}}}$ and report the 2D point of intersection. [4 points]

# %% [markdown]
# Answer: 2D point at intersection of two lines in general position is (right) null space of matrix. So,
# \begin{align*}
# \boldsymbol{\mathrm{x}} = \boldsymbol{\mathrm{l}}_1 \times \boldsymbol{\mathrm{l}}_2 &= \boldsymbol{\mathrm{l}}_1 \boldsymbol{\mathrm{l}}_2^\top - \boldsymbol{\mathrm{l}}_2 \times \boldsymbol{\mathrm{l}}_1^\top = \begin{bmatrix} 1 \\ -3 \\ 1 \end{bmatrix}\begin{bmatrix} 4 & -2 & -2 \end{bmatrix} - \begin{bmatrix} 4 \\ -2 \\ -2 \end{bmatrix} \begin{bmatrix} 1 & -3 & 1\end{bmatrix} \\
# &= \begin{bmatrix} 4 & -2 & -2 \\ -12 & 6 & 6 \\ 4 & -2 & -2 \end{bmatrix} - \begin{bmatrix} 4 & -12 & 4 \\ -2 & 6 & -2 \\ -2 & 6 & -2 \end{bmatrix} = \begin{bmatrix} 0 & 10 & -6 \\ -10 & 0 & 8 \\ 6 & -8 & 0 \end{bmatrix}
# \end{align*}
# 
# and the homogeneous intersection point is $$\boldsymbol{\mathrm{x}} = \begin{bmatrix} 8 & 6 & 10 \end{bmatrix}^\top.$$
# 
# Convert $\boldsymbol{\mathrm{x}}$ into inhomogeneous coordinates (i.e., the inhomogeneous intersection point $\tilde{\boldsymbol{\mathrm{x}}}$):
# $$\tilde{\boldsymbol{\mathrm{x}}} = \bigg(\frac{x}{w}, \frac{y}{w}\bigg)^\top = \bigg(\frac{8}{10}, \frac{6}{10}\bigg)^\top = \bigg(\frac{4}{5}, \frac{3}{5}\bigg)^\top$$
# 

# %% [markdown]
# ## Problem 2: Image Formation and Rigid Body Transformations (20 points)
# 
# In  this  problem  we  will  practice  rigid  body  transformations  and  image  formations  through  the projective camera model. The goal will be to image the following four points
# $\tilde{\boldsymbol{\mathrm{X}}}_1 = (-4, -7, 2)^\top$,  $\tilde{\boldsymbol{\mathrm{X}}}_2 = (4, -7, 2)^\top$, $\tilde{\boldsymbol{\mathrm{X}}}_3 = (4, 7, 2)^\top$, and $\tilde{\boldsymbol{\mathrm{X}}}_4 = (-4, 7, 2)^\top$ in the world coordinate frame. First, recall the following formula for rigid body transformation
# $$
# \tilde{\boldsymbol{\mathrm{X}}}_\text{cam} = \mathtt{R} \tilde{\boldsymbol{\mathrm{X}}} + \boldsymbol{\mathrm{t}}
# $$
# Where $\tilde{\boldsymbol{\mathrm{X}}}_\text{cam}$ is a point in the camera coordinate system, $\tilde{\boldsymbol{\mathrm{X}}}$ is a point in the world coordinate frame, and $\mathtt{R}$ and $\boldsymbol{\mathrm{t}}$ are the rotation and translation that transform points from the world coordinate frame to the camera coordinate frame. Together, $\mathtt{R}$ and $\boldsymbol{\mathrm{t}}$ are the $\textit{extrinsic}$ camera parameters. Once transformed to the camera coordinate frame, the points can be imaged using the 3-by-3 camera calibration matrix $\mathtt{K}$, which embodies the $\textit{intrinsic}$ camera parameters, and the canonical projection matrix $[\mathtt{I} \,|\, \boldsymbol{\mathrm{0}}]$. Given $\mathtt{K}, \mathtt{R}$, and $\boldsymbol{\mathrm{t}}$, the image of a point $\tilde{\boldsymbol{\mathrm{X}}}$ is $\boldsymbol{\mathrm{x}} = \mathtt{K} [\mathtt{I} \,|\, \boldsymbol{\mathrm{0}}] \boldsymbol{\mathrm{X}}_\text{cam} = \mathtt{K} [\mathtt{R} \,|\, \boldsymbol{\mathrm{t}}]\boldsymbol{\mathrm{X}}$, where the homogeneous point $\boldsymbol{\mathrm{X}}_\text{cam} = (\tilde{\boldsymbol{\mathrm{X}}}_\text{cam}^\top, 1)^\top$ and $\boldsymbol{\mathrm{X}} = (\tilde{\boldsymbol{\mathrm{X}}}^\top, 1)^\top$. We will consider four different settings of focal length, viewing angles and camera positions. For each of the settings, calculate:
# 
# a). The matrix $[\mathtt{R} \,|\, \boldsymbol{\mathrm{t}}]$
# 
# b). The camera calibration matrix $\mathtt{K}$
# 
# c). The image of the four vertices and plot using the supplied **plot_points** function
# 
# Your output should look something like the following image (Your output values might not match, this is just an example)
# 
# <!--- ![fig3](fig3.png) --->
# <!--- The previous results in export to pdf errors on some systems but the following does not --->
# <img src="fig3.png">
# 
# The four settings are:
# 
# 1. **[No rigid body transformation].** Focal  length  =  2. The  optical  axis  of  the  camera  is aligned with the $Z$-axis.
# 2. **[Translation].** Focal  length  =  2. $\boldsymbol{\mathrm{t}} = (0, 0, 2)^\top$. The optical axis of the camera is aligned with the $Z$-axis.
# 3. **[Translation and Rotation].** Focal length = 2. $\mathtt{R}$ embodies a 30 degree rotation about the $Z$-axis. $\boldsymbol{\mathrm{t}} = (0, 1, 2)^\top$.
# 4. **[Translation and Rotation, long distance].** Focal length = 4. $\mathtt{R}$ embodies a 45 degree rotation about the $Z$-axis and then a 30 degree rotation about the $X$-axis. $\boldsymbol{\mathrm{t}} = (0, 0, 3)^\top$.
# 
# We will not use a full camera calibration matrix (e.g., that maps centimeters to pixels, and specifies the coordinates of the principal point),  but  only  parameterize  this with the  focal
# length $f$.  In other words:  the only parameter in the camera calibration matrix under the perspective assumption is $f$.
# 
# For all the four cases, include a image like above.  Note that the axis are the same for each row, to facilitate comparison between the two camera models. Note: the angles and offsets used to generate these plots may be different from those in the problem statement, it's just to illustrate how to report your results.
# 
# Also, Explain why you observe any distortions in the projection, if any, under this model.

# %% [markdown]
# $\textbf{2.1 Coordinate convertion and projection [6 points]}$

# %%
import numpy as np
import matplotlib.pyplot as plt
import math


def to_homog(points_inhomog):
    """ convert points from inhomogeneous to homogeneous

    inputs:
    points_inhomog is a dxn matrix where n is the number of d dimensional inhomogeneous points
    (e.g., d = 3 for 3D inhomogeneous points)

    outputs:
    homo_points is a (d+1)xn matrix of n d-dimensional homogeneous points
    """
    #### Write your code here. ####
    
    return np.concatenate((points_inhomog, np.ones((1, points_inhomog.shape[1]))))


def from_homog(points_homog):
    """
    convert points from homogeneous to inhomogeneous

    inputs:
    points_homog is a (d+1)xn matrix of n d-dimensional homogeous points (e.g., d = 2
    for 2D homogeneous points)

    outputs:
    inhomo_points is a dxn matrix of n d-dimensional inhomogeous points
    """
    #### Write your code here. ####
    
    return points_homog[:-1,:] / points_homog[-1,:]


def project_points(M_int, M_ext, pts):
    """
    project 3D inhomogeneous points to 2D inhomogeneous points

    inputs:
       M_int - 3x3 intrinsic camera matrix
       M_ext - 3x4 extrinsic camera matrix
       pts - 3xn inhomogeneous points

    outputs:
       pts_2d - 2xn inhomogeneous points
    """

    #### Write your code here. ####

    return from_homog(M_int @ M_ext @ to_homog(pts))

# %% [markdown]
# $\textbf{2.2 Compute the intrisic and extrinsic matrices [6 points]}$

# %%
def intrinsic_cam_mat(f):
    """
    K = [f 0 0
         0 f 0
         0 0 1]
    """
    # given the focal length, compute the intrinsic camera matrix

    #### Write your code here. ####
    
    return np.array([[f, 0, 0], [0, f, 0], [0, 0, 1]])

def extrinsic_cam_mat(angles, t):
    """
        ext_cam_mat = [R|t]
    """
    # Compute the extrinsic camera matrix
    #
    # inputs:
    #    angles - a tuple of angles (alpha, beta, gamma), representing the rotation
    #    angles around x-axis, y-axis, and z-axis repectively in radians.
    #    t - a 3x1 translation vector
    #
    # outputs:
    #    ext_cam_mat - 3x4 extrinsic camera matrix


    #### Write your code here. ####
    alpha, beta, gamma = angles

    rot_x = np.array([[1, 0, 0], [0, np.cos(alpha), -np.sin(alpha)], [0, np.sin(alpha), np.cos(alpha)]])
    rot_y = np.array([[np.cos(beta), 0, np.sin(beta)], [0, 1, 0], [-np.sin(beta), 0, np.cos(beta)]])
    rot_z = np.array([[np.cos(gamma), -np.sin(gamma), 0], [np.sin(gamma), np.cos(gamma), 0], [0, 0, 1]])
    
    R = (rot_x @ rot_y) @ rot_z
    
    ext_cam_mat = np.concatenate((R, t.reshape(3, 1)), axis=1)
    
    return ext_cam_mat

# %% [markdown]
# $\textbf{2.3 Define the 4 cameras [8 points]}$

# %%
# Change the three matrices for the four cases as described in the problem
# in the four camera functions given below. Make sure that we can see the formula
# (if one exists) being used to fill in the matrices. Feel free to document with
# comments any thing you feel the need to explain.

def camera1():
    #### Write your code here. ####
    P_int_proj = intrinsic_cam_mat(f=2)                         # focal length = 2
    P_ext = extrinsic_cam_mat([0, 0, 0], np.array([0, 0, 0]))   # no rotation
    print()

    return P_int_proj, P_ext

def camera2():
    #### Write your code here. ####
    P_int_proj = intrinsic_cam_mat(f=2)                         # focal length = 2
    P_ext = extrinsic_cam_mat([0, 0, 0], np.array([0, 0, 2]))   # no rotation, translation t = (0, 0, 2)

    return P_int_proj, P_ext

def camera3():
    #### Write your code here. ####
    P_int_proj = intrinsic_cam_mat(f=2)                         # focal length = 2

    angles = [0, 0, np.radians(30)]                             # rotate 30° about Z axis
    t = np.array([0, 1, 2])                                     # translation t = (0, 1, 2)
    P_ext = extrinsic_cam_mat(angles, t)

    return P_int_proj, P_ext

def camera4():
    #### Write your code here. ####
    P_int_proj = intrinsic_cam_mat(f=4)                         # focal length = 4

    angles = [np.radians(30), 0, np.radians(45)]                # rotate 45° about Z and 30° about X
    t = np.array([0, 0, 3])                                     # translation t = (0, 0, 3)
    P_ext = extrinsic_cam_mat(angles, t)
    
    return P_int_proj, P_ext



# %% [markdown]
# $\textbf{Plot the 4 images of the 4 vertices}$

# %%
#######################################################
# test code. Do not modify
#######################################################

def plot_points(ax, points, title='', style='.-r', axis=[]):
    inds = list(range(points.shape[1]))+[0]
    ax.plot(points[0,inds], points[1,inds],style)
    if title:
        ax.set_title(title)
    if axis:
        ax.axis('scaled')
        #plt.axis(axis)

def main():
    point1 = np.array([[-4,-7,2]]).T
    point2 = np.array([[4,-7,2]]).T
    point3 = np.array([[4,7,2]]).T
    point4 = np.array([[-4,7,2]]).T
    points = np.hstack((point1,point2,point3,point4))

    fig = plt.figure(figsize=(10,7))
    for i, camera in enumerate([camera1, camera2, camera3, camera4]):
        M_int_proj, M_ext = camera()
        ax = fig.add_subplot(2,2,i+1)
        plot_points(ax, project_points(M_int_proj, M_ext, points), title='Camera %d Projective'%(i+1), axis=[-1,1,-1,1])
    plt.tight_layout()
    plt.show()

main()

# %% [markdown]
# **Explain why you observe any distortions in the projection, if any, under this model.**
# 
# (Here distortion means the perspective effect that causes the projected rectangle to appear skewed or trapezoidal.)
# 
# Answer: There is a distortion in camera 4. This happens because camera 4 was tilted downward (i.e., rotated along $X$-axis). Points that were at the same height $\tilde{Z}$ in the world coordinates now have different depth $\tilde{Z}_{cam}$ in the camera coordinate frame.
# 
# According to the pinhole model, the image of a point $\tilde{\boldsymbol{\mathrm{X}}} = (\tilde X_{cam}, \tilde Y_{cam}, \tilde Z_{cam})$ is
# 
# $$\bigg( f \frac{\tilde{X}_{cam}}{\tilde{Z}_{cam}},\ f \frac{\tilde{Y}_{cam}}{\tilde{Z}_{cam}}\bigg).$$
# 
# Since each projected coordinate is divided by it's own $\tilde{Z}_{cam}$, as the camera rotate and tilt, some corners of the rectangle will appear closer (with smaller $\tilde{Z}_{cam}$) and others farther (with larger $\tilde{Z}_{cam}$). And the increased focal length in camera 4 $(f = 4)$ further magnifies this unequal scaling.
# 

# %% [markdown]
# ## Problem 3: Surface Rendering [20 pts]
# 
# In this portion of the assignment we will be exploring different methods of approximating local reflectance of
# objects in a scene. This section of the homework will be an exercise in rendering surfaces. Here, you need use the surface normals and the masks from the provided pickle files, with various light sources, different materials, and using a number of reflectance models. For the sake of simplicity, multiple reflections of light rays, and occlusion of light rays due to object/scene can be ignored. 

# %% [markdown]
# ### 3.1 Plot the normals [6 pts]
# 
# In this part, you are required to plot the normals.
# 
# The data needed for this problem are normals and masks of two objects: a sphere and a pear.
# 
# **Normals** are stored in `normals2.pickle`. This file contains a list of 4 arrays:
# 1) Normal Vectors for the sphere with specularities removed (Diffuse component)  
# 2) Normal Vector for the sphere (Original)   
# 3) Normal Vectors for the pear with specularities removed (Diffuse component)  
# 4) Normal vectors for the pear (Original)
# 
# **Masks** are stored in `masks.pkl`. This file contains a list that stores two arrays:
# 1) Mask of the sphere 
# 2) Mask of the pear
# 
# A mask is a $H \times W$ matrix with each element being either 1 or 0, indicating if a pixel at given location is sphere/pear or not. It is provided for you to remove the background of the rendered sphere/pear. 
# 
# Please implement the function `plot_normals` with background removed, and plot the normals using this function. You can use subplots to display the two figures — the diffuse object normal and the original object normal — side by side. (Refer to the usage in Problem 2). To convert normal values to colors for display, you must use `normal2rgb` function. 
# 
# (Don’t worry about pickle, we’ve prepared the code to read the files.)

# %%
###############################################
# Don't modify this function
###############################################
def normal2rgb(normals):
    return (normals + 1) / 2

def plot_normals(diffuse_normals, original_normals, mask):
    """
    Plot the normals using subplots. The first subplot is the diffuse normals, 
    and the second subplot is the original normals. You must use normal2rgb to 
    convert the normals to RGB format before plotting.
    Inputs:
    - diffuse_normals: H x W x 3 array of diffuse normals
    - original_normals: H x W x 3 array of original normals
    - mask: H x W array of binary mask (1 for object, 0 for background)
    """
    #### Write your code here. ####
    diffuse_rgb = normal2rgb(diffuse_normals)   # convert the normals to RGB format
    original_rgb = normal2rgb(original_normals) # convert the normals to RGB format

    diffuse_rgb[mask == 0] = 0                  # remove the background
    original_rgb[mask == 0] = 0                 # remove the background

    fig, (ax1, ax2) = plt.subplots(1, 2)        # create subplots
    fig.suptitle('Normal vectors in colors')

    ax1.imshow(diffuse_rgb)                     # display the diffuse normals on the left
    ax1.set_title('The diffuse object normals')

    ax2.imshow(original_rgb)                    # display the original normals on the right
    ax2.set_title('The original object normals')
    
    plt.tight_layout()
    plt.show()

# %%
#Plot the normals for the sphere and pear for both the normal and diffuse components.
#1 : Load the different normals
import pickle

with open('normals2.pickle', 'rb') as f:
    data_normal = pickle.load(f)

with open('masks.pkl', 'rb') as h:
    data_mask = pickle.load(h)

#2 : Plot the normals using plot_normals
# What do you observe? What are the differences between the diffuse component and the original images shown?
# (Just something to think about, no need to provide an answer)

#### Write your code here. ####
plot_normals(data_normal[0], data_normal[1], data_mask[0])
plot_normals(data_normal[2], data_normal[3], data_mask[1])


# %% [markdown]
# ### 3.2 Lambertian model [4 pts]

# %% [markdown]
# ### Lambertian Reflectance
# 
# One of the simplest models available to render 3D objections with reflectance is the Lambertian model. This
# model finds the apparent brightness to an observer using the unit direction of the light source $\hat{\boldsymbol{\mathrm{s}}}$ and the unit normal
# vector on the surface of the object $\hat{\boldsymbol{\mathrm{n}}}$. The intensity of the light reflected from the surace with
# a single light source is found using the following relationship:
# 
# $$e(x,y) = a(x,y) \boldsymbol{\mathrm{C}} \max(0, \hat{\boldsymbol{\mathrm{n}}}^\top \boldsymbol{\mathrm{s}})$$
# 
# $$\boldsymbol{\mathrm{s}} = s_0 \hat{\boldsymbol{\mathrm{s}}}$$
# 
# where, $a(x,y)$ is the albedo of the surface facet imaged by the pixel, $\boldsymbol{\mathrm{C}}$ is the light source color, $s_0$ is the intensity of the light source, and $\hat{\boldsymbol{\mathrm{s}}}$ is the unit direction to the light source from the surface facet imaged by the pixel.
# 
# Fill in your implementation for the rendered image using the lambertian model. You only need to support one light direction.

# %%
# Normalizes the image to be between 0 and 1
def normalize(img):
    maxi = img.max()
    mini = img.min()
    return (img - mini)/(maxi-mini)

# %%
def lambertian(normals, light, color, intensity, mask):
    """
    Implements the Lambertian model to compute the image given the normals,
    light directions, color, intensity, and mask.
    Inputs:
    - normals: H x W x 3 array of surface normals
    - light: 3-element array of light direction 
    - color: 3-element array of RGB color of the light
    - intensity: intensity of the light
    - mask: H x W binary mask (1 for object, 0 for background)
    Outputs:
    - image: H x W x 3 array of the rendered image
    """
    #### Write your code here. ####
    light = light / np.linalg.norm(light)       # normalize the light direction to unit vector
    s = intensity * light                       # s = intensity x unit light direction
    lambert = np.maximum(0, np.tensordot(normals, s, axes=([2], [0])))  # H x W
    image = lambert[:, :, np.newaxis] * color                           # H x W x 3
    image[mask == 0] = 0                        # remove the background
    
    return normalize(image)

# %% [markdown]
# ### 3.3 Blinn-Phong model [4 pts]

# %% [markdown]
# ### Blinn-Phong Reflectance
# 
# One major drawback of Lambertian reflectance is that it only considers the diffuse light in its calculation of
# brightness intensity. One other major component to reflectance rendering is the specular component. The
# specular reflectance is the component of light that is reflected in a single direction, as opposed to all directions,
# which is the case in diffuse reflectance. One of the most used models to compute surface brightness with specular
# components is the Blinn-Phong reflectance model. This model combines ambient lighting, diffused reflectance as well
# as specular reflectance to find the brightness on a surface. Blinn-Phong shading also considers the material in the scene
# which is characterized by four values: the ambient value $k_a(x,y)$ of the surface facet imaged by the pixel, the diffuse value $k_d(x,y)$ of the surface facet imaged by the pixel, the specular value $k_s(x,y)$ of the surface facet imaged by the pixel, and the shininess $\alpha(x,y)$ of the surface facet imaged by the pixel. Furthermore,
# since the specular component produces ‘rays’, only some of which would be observed by a single observer, the
# observer’s unit viewing direction $\hat{\boldsymbol{\mathrm{v}}}(x,y)$ must also be known. For some scene with known material parameters with $M$
# light sources the intensity of the light $e(x,y)$ reflected from light direction $\hat{\boldsymbol{\mathrm{s}}}(x,y)$ to the surface facet with unit normal vector $\hat{\boldsymbol{\mathrm{n}}}(x,y)$ seen from unit viewing direction $\hat{\boldsymbol{\mathrm{v}}}(x,y)$ can be
# computed by:
# 
# $$e(x,y) = s_a k_a(x,y) + \sum_{m\in M} s_m (k_d(x,y) f_d(x,y) + k_s(x,y) f_s(x,y)) \text{,}$$
# 
# $$f_d(x,y) = \max(0, \hat{\boldsymbol{\mathrm{n}}}(x,y)^\top \hat{\boldsymbol{\mathrm{s}}}(x,y)) \text{, } f_s(x,y) = \max(0, \hat{\boldsymbol{\mathrm{n}}}(x,y)^\top \hat{\boldsymbol{\mathrm{h}}}(x,y))^{\alpha(x,y)}$$
# 
# $$\hat{\boldsymbol{\mathrm{h}}}(x,y) = \frac{1}{\lVert\boldsymbol{\mathrm{h}}(x,y)\rVert} \boldsymbol{\mathrm{h}}(x,y) \text{, } \boldsymbol{\mathrm{h}}(x,y) = \hat{\boldsymbol{\mathrm{s}}}(x,y) + \hat{\boldsymbol{\mathrm{v}}}(x,y)$$
# 
# where, for the $m$-th light source, $s_m$ is the light color multiplied with light intensity. $s_a$ is the ambient light color multiplied with ambient light intensity.
# 
# Please fill in your implementation for the Blinn-Phong model below. This time you need to support multiple light sources.

# %%
def blinn_phong(normals, ambient, lights, colors, material, view, mask):
    """
    Implements the Blinn-Phong model to compute the image given the normals, light directions,
    colors, material properties, view direction, and mask.
    Inputs:
    - normals: H x W x 3 array of surface normals
    - ambient: 3-element array of ambient light color
    - lights: N x 3 array of light directions
    - colors: N x 3 array of RGB colors of the lights
    - material: 4-element array of material properties (ka, kd, ks, a)
    - view: 3-element array of view direction
    - mask: H x W binary mask (1 for object, 0 for background)
    Outputs:
    - image: H x W x 3 array of the rendered image
    """
    #### Write your code here. ####
    ka, kd, ks, a = material                                # get material properties
    view = view / np.linalg.norm(view)                      # normalize the view vector
    image = np.zeros(normals.shape)
    image += ambient * ka                                   # ambient component

    for i in range(lights.shape[0]):                        # compute reflectance for each light source
        light = lights[i] / np.linalg.norm(lights[i])       # normalize the i-th light
        color = colors[i]                                   # get the i-th light color
        h = (light + view) / np.linalg.norm(light + view)   # h = s + v

        f_d = np.maximum(0, np.tensordot(normals, light, axes=([2], [0])))          # diffuse component
        f_s = np.power(np.maximum(0, np.tensordot(normals, h, axes=([2], [0]))), a) # specular component

        image += color * (kd * f_d[:, :, np.newaxis] + ks * f_s[:, :, np.newaxis])
    
    image[mask == 0] = 0                                    # remove the background

    return normalize(image)

# %% [markdown]
# ### 3.4 Render results [6 pts]

# %% [markdown]
# In this part, you need to plot the rendered results for Lambertian and Blinn-Phong model. The tables below shows the light directions and materials you'll use.
# 
# **Table 1:** Light Source Directions
# 
# | Light | Direction | Color (RGB)  |
# | - | ----------- | ----- |
# | 1 | $(-0.5,0.5,0.5)^{\top}$ | $(0.1,0.4,0.8)$ |
# | 2 | $(0.3,-0.2,0.5)^{\top}$     | $(0.7,0.3,0.3)$ |
# 
# **Table 2:** Material Coefficients
# 
# | Mat | $k_a$ | $k_d$ | $k_s$ | $\alpha$ |
# | - | -------- | ----- | ----- | -------- |
# | 1 | $0.1$ | $0.2$ | $0.6$ | $3$ |
# | 2 | $0.1$ | $0.6$ | $0.2$ | $3$ |
# | 3 | $0.1$ | $0.6$ | $0.6$ | $10$ |
# 
# For **Lambertian model**, assume light intensity is 1. you're required to render 4 images for sphere (You don't care about materials here.):
# - Light Source 1, Diffuse Sphere
# - Light Source 2, Diffuse Sphere
# - Light Source 1, Original Sphere
# - Light Source 2, Original Sphere
# 
# For **Blinn-Phong model**, Assume light intensity is 1, view direction is `[0,0,1]` and ambient light color is `[1, 1, 1]`. you need to render 9 images each for the diffuse pear and the original pear, corresponding to `[light1, light2, light1+light2]` and the `[material1, material2, material3]`. Therefore, in total, you will need $2×3×3=18$ images.
# 

# %%
# Helper method to create subplot
def add_sub_plot(figure, loc, text, img):
    sub1 = figure.add_subplot(loc)
    sub1.title.set_text(text)
    sub1.imshow(img)

# %%
##################################################
# Don't modify this function
##################################################
def plot_lambertian(results, title):
    figure = plt.figure(figsize=(10,10))
    figure.suptitle(title)
    add_sub_plot(figure, 221, 'L1 | Diffuse', results[0])
    add_sub_plot(figure, 222, 'L2 | Diffuse', results[1])
    add_sub_plot(figure, 223, 'L1 | Original', results[2])
    add_sub_plot(figure, 224, 'L2 | Original', results[3])
    figure.tight_layout()
    plt.show()

##################################################
# Don't modify this function
##################################################
def plot_blinnphong(results, title):
    figure = plt.figure(figsize=(10,10))
    figure.suptitle(title)
    add_sub_plot(figure, 331, 'L1 | M1', results[0])
    add_sub_plot(figure, 332, 'L1 | M2', results[1])
    add_sub_plot(figure, 333, 'L1 | M3', results[2])
    add_sub_plot(figure, 334, 'L2 | M1', results[3])
    add_sub_plot(figure, 335, 'L2 | M2', results[4])
    add_sub_plot(figure, 336, 'L2 | M3', results[5])
    add_sub_plot(figure, 337, 'L1+L2 | M1', results[6])
    add_sub_plot(figure, 338, 'L1+L2 | M2', results[7])
    add_sub_plot(figure, 339, 'L1+L2 | M3', results[8])
    figure.tight_layout()
    plt.show()



# %%
# initialize different light sources and materials
light1, light2 = np.array([-.5, .5, .5]), np.array([.3, .5, .5])
color1, color2 = np.array([.1, .4, .8]), np.array([.7, .3, .3])
lights = np.stack((light1, light2))
colors = np.stack((color1, color2))
mat1, mat2, mat3 = np.array([.1, .2, .6, 3]), np.array([.1, .6, .2, 3]), np.array([.1, .6, .6, 10])
view = np.array([0, 0, 1])
ambient = np.array([1, 1, 1])

#### Write your code here. ####
results_sphere = [
    lambertian(data_normal[i], light, color, 1, data_mask[0])   # perform Lambertian reflection on
    for i in [0, 1]                                             # both diffuse and original sphere
    for light, color in [(light1, color1), (light2, color2)]    # with light source 1, 2 respectively
]

# reshape lights and color for Blinn-Phong model
light1, light2 = light1.reshape(1,3), light2.reshape(1,3)       # set up light source 1+2
color1, color2 = color1.reshape(1,3), color2.reshape(1,3)       # set up light color 1+2

results_pear_diffuse = [
    blinn_phong(data_normal[2], ambient, light, color, mat, view, data_mask[1])
    for light, color in [(light1, color1), (light2, color2), (lights, colors)]
    for mat in [mat1, mat2, mat3]
]

results_pear_original = [
    blinn_phong(data_normal[3], ambient, light, color, mat, view, data_mask[1])
    for light, color in [(light1, color1), (light2, color2), (lights, colors)]
    for mat in [mat1, mat2, mat3]
]

# Don't modify the following lines
plot_lambertian(results_sphere, "Lambertian Sphere")
plot_blinnphong(results_pear_diffuse, "Blinn-Phong Pear - Diffuse")
plot_blinnphong(results_pear_original, "Blinn-Phong Pear - Original")


# %% [markdown]
# ## Problem 4: Photometric Stereo, Specularity Removal (20 pts)
# 
# The goal of this problem is to implement a couple of different algorithms that reconstruct a surface using the concept of Lambertian photometric stereo. Additionally, you will implement the specular removal technique of [Mallick et al.](http://www.eecs.harvard.edu/~zickler/download/photodiff_cvpr05_preprint.pdf), which enables photometric stereo to be performed on certain non-Lambertian materials.
# 
# You can assume a Lambertian reflectance function once specularities are removed. However, note that the albedo is unknown and non-constant in the images you will use.
# 
# As input, your program should take in multiple images along with the light source direction for each image. Each image is associated with only a single light, and hence a single direction.
# 
# ### Data
# You will use synthetic images and specular sphere images as data. These images are stored in `.pickle` files which have been graciously provided by Satya Mallick. Each `.pickle` file contains
# 
# * `im1`, `im2`, `im3`, `im4`, ... images.
# * `l1`, `l2`, `l3`, `l4`, ... light source directions.

# %% [markdown]
# ### 4.1: Lambertian Photometric Stereo [8 pts]
# 
# Implement the photometric stereo technique described in the lecture. Your program should have two parts:
# 
# 1. Read in the images and corresponding light source directions, and estimate the surface normals and albedo map.
# 
# 1. Reconstruct the depth map from the surface normals. You should first try the naive scanline-based "shape by integration" method described in lecture. (You are required to implement this.) For comparison, you should also integrate using the Horn technique which is already implemented for you in the `horn_integrate` function. Note that for good results you will often want to run the `horn_integrate` function with 10000-100000 iterations, which will take a while. For your final submission, we will require that you run Horn integration for 10000 (ten thousand) iterations or more in each case. But for debugging, it is suggested that you keep the number of iterations low.
# 
# You will find all the data for this part in `synthetic_data2.pickle`. Try using only `im1`, `im3` and `im4` first. Display your outputs as mentioned below.
# 
# Then use all four images (most accurate).
# 
# **Note:** **DO NOT** normalize the images prior to use in the photemetric stereo algorithm. the images must be used **as-is**.
# 
# For **each** of the **two above cases** you must output:
# 
# 1. The estimated albedo map.
# 
# 1. The estimated surface normals by showing both
#     1. Needle map, and
#     1. Three images showing each of the surface normal components.
# 
# 1. A wireframe of the depth map given by the scanline method.
# 
# 1. A wireframe of the depth map given by Horn integration.
# 
# In total, we expect 2 * 7 = 14 images for this part.
# 
# An example of outputs is shown in the figure below. (The example outputs only include one depth map, although we expect two – see above.)
# 
# <!--- ![Problem 4.1 example outputs](problem4_example.png) --->
# <!--- The previous results in export to pdf errors on some systems but the following does not --->
# <img src="problem4_example.png">
# 

# %%
# Setup
import pickle
import numpy as np
from time import time
from skimage import io
%matplotlib inline
import matplotlib.pyplot as plt

### Example: how to read and access data from a .pickle file
pickle_in = open("synthetic_data2.pickle", "rb")
data = pickle.load(pickle_in, encoding="latin1")

# data is a dict which stores each element as a key-value pair.
print("Keys: ", list(data.keys()))

# To access the value of an entity, refer to it by its key.
fig = plt.figure(figsize=(7,7))
for i in range(1, 5):
    sub = fig.add_subplot(int('22'+str(i)))
    sub.set_title('Image ' + str(i))
    sub.set_xlabel("Light source direction: " + str(data["l%d" % i]))
    sub.imshow(data["im%d" % i], cmap="gray")
plt.tight_layout()
plt.show()

# %% [markdown]
# Based on the above images, can you interpret the orientation of the coordinate frame? We assume the $X$-axis **points to the right**, the $Y$-axis **points down**, and the $Z$-axis points out of the screen in our direction.
# 
# _Note: as clarification, no direct response is needed for this cell._

# %%
import numpy as np
from scipy.signal import convolve
from numpy import linalg

#######################################################
# Do not modify
#######################################################
def horn_integrate(p, q, mask, niter):
    """
    horn_integrate recovers the function g from its partial
    derivatives p and q.
    p:      the partial derivatives along the horizontal direction, positive axis to the right
    q:      the partial derivatives along the vertical direction, positive axis down
    mask:   a binary image which tells which pixels are involved in integration.
    niter:  the number of iterations. typically 10,000 or 100,000,
            although the trend can be seen even after 1000 iterations.
    """
    g = np.ones(np.shape(p))

    p = np.multiply(p, mask)
    q = np.multiply(q, mask)

    # A = np.array([[0,0,0],[0,0,0],[0,1,0]]) #y-1
    # B = np.array([[0,0,0],[0,0,1],[0,0,0]]) #x-1
    # C = np.array([[0,0,0],[1,0,0],[0,0,0]]) #x+1
    # D = np.array([[0,1,0],[0,0,0],[0,0,0]]) #y+1
    A = np.array([[0,1,0],[0,0,0],[0,0,0]]) #y-1
    B = np.array([[0,0,0],[1,0,0],[0,0,0]]) #x-1
    C = np.array([[0,0,0],[0,0,1],[0,0,0]]) #x+1
    D = np.array([[0,0,0],[0,0,0],[0,1,0]]) #y+1

    d_mask = A + B + C + D

    den = np.multiply(convolve(mask,d_mask,mode="same"),mask)
    den[den == 0] = 1
    rden = 1.0 / den
    mask2 = np.multiply(rden, mask)

    m_a = convolve(mask, A, mode="same")
    m_b = convolve(mask, B, mode="same")
    m_c = convolve(mask, C, mode="same")
    m_d = convolve(mask, D, mode="same")

    term_right = np.multiply(m_c, p) + np.multiply(m_d, q)
    t_a = -1.0 * convolve(p, B, mode="same")
    t_b = -1.0 * convolve(q, A, mode="same")
    term_right = term_right + t_a + t_b
    term_right = np.multiply(mask2, term_right)

    for k in range(niter):
        g = np.multiply(mask2, convolve(g, d_mask, mode="same")) + term_right

    g -= np.min(g)
    g *= mask
    return g

# %%
'''Function to compute the albedo, normals,
    and height map using the photometric stereo
    method & horn integration'''
def photometric_stereo(images, lights, mask, horn_niter=25000):
    """
    inputs:

    images : (n_ims, h, w) photometric images. Input images should not be normalized to [0, 1] 
            range, use as-is. 
    lights : (n_ims, 3) light source directions
    mask   : (h, w) mask is an optional parameter which you are encouraged to use.
    It can be used e.g. to ignore the background when integrating the normals.
    It should be created by converting the images to grayscale, averaging them,
    normalizing to [0, 1] and thresholding (only using locations for which the
    pixel value is above some threshold).

    The choice of threshold is something you can experiment with,
    but in practice something like 0.05 or 0.1 tends to work well.

    You do not need to use the mask for Part 1 (it shouldn't matter, just pass a mask of all ones),
    but you SHOULD use it to filter out the background for Part 3.
    
    outputs:
    
    albedo:   (h, w)  The estimated albedo map.
    normals:  (h, w, 3) The estimated surface normals
    H:        (h, w)  The depth map given by the scanline method.
    H_horn:   (h, w)  The depth map given by Horn integration.
    """

    # Part 1: Estimate the surface normals and albedo map.
    S_pinv = np.linalg.pinv(lights)                             # pseudoinverse for S, shape (3, n_ims)
    b = np.tensordot(S_pinv, images, axes=([1], [0]))           # b(x,y) = S+ @ e(x,y), shape (3, h, w)

    albedo = np.linalg.norm(b, axis=0)                          # a(x,y) = ||b(x,y)||, shape (h, w)
    normals = b.transpose(1, 2, 0) / albedo[:, :, np.newaxis]   # n(x,y) = b(x,y) / ||b(x,y)||, shape (h, w, 3)
    normals = np.nan_to_num(normals)                            # clean NaNs (where division by 0)

    albedo[mask == 0] = 0                                       # remove the background
    normals[mask == 0] = 0                                      # remove the background

    # Part 2: Reconstruct the depth map from the surface normals.
    p = -normals[:, :, 0] / normals[:, :, 2]                    # p = df / dx = - nx / nz
    q = -normals[:, :, 1] / normals[:, :, 2]                    # q = df / dy = - ny / nz
    p, q = np.nan_to_num(p), np.nan_to_num(q)                   # clean NaNs (where division by 0)

    H = np.zeros(images[0].shape)

    for x in range(H.shape[0]):                                 # integrate p along row (x, 0)
        for y in range(H.shape[1]):
            if mask[x, y] and mask[x, y - 1]:                   # only integrate if both current
                H[x, y] = H[x, y - 1] + p[x, y - 1]             #    and previous pixels in mask

    for y in range(H.shape[1]):                                 # integrate q along each column
        for x in range(H.shape[0]):
            if mask[x, y] and mask[x - 1, y]:                   # only integrate if both current
                H[x, y] = H[x - 1, y] + q[x - 1, y]             #    and previous pixels in mask

    H_horn = horn_integrate(p, q, mask, horn_niter)

    return albedo, normals, H, H_horn

# %%
# --------------------------------------------------------------------------
# The following code is just a working example so you don't get stuck with any
# of the graphs required. You may want to write your own code to align the
# results in a better layout. You are also free to change the function
# however you wish; just make sure you get all of the required outputs.
# --------------------------------------------------------------------------

def visualize(albedo, normals, depth, horn, imtitle='', stride = 15):
    # showing albedo map
    fig = plt.figure(figsize=(12,10))
    albedo_max = albedo.max()
    albedo = albedo / albedo_max
    ax0 = fig.add_subplot(231)
    ax0.set_title("Albedo")
    ax0.imshow(albedo, cmap="gray")

    # showing normals as three separate channels
    ax1 = fig.add_subplot(253)
    fig.colorbar(ax1.imshow(normals[..., 0],cmap='bwr'), ax=ax1, orientation='horizontal')
    ax2 = fig.add_subplot(254)
    ax2.set_title("Normals as 3 separate channels.")
    fig.colorbar(ax2.imshow(normals[..., 1],cmap='bwr'), ax=ax2, orientation='horizontal')
    ax3 = fig.add_subplot(255)
    fig.colorbar(ax3.imshow(normals[..., 2],cmap='bwr'), ax=ax3, orientation='horizontal')

    # showing normals as quiver
    X, Y, _ = np.meshgrid(np.arange(0,np.shape(normals)[1], stride),
                          np.arange(0,np.shape(normals)[0], stride),
                          np.arange(1))
    X = X[..., 0]
    Y = Y[..., 0]
    Z = depth[::stride,::stride]
    NX = normals[..., 0][::stride,::stride]
    NY = normals[..., 1][::stride,::stride]
    NZ = normals[..., 2][::stride,::stride]

    ax4 = fig.add_subplot(234, projection='3d')
    ax4.set_title("Needle map")
    ax4.quiver(X,Y,Z,NX,NY,NZ, length=15, color='lightskyblue')

    # plotting wireframe depth map
    H = depth[::stride,::stride]
    ax5 = fig.add_subplot(235, projection='3d')
    ax5.set_title("Wireframe - PS")
    ax5.plot_surface(X,Y, H, color='lightskyblue')

    H = horn[::stride,::stride]
    ax6 = fig.add_subplot(236,projection='3d')
    ax6.set_title("Wireframe - HORN")
    ax6.plot_surface(X,Y, H, color='lightskyblue')
    fig.suptitle(imtitle)
    plt.show()

# %%
## In total, we expect 2 * 7 = 14 images for this part.
## Set-1: USING ONLY im1, im3, im4
#### Write your code here. ####
pickle_in = open("synthetic_data2.pickle", "rb")
data = pickle.load(pickle_in, encoding="latin1")

lights = np.concatenate((data['l1'], data['l3'], data['l4']))
images = np.stack((data['im1'], data['im3'], data['im4']))
mask = np.ones((images.shape[1], images.shape[2]))

albedo, normals, depth, horn = photometric_stereo(images, lights, mask, 10000)
visualize(albedo, normals, depth, horn, "Photometric Stereo - Synthetic data (3 images)", 5)

# %%
## Set-2: USING im1, im2, im3, im4

#### Write your code here. ####
lights = np.concatenate((data['l1'], data['l2'], data['l3'], data['l4']))
images = np.stack((data['im1'], data['im2'], data['im3'], data['im4']))
mask = np.ones((images.shape[1], images.shape[2]))

albedo, normals, depth, horn = photometric_stereo(images, lights, mask, 10000)
visualize(albedo, normals, depth, horn, "Photometric Stereo - Synthetic data (3 images)", 5)

# %% [markdown]
# ### 4.2: Specularity Removal [6 pts]
# 
# Implement the specularity removal technique described in *Beyond Lambert: Reconstructing Specular Surfaces Using Color* (by Mallick, Zickler, Kriegman, and Belhumeur; CVPR 2005).
# 
# Your program should input an RGB image and light source color and output the corresponding SUV image.  
# 
# Try this out first with the specular sphere images and then with the pear images.  
#   
# For each of the specular sphere and pear images, include
# 
# 1. The original image (in RGB colorspace).
# 
# 1. The recovered $S$ channel of the image.
# 
# 1. The recovered diffuse part of the image. Use $D = \sqrt{U^2+V^2}$ to represent the diffuse part.
# 
# In total, we expect 2 * 3 = 6 images as outputs for this problem.
# 
# Note: You will find all the data for this part in `specular_sphere2.pickle` and `specular_pear2.pickle`.

# %%
#######################################################
# Do not modify
#######################################################
def get_rot_mat(rot_v, unit=None):
    '''
    Takes a vector and returns the rotation matrix required to align the
    unit vector(2nd arg) to it.
    '''
    if unit is None:
        unit = [1.0, 0.0, 0.0]

    rot_v = rot_v/np.linalg.norm(rot_v)
    uvw = np.cross(rot_v, unit) # axis of rotation

    rcos = np.dot(rot_v, unit) # cos by dot product
    rsin = np.linalg.norm(uvw) # sin by magnitude of cross product

    # normalize and unpack axis
    if not np.isclose(rsin, 0):
        uvw = uvw/rsin
    u, v, w = uvw

    # compute rotation matrix
    R = (
        rcos * np.eye(3) +
        rsin * np.array([
            [ 0, -w,  v],
            [ w,  0, -u],
            [-v,  u,  0]
        ]) +
        (1.0 - rcos) * uvw[:,None] * uvw[None,:]
    )
    return R

# %%
def RGBToSUV(I_rgb, rot_vec):
    '''
    Your implementation which takes an RGB image and a vector encoding
    the orientation of the S channel w.r.t. to RGB.
    '''
    #### Write your code here. ####
    R = get_rot_mat(rot_vec)                            # shape (3, 3)
    I_suv = np.tensordot(I_rgb, R.T, axes=([2],[0]))    # shape (h, w, 3)
    
    S = I_suv[:, :, 0]
    U = I_suv[:, :, 1]
    V = I_suv[:, :, 2]

    D = np.sqrt(U ** 2 + V ** 2)
    
    return S, D


# %%
# plot the original image(RGB), the recovered S channel and 
# the diffuse part of the image for sphere and pear

def plot_RGB_SUV(filename, imtitle):
    pickle_in = open(filename, "rb")
    data = pickle.load(pickle_in, encoding="latin1")
    #### Write your code here. ####
    S, D = RGBToSUV(normalize(data['im1']), data['c'].flatten())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10,4))        # create subplots
    fig.suptitle(imtitle)

    # display the image accordingly
    ax1.imshow(normalize(data['im1']))
    ax1.set_title('Original RGB image')

    ax2.imshow(S)
    ax2.set_title('Recovered S channel')

    ax3.imshow(D)
    ax3.set_title('Recovered diffuse part')
    
    plt.show()

plot_RGB_SUV("specular_sphere2.pickle", 'SPECULAR SPHERE')
plot_RGB_SUV("specular_pear2.pickle", 'SPECULAR PEAR')

# %% [markdown]
# ### 4.3: Robust Photometric Stereo [6 pts]
# 
# Now we will perform photometric stereo on our sphere/pear images which include specularities. First, for comparison, run your photometric stereo code from **Part 1** on the original images (converted to grayscale using the equation in Assignment 0). You should notice erroneous "bumps" in the resulting reconstructions, as a result of violating the Lambertian assumption. For this, show the same outputs as in **Part 1**.
# 
# Next, combine parts 1 and 2 by removing the specularities (using your code from **Part 2**) and then running photometric stereo on the diffuse components of the specular sphere/pear images. Our goal will be to remove the bumps/sharp parts in the reconstruction.
# 
# **Note:** While creating the masks, please use $0.15$ as your threshold for the sphere and $0.1$ for the pear. **DO NOT** "normalize" or ortherwise modify the images prior to use in the photometric stereo algorithm. The images must be used **as-is**.
# 
# For the specular sphere image set in `specular_sphere2.pickle` and specular pear images set in `specular_pear2.pickle`, using all of four images in each, include:
# 
# 1. The estimated albedo map (original and diffuse).
# 
# 1. The estimated surface normals (original and diffuse) by showing both
# 
#     1. Needle map, and
#     1. Three images showing each of the surface normal components.
#     
# 1. A wireframe of depth map (original and diffuse).
# 
# 1. A wireframe of the depth map given by Horn integration (original and diffuse).
# 
# In total, we expect 2 \* 7 = 14 images for the **Part 1** comparison, plus 2 \* 7 = 14 images for the outputs after specularity removal has been performed. (Thus 28 output images overall.)

# %%
# ---------------------------------------------------------------------------
# You may reuse the code for photometric_stereo here.
# Write your code below to process the data and send it to photometric_stereo
# and display the albedo, normals, and depth maps.
# ---------------------------------------------------------------------------

pickle_in = open("specular_sphere2.pickle", "rb")
data = pickle.load(pickle_in, encoding="latin1")
#### Write your code here. ####

def RGB_to_grayscale(I_rgb):
    '''
    Takes an RGB image and convert into grayscale.
    '''
    return 0.21263903 * I_rgb[:, :, 0] + 0.71516871 * I_rgb[:, :, 1] + 0.072192319 * I_rgb[:, :, 2]

def visualize_specular_diffuse(data, threshold, imtitle=''):
    lights = np.concatenate((data['l1'], data['l2'], data['l3'], data['l4']))   # extract light sources
    images = [data[i] for i in ['im1', 'im2', 'im3', 'im4']]                    # extract each images
    
    grayscale_images = np.stack([RGB_to_grayscale(img) for img in images])  # convert to grayscale                                   
    norm_gray = normalize(np.mean(grayscale_images, axis=0))                # average and normalize
    mask = norm_gray > threshold                                            # thresholding

    albedo, normals, depth, horn = photometric_stereo(grayscale_images, lights, mask, 10000)
    visualize(albedo, normals, depth, horn, f"Photometric Stereo - Original {imtitle}", 5)

    D_images = np.stack([RGBToSUV(img, data['c'].flatten())[1] for img in images])  # convert to SUV

    albedo, normals, depth, horn = photometric_stereo(D_images, lights, mask, 10000)
    visualize(albedo, normals, depth, horn, f"Photometric Stereo - Diffuse {imtitle}", 5)

# Specular Sphere
# Sphere with specularities removed.
visualize_specular_diffuse(data, 0.15, 'Sphere')


# %%
pickle_in = open("specular_pear2.pickle", "rb")
data = pickle.load(pickle_in, encoding="latin1")
#### Write your code here. ####

# Specular Pear
# Pear with specularities removed.
visualize_specular_diffuse(data, 0.1, 'Pear')


