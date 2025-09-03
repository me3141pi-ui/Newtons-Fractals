import numpy as np
from PIL import Image
import matplotlib

def complex_matrix(corner1=-1 + 1j, corner2=1 - 1j, x_num=100, y_num=100):
    x_s = np.linspace(corner1.real, corner2.real, num=x_num)
    y_s = np.linspace(corner1.imag, corner2.imag, num=y_num)
    R, I = np.meshgrid(x_s, y_s)
    return R + I * 1j
def complex_matrix_to_data(matrix):
    return matrix.real.ravel(), matrix.imag.ravel()

color_dict = {
    name: tuple(int(color.lstrip('#')[i:i+2], 16) for i in (0, 2, 4))
    for name, color in matplotlib.colors.CSS4_COLORS.items()
}

color_list = np.array(list(color_dict.values()))

class newtons_fractals:
    def __init__(self,iter = 100):
        self.matrix = None
        self.roots = None
        self.f_coefficients = None
        self.fd_coefficients = None

        self.iter = iter
        self.mask = None

    def load_roots(self ,roots):

        if len(roots) == 0:
            Exception('Expected number of roots >=1 , got 0')
        self.roots = np.array(roots)
        poly = np.array([1])
        for i in roots:
            poly = np.append(poly,0) + np.insert(poly,0,0)*(-i)
        self.f_coefficients = poly
        self.fd_coefficients = (np.array(range(len(poly)-1,-1,-1))*poly)[0:-1]

    def nearest_root_color(self, z):
        distance = abs(z[..., None] - self.roots)
        nearest_idx = np.argmin(distance, axis=-1)
        return nearest_idx

    #starts the newton fractal process for the matrix
    def scatter_points(self ,iter=None,corner1 = -1+1j,corner2 = 1-1j,x_num=1000,y_num=1000):
        self.matrix = complex_matrix(corner1,corner2, x_num=x_num, y_num=y_num)
        if iter is None:
            iter = self.iter
        z = self.matrix[:]
        for _ in range(iter):
            z = z-np.polyval(self.f_coefficients,z)/np.polyval(self.fd_coefficients,z)
            #print(_)
        self.mask = self.nearest_root_color(z)

    def image(self,colors = None):
        color_rgb = []
        if colors is None:
            color_rgb = color_list
        else:
            for x in colors:
                color_rgb.append(color_dict[x])
        color_rgb = np.array(color_rgb)
        color_matrix = color_rgb[self.mask]
        img = Image.fromarray(color_matrix.astype(np.uint8))
        return img

    def stitch_image(self,patch_dim = 100 , patch_num_x = 5 , patch_num_y = 5,iter_per_patch = 200,colors = None,
                     corner1=-1+1j,corner2=1-1j):
        super_img = Image.new(mode="RGB", size=(patch_num_x * patch_dim, patch_num_y* patch_dim), color= (0,0,0))
        boundary_vertices = complex_matrix(corner1,corner2, x_num=patch_num_x + 1,
                                           y_num=patch_num_y + 1)

        total  = patch_num_x * patch_num_y
        temp = newtons_fractals()
        temp.load_roots(self.roots)
        for i in range(patch_num_x):
            for j in range(patch_num_y):
                c1, c2 = boundary_vertices[j][i], boundary_vertices[j + 1][i + 1]
                temp.scatter_points(corner1 = c1,corner2 = c2,iter = iter_per_patch,x_num = patch_dim , y_num = patch_dim)
                super_img.paste(temp.image(colors =colors), (i * patch_dim, j * patch_dim))
        return super_img

    def zoom_sequence(self,n_frames = 100,zoom_center = 0,zoom_per_frame = 0.95,
                 frame_iter = 10,frame_x_num = 500, frame_y_num = 500,corner1=-1+1j, corner2=1-1j,colors = None):
        frames = []

        for _ in range(n_frames):
            temp = newtons_fractals()
            temp.load_roots(self.roots)
            temp.scatter_points(corner1=corner1,corner2 = corner2,x_num=frame_x_num,y_num=frame_y_num,iter = frame_iter)
            f = temp.image(colors = colors)
            frames.append(f)
            del temp
            corner1 = (corner1 - zoom_center) * zoom_per_frame + zoom_center
            corner2 = (corner2 - zoom_center) * zoom_per_frame + zoom_center
            #print(_)
        return frames

# x=newtons_fractals()
# x.load_roots([1,2,3,4j,5])
# images = x.zoom_sequence(n_frames = 10,corner1 = 6-6j,corner2 = -6+6j)
#
# images[0].save(
#         'f.gif',
#         save_all=True,
#         append_images=images[1:],
#         duration=30,
#         loop=False
#     )



