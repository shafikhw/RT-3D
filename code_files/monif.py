import numpy as np

def calculate_depth(camera_matrix, point_3d):
    """
    Calculate the depth of a 3D point from the camera matrix.

    Parameters:
    camera_matrix (numpy.ndarray): The camera matrix (3x4).
    point_3d (numpy.ndarray): The 3D point (4x1) in homogeneous coordinates.

    Returns:
    float: The depth of the 3D point.
    """
    # Ensure the point is in homogeneous coordinates
    if point_3d.shape[0] != 4:
        point_3d = np.append(point_3d, 1)

    # Project the 3D point to 2D using the camera matrix
    projected_point = camera_matrix @ point_3d

    # The depth is the third coordinate of the projected point
    depth = projected_point[2]

    return depth

# Example usage
camera_matrix = np.array([[1000, 0, 320, 0],
                          [0, 1000, 240, 0],
                          [0, 0, 1, 0]])

point_3d = np.array([1, 2, 3])

depth = calculate_depth(camera_matrix, point_3d)
print(f"Depth: {depth}")