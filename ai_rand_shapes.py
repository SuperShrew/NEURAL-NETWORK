import numpy as np
import cv2
import random

def generate_random_shape_dataset(count, size=15, shape_type='circle', inverse=False):
    """
    Generates a 3D array of random 15x15 binary images.
    Set inverse=True for shapes made of 0s on a background of 1s.
    """
    dataset = []
    fill_value = 1 if not inverse else 0
    bg_value = 0 if not inverse else 1
    
    # Define a minimum size constraint for generated shapes
    min_shape_dim = 3

    for _ in range(count):
        img = np.full((size, size), bg_value, dtype=np.uint8)
        
        # Adjust boundaries based on shape type to ensure valid dimensions are always possible
        min_boundary = 2
        
        # For circles, we need space around the center (radius 1 minimum)
        if shape_type == 'circle':
            max_boundary = size - 3 
            center_x = random.randint(min_boundary, max_boundary)
            center_y = random.randint(min_boundary, max_boundary)
            radius = random.randint(1, min(center_x, size - center_x, center_y, size - center_y) - 1)
            cv2.circle(img, (center_x, center_y), radius, fill_value, cv2.FILLED)
        
        # For rectangles, the top-left corner must allow *min_shape_dim* width/height
        elif shape_type == 'rectangle':
            # This is the fix: max_boundary must be smaller to allow space for width 3
            max_boundary = size - (min_shape_dim + 1) 
            
            center_x = random.randint(min_boundary, max_boundary)
            center_y = random.randint(min_boundary, max_boundary)

            # These ranges are now guaranteed to be valid
            width = random.randint(min_shape_dim, size - center_x - 1)
            height = random.randint(min_shape_dim, size - center_y - 1)
            
            top_left = (center_x, center_y)
            bottom_right = (center_x + width, center_y + height)
            cv2.rectangle(img, top_left, bottom_right, fill_value, cv2.FILLED)

        dataset.append(img)
        
    return np.array(dataset)

# --- How to use the program ---

# Generate 10 diverse 15x15 circle arrays (shapes are 1s)
circles_data = generate_random_shape_dataset(10, size=15, shape_type='circle', inverse=False)

# Generate 10 diverse 15x15 rectangle arrays (shapes are 1s)
rectangles_data = generate_random_shape_dataset(10, size=15, shape_type='rectangle', inverse=False)

print(f"Circles Dataset Shape: {circles_data.shape}")
print(f"Rectangles Dataset Shape: {rectangles_data.shape}")
