Image Enhancement Pipeline
My first dive into Digital Image Processing. This project was developed as a personal challenge to combine basic computer vision techniques with a bit of automation. Rather than manually fixing images, I built an automated pipeline that classifies 'dirty' data into specific problem categories and applies a sequence of fixes automatically.

How it Works
The pipeline consists of two main stages:

1. Classification
The script analyzes every image in the unsorted folder using specific tests:

Low Light: Calculated by checking the average brightness of pixels.

Blur: Identified by measuring edge sharpness using a Laplacian variance test.

Noise: Detected by comparing the raw image to a smoothed version to measure grain levels.

Contrast: Identified by checking the spread of pixel intensities (standard deviation).

After testing, images are moved into folders named by their problem IDs (e.g., a folder named 1,3 contains images that are both dark and noisy).

2. Enhancement Logic
The fixes are applied in a specific sequence: Noise → Blur → Light → Contrast.

This order is used because:

Denoising must happen before sharpening. Sharpening a noisy image makes the grain look worse and creates artifacts.

Lighting and Contrast are the final steps to ensure the colors look natural after the structural details of the image are fixed.

Tech Stack
Python: Main programming language.

OpenCV: Used for image filters and mathematical processing.

NumPy: Used for handling image data as numerical arrays.

Matplotlib: Used to display "Before and After" comparisons during execution.

Setup
Install required libraries:
pip install opencv-python numpy matplotlib


Prepare folders:
Place your unedited images in DataSet/unsorted/.

Run the script

Lessons Learned
This was my first attempt at an automated image processing system. I learned that setting manual thresholds (like deciding exactly what number defines "too dark") is difficult and requires significant testing. I also learned how to organize a project structure for GitHub and manage local Python dependencies.